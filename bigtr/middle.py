"""Colab で訳すモード: アプリとモデルの間に入る仲立ち（Colab 側の半分）。

受け口（ページ内の橋・comm・HTTP のどれでも）は Middle.handle() を呼ぶだけで、すぐ返る。
訳は裏の係（1 本のスレッド）が、取り決めの順（急ぎ → 10 秒待った文 → 短い文）でまとめて進める。
重ねて訳せる係（engine.overlap = True。別プロセスの vLLM サーバーなど）では、届いた文を、前の文の訳が終わるのを待たずに渡す
（同時に max_batch 文まで。それを超えた分だけが、上の順で待つ）。まとめ訳の係（Kaggle）は、これまでどおり 1 回にまとめて渡す。
モデルは Engine の 2 つの関数だけで差し替えられる:
    load(model_id, progress)            落として読み込む（progress(phase, 0..100) を呼ぶ）
    translate_batch([(src, tgt, text, extra)...]) -> [訳...]
溜め場は小さく固定（Hub の window）。文と訳はメモリの中だけで、ログに出さない。
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from proto import Hub, TooLong, strict_check  # noqa: F401

HOLD_MOST = 0.3               # pending の hold_ms で待つ上限（秒）。受け口は 1 つずつ進むので、長く待つと次の文の受け付けが遅れる


class Middle:
    def __init__(self, models, engine, boot, own=(), push=None, carriers=('bridge',),
                 max_batch=8, clock=time.time, vram_gb=24, check=None, gpu_cap=None, overlap=None):
        self.engine = engine
        self.clock = clock
        self.max_batch = max_batch
        self.lock = threading.RLock()
        self.cache = {}
        self.hub = Hub(models, self._cached, boot, now=clock(), own=own, push=push,
                       carriers=carriers, vram_gb=vram_gb, check=check, gpu_cap=gpu_cap)
        self.fails = 0
        self.wake = threading.Event()
        self.alive = True
        self.loaded = set()
        self.overlap = bool(getattr(engine, 'overlap', False) if overlap is None else overlap)
        self.busy = set()                         # 重ねて訳す形で、いま訳している文の鍵
        self.pool = ThreadPoolExecutor(max(1, max_batch)) if self.overlap else None
        if self.overlap:
            self.hub.window = max(self.hub.window, max_batch)   # 重ねて訳せる数までは預かる（それを超えた分だけ busy で断る）
        self.fresh = threading.Condition(self.lock)   # 訳し終えた返りが増えたときの知らせ（pending の hold_ms が待つ）
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    # 受け口: すぐ返る
    def handle(self, path, body, client='a'):
        with self.lock:
            self._hold(path, body, client)
            res = self.hub.handle(path, body, self.clock(), client)
        self.wake.set()
        return res

    def _hold(self, path, body, client):
        """pending の args.hold_ms: 渡す返りがまだ無ければ、できるまで少しだけ待ってから答える（最大 HOLD_MOST 秒。鍵は待つ間は放す）。
        取りに来る側が、間をあけずに聞き続けなくて済む（ページのタイマーに頼らない）。待つ間、ほかの受け口は止めない。"""
        try:
            if path != '/cmd' or body.get('cmd') != 'pending':
                return
            a = body.get('args') or {}
            left = min(HOLD_MOST, float(a.get('hold_ms') or 0) / 1000)
            got = set(a.get('got') or [])
        except (AttributeError, TypeError, ValueError):
            return
        end = time.monotonic() + left
        while left > 0 and self.hub.phase == 'ready':
            s = self.hub.sess.get(client)
            if s is None or set(s.undelivered) - got or s.shared:
                return
            self.fresh.wait(left)
            left = end - time.monotonic()

    def _cached(self, src, tgt, text, extra):
        k = (src, tgt, text)
        if k in self.cache:
            return self.cache.pop(k)
        try:
            out = self.engine.translate_batch([(src, tgt, text, extra)])[0]
            if out is None:                      # 長すぎて入らない文: 係の失敗に数えない（その文だけ too_long で断る）
                raise TooLong()
            if not isinstance(out, str):
                raise ValueError('no output')
        except TooLong:
            raise
        except Exception:
            self.fails += 1
            if self.fails >= 3 and self.hub.phase == 'ready':   # モデルのサーバーが続けて失敗: 使えますのままにしない
                self.hub.phase, self.hub.error, self.hub.model = 'error', 'load', None
            raise
        self.fails = 0
        return out

    def _run(self):
        while self.alive:
            self.wake.wait(0.05)
            self.wake.clear()
            try:
                self._step()
            except Exception as e:           # 係は止めない。文は出さない
                with self.lock:
                    self.hub.error = 'internal'
                    self.hub.error_why = [type(e).__name__]
                    self.last_error = type(e).__name__

    def _why(self, job, e):
        """準備が失敗した原因の手がかり（health の error_why）。例外の名前と、エンジンの起動の記録にある例外の行だけ。
        落としている段では起動の記録を読まない（前のモデルが動いていた間の行が混じる）。ASCII でない行は捨てる（文が混じらないように）。"""
        rows = ['%s: %s' % (type(e).__name__, e)]
        try:
            d = self.engine.diag() if hasattr(self.engine, 'diag') else {}
            if job['phase'] == 'load':
                rows += list(d.get('why') or [])
            elif type(e).__name__ == 'CalledProcessError':
                rows += [ln for ln in (d.get('pip.log') or '').splitlines() if ln.strip()][-3:]
        except Exception:
            pass
        out = []
        for r in rows:
            r = ' '.join(str(r).split())[:200]
            if r and r.isascii() and r not in out:
                out.append(r)
        return out[:6]

    def _step(self):
        with self.lock:
            hub = self.hub
            hub.tick(self.clock())
            if hub.phase == 'stopped':
                self.alive = False
                return
            job = dict(hub.job) if hub.job else None
        if job:                               # 落とす・読み込む（裏で。受け口はふさがない）
            def progress(phase, pct):
                with self.lock:
                    if self.hub.job and self.hub.job['id'] == job['id']:
                        self.hub.note_progress(phase, pct, self.clock())
            ok, err, why = True, None, []
            try:
                if job['phase'] == 'download':
                    self.engine.download(job['model'], progress)
                else:
                    self.engine.load(job['model'], progress)
            except MemoryError as e:
                ok, err, why = False, 'oom', self._why(job, e)
            except Exception as e:
                ok, err, why = False, 'download' if job['phase'] == 'download' else 'load', self._why(job, e)
            if ok and job['phase'] == 'load':     # 自己試験の訳も鍵の外で（受け口をふさがない）
                progress('selftest', 99)
                try:
                    own = [(s, t, x, {}) for s, t, x in self.hub.own]
                    for (s, t, x, _), out in zip(own, self.engine.translate_batch(own) if own else []):
                        if not isinstance(out, str):
                            raise ValueError('no output')
                        self.cache[(s, t, x)] = out
                except Exception as e:
                    ok, err, why = False, 'selftest', self._why(job, e)
            with self.lock:
                if self.hub.job and self.hub.job['id'] == job['id']:   # 取りやめ・停止されていなければ
                    self.hub.advance_job(ok=ok, error=err, why=why)
                self.cache.clear()
            self.wake.set()
            return
        with self.lock:
            if hub.phase != 'ready':
                return
            if self.overlap:                      # 重ねて訳す形: 届いた文を、前の文の訳が終わるのを待たずに訳す係へ渡す（同時に max_batch 文まで）
                room = self.max_batch - len(self.busy)
                ids = [i for i in hub.order(self.clock()) if i not in self.busy][:max(0, room)]   # 同じ番号の文は、前の分が終わるまで渡さない
                self.busy.update(ids)
            else:
                ids = hub.order(self.clock())[:self.max_batch]
            reqs = [dict(hub.inflight[i], key=i, extra=hub.extra_for(hub.inflight[i])) for i in ids]   # 添え物（前の文など）は鍵の中で作る
        if not reqs:
            return
        if self.overlap:
            for q in reqs:
                self.pool.submit(self._one, q)
            return
        t0 = self.clock()
        items = [(q['src'], q['tgt'], q['text'], q['extra']) for q in reqs]
        try:
            outs = list(self.engine.translate_batch(items))
            if len(outs) != len(items):
                raise ValueError('count')
        except Exception:
            # まとめて失敗したら 1 文ずつやり直す（1 文のせいで、ほかの文まで止めない）。だめな文は False
            outs, miss = [], 0
            for it in items:
                if miss >= 2:                     # 2 文続けてだめなら、訳す係そのものが動いていない: 残りは試さない
                    outs.append(False)
                    continue
                try:
                    outs.append(self.engine.translate_batch([it])[0])
                    miss = 0
                except Exception:
                    outs.append(False)
                    miss += 1
        dt = self.clock() - t0
        good = [q for q, o in zip(reqs, outs) if isinstance(o, str)]
        with self.lock:
            if good:
                self.fails = 0
                hub.note_speed(sum(len(q['text']) for q in good), dt)
            elif any(o is False for o in outs):
                self.fails += 1
            for q, out in zip(reqs, outs):
                self._settle(q, out)
            self.cache.clear()
            self._give_up()
        self.wake.set()

    def _settle(self, q, out):
        """訳し終えた 1 文を仲立ちへ戻す（鍵の中で呼ぶ）。返り: まだ待たれていた文なら True。"""
        hub = self.hub
        cur = hub.inflight.get(q['key'])          # 無い = 途中で止められた・端末が去った文: 捨てる
        if cur is None or (cur.get('src'), cur.get('tgt'), cur.get('text'), cur.get('_fp')) != (q['src'], q['tgt'], q['text'], q.get('_fp')):
            return False                          # 違う = 訳している間に、同じ番号で別の文に入れ替わった: 前の文の訳は使わず、次の回で訳す
        if isinstance(out, str):
            k = (q['src'], q['tgt'], q['text'])
            self.cache[k] = out
            hub.finish(q['key'], self.clock())
            self.cache.pop(k, None)
        else:                                     # None = 長すぎて入らない / False = 訳す係が失敗した
            hub.fail(q['key'], self.clock(), 'too_long' if out is None else 'internal')
        self.fresh.notify_all()
        return True

    def _give_up(self):
        hub = self.hub
        if self.fails >= 3 and hub.phase == 'ready':     # 訳す係が続けて失敗: 使えますのままにしない。待っている文は断る
            hub.phase, hub.error, hub.model = 'error', 'load', None
            for k in list(hub.inflight):
                hub.fail(k, self.clock(), 'not_ready')
            self.fresh.notify_all()

    def _one(self, q):
        """重ねて訳す形の 1 文（裏のスレッドで動く。訳は鍵の外、結果の書き込みは鍵の中）。失敗したら 1 度だけやり直す。"""
        t0, out = self.clock(), False
        for turn in range(2):
            try:
                out = self.engine.translate_batch([(q['src'], q['tgt'], q['text'], q['extra'])])[0]
                break
            except Exception:
                out = False
                with self.lock:
                    if q['key'] not in self.hub.inflight or self.hub.phase != 'ready':
                        break                     # 止められた・モデルを替えている最中: やり直さない
        dt = self.clock() - t0
        with self.lock:
            self.busy.discard(q['key'])
            if self._settle(q, out):              # 捨てた文（止めた、モデルを替えた）の失敗は、続けての失敗に数えない
                if isinstance(out, str):
                    self.fails = 0
                    self.hub.note_speed(len(q['text']), dt)
                elif out is False:
                    self.fails += 1
                self._give_up()
        self.wake.set()

    def close(self):
        self.alive = False
        self.wake.set()
        if self.pool:
            self.pool.shutdown(wait=False)
