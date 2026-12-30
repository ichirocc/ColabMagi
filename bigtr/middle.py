"""Colab で訳すモード: アプリとモデルの間に入る仲立ち（Colab 側の半分）。

受け口（ページ内の橋・comm・HTTP のどれでも）は Middle.handle() を呼ぶだけで、すぐ返る。
訳は裏の係（1 本のスレッド）が、取り決めの順（急ぎ → 10 秒待った文 → 短い文）でまとめて進める。
モデルは Engine の 2 つの関数だけで差し替えられる:
    load(model_id, progress)            落として読み込む（progress(phase, 0..100) を呼ぶ）
    translate_batch([(src, tgt, text, extra)...]) -> [訳...]
溜め場は小さく固定（Hub の window）。文と訳はメモリの中だけで、ログに出さない。
"""
import threading
import time

from proto import Hub, strict_check  # noqa: F401


class Middle:
    def __init__(self, models, engine, boot, own=(), push=None, carriers=('bridge',),
                 max_batch=8, clock=time.time, vram_gb=24, check=None, gpu_cap=None):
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
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    # 受け口: すぐ返る
    def handle(self, path, body, client='a'):
        with self.lock:
            res = self.hub.handle(path, body, self.clock(), client)
        self.wake.set()
        return res

    def _cached(self, src, tgt, text, extra):
        k = (src, tgt, text)
        if k in self.cache:
            return self.cache.pop(k)
        try:
            out = self.engine.translate_batch([(src, tgt, text, extra)])[0]
            if not isinstance(out, str):
                raise ValueError('no output')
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
                    self.last_error = type(e).__name__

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
            ok, err = True, None
            try:
                if job['phase'] == 'download':
                    self.engine.download(job['model'], progress)
                else:
                    self.engine.load(job['model'], progress)
            except MemoryError:
                ok, err = False, 'oom'
            except Exception:
                ok, err = False, 'download' if job['phase'] == 'download' else 'load'
            if ok and job['phase'] == 'load':     # 自己試験の訳も鍵の外で（受け口をふさがない）
                progress('selftest', 99)
                try:
                    own = [(s, t, x, {}) for s, t, x in self.hub.own]
                    for (s, t, x, _), out in zip(own, self.engine.translate_batch(own) if own else []):
                        if not isinstance(out, str):
                            raise ValueError('no output')
                        self.cache[(s, t, x)] = out
                except Exception:
                    ok, err = False, 'selftest'
            with self.lock:
                if self.hub.job and self.hub.job['id'] == job['id']:   # 取りやめ・停止されていなければ
                    self.hub.advance_job(ok=ok, error=err)
                self.cache.clear()
            self.wake.set()
            return
        with self.lock:
            if hub.phase != 'ready':
                return
            ids = hub.order(self.clock())[:self.max_batch]
            reqs = [dict(hub.inflight[i], key=i) for i in ids]
        if not reqs:
            return
        t0 = self.clock()
        items = [(q['src'], q['tgt'], q['text'], {}) for q in reqs]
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
                if q['key'] not in hub.inflight:  # 途中で止められた・端末が去った文は捨てる
                    continue
                cur = hub.inflight[q['key']]
                if (cur.get('src'), cur.get('tgt'), cur.get('text'), cur.get('_fp')) != (q['src'], q['tgt'], q['text'], q.get('_fp')):
                    continue                      # 訳している間に、同じ番号で別の文に入れ替わった: 前の文の訳は使わず、次の回で訳す
                if isinstance(out, str):
                    self.cache[(q['src'], q['tgt'], q['text'])] = out
                    hub.finish(q['key'], self.clock())
                else:                             # None = 長すぎて入らない / False = 訳す係が失敗した
                    hub.fail(q['key'], self.clock(), 'too_long' if out is None else 'internal')
            self.cache.clear()
            if self.fails >= 3 and hub.phase == 'ready':     # 訳す係が続けて失敗: 使えますのままにしない。待っている文は断る
                hub.phase, hub.error, hub.model = 'error', 'load', None
                for k in list(hub.inflight):
                    hub.fail(k, self.clock(), 'not_ready')
        self.wake.set()

    def close(self):
        self.alive = False
        self.wake.set()
