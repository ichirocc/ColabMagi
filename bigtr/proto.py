"""Colab で訳すモード: 取り決め v1 とコマンド v1 の見本（運ぶ道に依らない芯）。

Hub.handle(path, body, now) が JSON を受けて JSON を返す。HTTP でもページ内の橋でも同じ。
モデルは translate(src, tgt, text, extra) の関数として渡す（試験では偽物）。
文と訳は保存せず、ログにも出さない（件数だけ）。
"""
import hashlib
import json
import re
import zlib

V = 1
ERRORS = ('auth', 'not_ready', 'too_long', 'lang', 'busy', 'expired', 'bad_sum',
          'needs_user', 'too_big', 'internal', 'bad_request', 'unknown_cmd', 'too_many')
NEEDS_USER = ('route', 'prepare', 'switch', 'stop', 'fetch', 'rekey', 'forget', 'extend', 'set')
HEAVY = ('prepare', 'switch', 'fetch')
CMDS = ('join', 'leave', 'route', 'preload', 'status', 'models', 'prepare', 'switch', 'set', 'cancel', 'ping', 'stop', 'help',
        'fetch', 'selftest', 'glossary', 'reset', 'stats', 'rekey', 'forget', 'pending',
        'alt', 'mark', 'extend', 'clients', 'back', 'warm', 'term')
LANGS = ('ja', 'ne', 'vi')
ID_OK = re.compile(r'[A-Za-z0-9._-]{1,64}\Z')
DONE_KEEP = 600               # 同じ id の返りを持つ秒数（送り直し用）
REQ_KEEP = 60                 # 同じ req の返りを持つ秒数（通信の送り直し用）。長く持つと、開き直したアプリの別の合図に前の答えを返してしまう
LOAD_NOMINAL_S = 240          # 読み込む段の目安の長さ（engine_vllm.py の進みの目安と同じ）。実測が取れたら直す
FRESH = ('stop', 'status', 'ping', 'pending', 'help', 'models', 'stats', 'clients')   # 何度でもその場で実行する合図（控えの答えを返さない）


def strict_check(src, tgt, text, out):
    """壊れていないことの確かめ（良さの確かめではない）: そのまま返していない、訳す言語の字で書かれている、書き続けていない。"""
    deva = any('\u0900' <= c <= '\u097f' for c in out)
    kana = any('\u3040' <= c <= '\u30ff' or '\u4e00' <= c <= '\u9fff' for c in out)
    latin = any(c.isalpha() and c < '\u0250' or '\u1ea0' <= c <= '\u1ef9' for c in out)
    script = {'ne': deva, 'ja': kana, 'vi': latin and not kana and not deva}[tgt]
    return out.strip() != text.strip() and script and len(out) <= len(text) * 10 + 20


def mark_of(*parts):
    """中身を見分けるための短い印（文そのものは控えに持たない）。"""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode('utf-8', 'surrogatepass') + b'\0')
    return h.hexdigest()[:24]


def crc(text):
    return zlib.crc32(text.encode('utf-8')) & 0xffffffff


SAME_KEYS = ('glossary', 'history', 'options', 'keep', 'alts', 'check', 'replaces')   # 訳を変え得る添え物（運ぶための項目は入れない）
HIST_MOST, HIST_CHARS = 6, 600   # 前の文（参考）を受け取る上限: 件数（limits.max_history と同じ）と、原文と訳の字数の合計


class TooLong(Exception):
    """訳す係が「この文は長すぎて入らない」と答えた（係の失敗ではない。その文だけを too_long で断る）。"""


def clean_history(rows, most=HIST_MOST, chars=HIST_CHARS):
    """アプリが添えた前の文（参考）を、形の合う行だけにする。返り: 古い順の [{src, text, tgt, out}]。
    新しい方から most 件、原文と訳を合わせて chars 字まで。形の合わない行は捨てる（参考のせいで、訳そのものを断らない）。
    ここで作った並びは訳す係へ渡すだけで、仲立ちは持たない（記録にも出さない）。"""
    out, used = [], 0
    for r in reversed(rows if isinstance(rows, list) else []):
        if not isinstance(r, dict):
            continue
        s, t, x, o = r.get('src'), r.get('tgt'), r.get('text'), r.get('out')
        if s not in LANGS or t not in LANGS or s == t or not isinstance(x, str) or not isinstance(o, str) \
                or not x.strip() or not o.strip():
            continue
        used += len(x) + len(o)
        if used > chars or len(out) >= most:
            break
        out.insert(0, {'src': s, 'tgt': t, 'text': x, 'out': o})
    return out


def sentence_mark(b, model):
    """「同じ文の送り直し」かどうかを見分ける印: 言語の組・文・訳すモデル・添えた物（用語集、会話の続き、設定など）。
    番号（id）が同じでも、これが違えば別の文として訳す。"""
    return mark_of(b.get('src'), b.get('tgt'), b.get('text'), model,
                   json.dumps([b.get(k) for k in SAME_KEYS], sort_keys=True, ensure_ascii=False, default=str))


class Sess:
    """端末ごとの持ち物。ほかの端末からは見えない。端末が去ったら丸ごと消す。"""
    def __init__(self):
        self.history = []
        self.sticky = {}
        self.undelivered = {}
        self.held_at = {}             # seq -> 控えた時刻（受け取りの知らせが来ない返りを、いつまでも持たないため）
        self.done = {}
        self.glossary = []
        self.shared = []              # 同じ部屋のほかの端末から配られた文と訳（受け取るまで）
        self.qn = 0                   # この端末の、訳し終えていない文の数


def _per_client(name):
    return property(lambda self: getattr(self.cur, name),
                    lambda self, v: setattr(self.cur, name, v))


class Hub:
    # 端末ごとに分けて持つもの（会話・言語の持ち越し・渡し終えていない訳・訳の控え・その場の用語集）
    history = _per_client('history')
    sticky = _per_client('sticky')
    undelivered = _per_client('undelivered')
    done = _per_client('done')
    glossary = _per_client('glossary')

    def __init__(self, models, translate, boot, now=0.0, vram_gb=24, own=(), push=None,
                 carriers=('bridge',), check=None, gpu_cap=None):
        self.check = check            # 自己試験の追加の確かめ (src, tgt, text, out) -> bool
        self.sess = {}                # client -> Sess
        self.cur = Sess()             # いま扱っている端末の持ち物
        self.sess['a'] = self.cur
        self.models = models          # [{id, size_gb, caps, ...}]
        # ハブ: 訳す係は 1 つでも複数でもよい（名前 -> 関数）。'main' が今のモデル
        self.engines = translate if isinstance(translate, dict) else {'main': translate}
        self.routes = {}              # 'ja>vi' -> 係の名前（無ければ main）
        self.rooms = {}               # 部屋の合言葉 -> {client...}（同じ会話を複数の端末で見る）
        self.down = set()             # 失敗した係（次の準備まで使わない）
        self.boot = boot
        self.vram = vram_gb
        self.gpu_cap = gpu_cap        # GPU の世代（CUDA の compute capability。T4 = 7.5、L4 = 8.9）。None = 分からない（世代では断らない）
        self.own = list(own)          # selftest の文 [(src, tgt, text)]
        self.phase = 'idle'           # idle / download / load / ready / error / stopping / stopped
        self.model = None
        self.job = None               # {id, cmd, model, phase, progress}
        self.jobs = 0
        self.downloaded = set()
        self.seen_req = {}            # (端末, req) -> (合図と中身, 時刻, 返り)。同じ合図の送り直しにだけ、REQ_KEEP 秒の間、同じ返りを返す
        self.done = {}                # id -> 返り（同じ id は 1 回だけ訳す）
        self.undelivered = {}         # seq -> 返り（ack まで持つ）
        self.glossary = []
        self.history = []
        self.marks = {}
        self.n = {'translate': 0, 'late': 0, 'error': 0, 'expired': 0}
        self.ms = []
        self.clients = {}
        self.max_clients = 4
        self.client_idle = 600        # この秒数だけ通信が無い端末は去ったとみなす
        self.client = 'a'
        self.idle_min = 30
        self.max_min = 60
        self.started = now
        self.last_use = now
        self.max_chars = 2000
        self.window = 4
        self.free_chars = 60          # これ以下の短い文は、window が 0 でも受ける
        self.queue = 0
        self.error = None
        self.error_why = []           # 失敗の手がかりの行（health の error_why。例外の名前の行だけ）
        self.sticky = {}
        self.push = push              # Colab → アプリの押し出し（全二重の下り）。無ければアプリが取りに来る
        self.carriers = list(carriers)  # 使える運び方（bridge / comm / http / file）
        self.rate = None              # 実測の速さ（字/秒）。訳し終えるたびに更新
        self.said_model = None
        self.last_st = {}             # 端末ごとに最後に送った状態（変わったときだけ送る）
        self.inflight = {}            # 受け付けて、まだ訳し終えていない文（id -> 要求）
        self.pre = {}                 # 先に預かった固定のデータ（止めたら消す）
        self.psum = 0

    def translate(self, src, tgt, text, extra):
        """行き先を決めて訳す。決めた係が失敗したら main へ回す（会話を止めない）。"""
        name = self.routes.get('%s>%s' % (src, tgt), 'main')
        if name in self.down or name not in self.engines:
            name = 'main'
        try:
            out = self.engines[name](src, tgt, text, extra)
        except Exception:
            if name == 'main':
                raise
            self.down.add(name)
            name = 'main'
            out = self.engines['main'](src, tgt, text, extra)
        self.via = name
        return out

    def room_of(self, client):
        for code, members in self.rooms.items():
            if client in members:
                return code, members
        return None, {client}

    # ---- 共通 ----
    def _err(self, code, **more):
        assert code in ERRORS, code
        self.n['error'] += 1
        out = {'v': V, 'boot': self.boot, 'error': code}
        out.update(more)
        return out

    def _ok(self, **more):
        out = {'v': V, 'boot': self.boot}
        out.update(more)
        return out

    def _st(self, now):
        # 返りに相乗りさせる短い状態（/health を別に聞かなくてよい）
        st = {'phase': self.phase, 'window': self.window - self.queue}
        left = int(min(self.stop_at(), self.idle_stop_at()) - now)
        if left <= 300:
            st['warn'] = 'stop_soon'
            st['stop_in'] = left // 60 * 60
        if self.rate:
            st['rate'] = int(self.rate)
        if self.job:
            st['job'] = self.job['id']
        st['psum'] = self.psum
        if self.queue * 2 >= self.window:
            st['slow'] = True            # 混み始めの印。アプリは訳し戻しや長い続きを先に控える
        return st

    def gsum(self):
        return crc(repr(self.glossary)) if self.glossary else 0

    def stop_at(self):
        return int(self.started + self.max_min * 60)

    def idle_stop_at(self):
        return int(self.last_use + self.idle_min * 60)

    def tick(self, now):
        """時計を進める。自動停止と、動いている job の完了を見る。"""
        if self.phase in ('stopped',):
            return
        if self.phase in ('download', 'load'):
            self.last_use = max(self.last_use, now)   # 準備の間は「使わない時間」を数えない
        for s in self.sess.values():
            for i in [i for i, r in s.done.items() if now - r.get('_at', now) > DONE_KEEP]:
                del s.done[i]
            for q in [q for q, at in s.held_at.items() if now - at > DONE_KEEP]:
                s.undelivered.pop(q, None)   # 取りに来ないままの返り（ページが作り直された、など）も、同じ長さで捨てる
                del s.held_at[q]
        for k in [k for k, r in self.seen_req.items() if now - r[1] > REQ_KEEP]:
            del self.seen_req[k]
        if now >= self.stop_at() or now >= self.idle_stop_at():
            self._stop('max' if now >= self.stop_at() else 'idle')

    def _stop(self, why='user'):
        self.phase = 'stopped'
        self.why = why                # user（止める合図）/ idle（使わない時間）/ max（上限）
        self.model = None
        self.job = None
        self.sess = {}
        self.cur = Sess()
        self.rooms = {}
        self.pre, self.psum = {}, 0
        self.inflight = {}
        self.queue = 0
        self.seen_req = {}

    def note_progress(self, step, pct, now):
        """訳す係が、準備の進みを知らせる。step = 今の段の名前、pct = その段の 0〜100。"""
        j = self.job
        if not j:
            return
        if j.get('step') != step:        # 段が替わった: 残りの目安は、その段の始まりから数え直す
            j['step'], j['step_at'], j['p0'] = step, now, pct
        j['progress'] = pct

    def eta_s(self, now):
        """準備の残りの目安（秒）。落とす段は実際の速さから、読み込む段は目安の長さ（LOAD_NOMINAL_S）から。分からなければ None。"""
        j = self.job
        if not j or 'step_at' not in j:
            return None
        t, p, p0 = now - j['step_at'], j.get('progress', 0), j.get('p0', 0)
        if j['step'] == 'download' and t >= 5 and p - p0 >= 2:
            return int(t * (100 - p) / (p - p0))
        if j['step'] == 'load' and t < LOAD_NOMINAL_S:
            return int(LOAD_NOMINAL_S - t)
        return None

    def advance_job(self, ok=True, error=None, why=None):
        """試験や実物が、落とす・読み込むの 1 段を終えたときに呼ぶ。why = 失敗の手がかりの行（任意。health の error_why）。"""
        j = self.job
        if not j:
            return
        if not ok:
            self.phase, self.error, self.job = 'error', error, None
            self.error_why = [str(w)[:200] for w in (why or [])][:6]
            return
        if j['phase'] == 'download':
            self.downloaded.add(j['model'])
            if j['cmd'] == 'fetch':
                self.phase, self.job = j['back_to'], None
                return
            j['phase'] = 'load'
            self.phase = 'load'
        elif j['phase'] == 'load':
            self.model = j['model']
            self.job = None
            st = self._selftest()
            if st['ok']:
                self.phase, self.error = 'ready', None
            else:
                self.phase, self.error, self.model = 'error', 'selftest', None

    def _selftest(self):
        empty = bad = 0
        for src, tgt, text in self.own:
            out = self.translate(src, tgt, text, {})
            if not out.strip():
                empty += 1
            if any(ch in out for ch in '०१२३४५६७८९') and tgt == 'ne':
                bad += 1
            elif out.strip() and self.check and not self.check(src, tgt, text, out):
                bad += 1
        return {'ok': empty == 0 and bad == 0, 'n': len(self.own), 'empty': empty, 'bad_digits': bad}

    def order(self, now):
        """裏の訳す係が次に取る順: 急ぎ → 10 秒待った文 → 字数の短い順。"""
        def key(q):
            waited = now - q.get('sent_at', now)
            return (0 if q.get('urgent') else 1, 0 if waited >= 10 else 1, len(q['text']))
        # 端末ごとに取る順を作り、端末を順番に回す（1 台が長い文を大量に送っても、ほかの台が待たされない）
        per = {}
        for k, q in sorted(self.inflight.items(), key=lambda kv: key(kv[1])):
            per.setdefault(q.get('client'), []).append(k)
        out = []
        while any(per.values()):
            row = [(key(self.inflight[v[0]]), c) for c, v in per.items() if v]
            for _, c in sorted(row):
                out.append(per[c].pop(0))
        return out

    def eta_ms(self, b, now):
        if not self.rate:
            return None
        mine = (0 if b.get('urgent') else 1, 1, len(b['text']))
        ahead = sum(len(q['text']) for q in self.inflight.values()
                    if (q.get('client'), q['id']) != (self.client, b['id']) and
                    (0 if q.get('urgent') else 1, 0 if now - q.get('sent_at', now) >= 10 else 1,
                     len(q['text'])) <= mine)
        return int((ahead + len(b['text'])) / self.rate * 1000)

    def _hold(self, seq, res, now):
        """渡し終えていない返りを控える（受け取りの知らせまで。知らせが来なければ DONE_KEEP 秒で捨てる）。"""
        self.undelivered[seq] = res
        self.cur.held_at[seq] = now

    def note_speed(self, chars, seconds):
        """実物の訳す係が、訳し終えるたびに実測を知らせる（ならして持つ）。"""
        r = chars / max(seconds, 1e-3)
        self.rate = r if not self.rate else 0.7 * self.rate + 0.3 * r

    def finish(self, id_, now):
        """裏の訳す係が 1 文を訳し終えたときに呼ぶ（できた順でよい）。id_ は order() の返す鍵。"""
        if not isinstance(id_, tuple):
            id_ = (self.client, id_)
        q = self.inflight.pop(id_, None)
        if q is None:
            return None
        self.queue -= 1
        self.client = q.pop('client')
        self.cur = self.sess.setdefault(self.client, Sess())
        self.cur.qn -= 1
        saved, self.queue = self.queue, 0          # 受け付け済みの文は流れの加減で断らない
        q.pop('ttl_ms', None)
        q.pop('_fp', None)
        in_at = q.pop('in_at', now)
        if 'deadline_ms' in q and (now - in_at) * 1000 > 3 * q['deadline_ms']:
            # 列の中で古くなった文は、遅れて訳すより捨てる（アプリは端末内の訳をもう出している）
            self.queue = saved
            self.n['expired'] += 1
            res = self._err('expired', id=q['id'], seq=q['seq'])
            self._hold(q['seq'], res, now)
        else:
            res = self._translate(q, now)
            self.queue = saved
            if 'error' in res and 'seq' in q:    # 預かったあとで断ることになった文（途中でモデルを替えた、など）も、取りに来る端末へ必ず届ける
                res['seq'] = q['seq']
                self._hold(q['seq'], res, now)
            res['qms'] = int((now - in_at) * 1000)
        if self.push:
            try:
                if self.push({'type': 'result', 'client': self.client, 'result': res}):
                    pass                 # 押し出せても、受け取りの知らせ（ack）が来るまでは控えを持つ
            except Exception:
                self.push = None         # 下りの道が切れたら、取りに来る形へ戻る
        return res

    def fail(self, id_, now, code='internal'):
        """裏の訳す係が、その 1 文をどうしても訳せなかったときに呼ぶ（ほかの文は続ける。待たせたままにしない）。"""
        if not isinstance(id_, tuple):
            id_ = (self.client, id_)
        q = self.inflight.pop(id_, None)
        if q is None:
            return None
        self.queue -= 1
        self.client = q.get('client', self.client)
        self.cur = self.sess.setdefault(self.client, Sess())
        self.cur.qn -= 1
        res = self._err(code, id=q['id'], seq=q['seq'])
        self._hold(q['seq'], res, now)
        if self.push:
            try:
                self.push({'type': 'result', 'client': self.client, 'result': res})
            except Exception:
                self.push = None
        return res

    def _model(self, mid):
        for m in self.models:
            if m['id'] == mid:
                return m
        return None

    def health(self, now):
        m = self._model(self.model) if self.model else None
        out = self._ok(ready=self.phase == 'ready', phase=self.phase,
                       langs=list(LANGS), caps=list(m['caps']) if m else [],
                       options_schema=list(m.get('options_schema', [])) if m else [],
                       limits={'max_chars': self.max_chars, 'max_history': 6, 'max_glossary': 50,
                               'free_chars': self.free_chars},
                       stop_at=self.stop_at(), idle_stop_at=self.idle_stop_at(),
                       queue=self.queue, window=self.window - self.queue,
                       carriers=list(self.carriers), push=self.push is not None,
                       engines=sorted(set(self.engines) - self.down), clients=len(self.clients))
        if self.model:
            out['model'] = {'id': self.model}    # 無い項目は省く（null を書かない）
        out['gpu_gb'] = round(self.vram, 1)   # GPU の記憶の大きさ。0 = GPU が付いていない（どのモデルも too_big になる理由を画面で言える）
        if self.job:
            out['job'] = self.job['id']
            out['progress'] = self.job.get('progress', 0)
            if self.job.get('step'):
                out['step'] = self.job['step']   # phase より細かい今の段（install / download / load / selftest）。無ければ省く
            eta = self.eta_s(now)
            if eta is not None:
                out['eta_s'] = eta               # 準備の残りの目安（秒）。分からないときは省く
        if self.error:
            out['error_kind'] = self.error   # 'error' は失敗の返りだけに使う（様子の返りは成功）
            if getattr(self, 'error_why', None):
                out['error_why'] = list(self.error_why)   # 失敗の手がかり（例外の名前の行だけ。文は入らない）。無ければ省く
        if self.stop_at() - now <= 300 or self.idle_stop_at() - now <= 300:
            out['warn'] = 'stop_soon'
        return out

    # ---- 入口 ----
    def handle(self, path, body, now, client='a'):
        if path == '/x':
            # まとめ送り: 1 往復に複数の用件（訳・受け取りの知らせ・コマンド）
            if not isinstance(body, dict) or body.get('v') != V:
                return self._err('bad_request')
            outs = []
            for f in body.get('frames', []):
                r = dict(self._one(f.get('path'), dict(f.get('body') or {}, v=V), now, client))
                if not (f.get('noreply') and 'error' not in r):
                    outs.append(r)       # 返事の要らない用件（印・受け取りの知らせ・預け）は返りを省く
            for r in outs:               # まとめ送りの中の返りは、版と起動の番号をくり返さない
                r.pop('v', None); r.pop('boot', None)
            res = {'v': V, 'boot': self.boot, 'replies': outs}
            if self.phase != 'stopped':
                res['st'] = self._st(now)
                self.last_st[client] = res['st']
            return res
        res = dict(self._one(path, body, now, client))   # 控えに状態が混ざらないよう、写しに相乗りさせる
        if self.phase != 'stopped' and path != '/health':
            st = self._st(now)
            if st != self.last_st.get(client) or (isinstance(body, dict) and body.get('st')):
                res['st'] = st           # 状態は変わったときだけ（毎回は送らない）
                self.last_st[client] = st
            if isinstance(body, dict) and body.get('boot') == self.boot and 'error' not in res:
                res.pop('boot', None)    # アプリの覚えと同じ起動なら、起動の番号は送り返さない
        return res

    def _one(self, path, body, now, client='a'):
        self.tick(now)
        if not isinstance(body, dict) or body.get('v') != V:
            return self._err('bad_request')
        body = {k: v for k, v in body.items() if v is not None}   # null は「無い」と同じ
        if self.phase == 'stopped':
            if path == '/health':
                return self._ok(ready=False, phase='stopped', why=self.why)
            return self._err('not_ready', phase='stopped')
        for c in [c for c, seen in self.clients.items() if now - seen > self.client_idle]:
            del self.clients[c]          # 去った端末: 数から外し、その端末の会話・訳の控えも消す
            self.sess.pop(c, None)
            for code in list(self.rooms):
                self.rooms[code].discard(c)
                if not self.rooms[code]:
                    del self.rooms[code]
            for i in [i for i, q in self.inflight.items() if q.get('client') == c]:
                del self.inflight[i]
                self.queue -= 1
        if client not in self.clients and len(self.clients) >= self.max_clients:
            return self._err('too_many')
        self.clients[client] = now
        self.cur = self.sess.setdefault(client, Sess())
        self.client = client
        if path == '/health':
            return self.health(now)
        if path == '/hello':
            return self._ok(use_v=V, cmds=list(CMDS),
                            caps=self.health(now)['caps'])
        if path == '/translate':
            return self._translate(body, now)
        if path == '/cmd':
            return self._cmd(body, now)
        return self._err('bad_request')

    # ---- 訳す ----
    def _translate(self, b, now):
        b = dict(b)
        for k in ('src', 'tgt'):         # 言語は前と同じなら省略できる
            if k in b:
                if b[k] in LANGS:        # 間違った言語の名前は覚えない（次の文まで巻き込まない）
                    self.sticky[k] = b[k]
            elif k in self.sticky:
                b[k] = self.sticky[k]
        for k in ('id', 'src', 'tgt', 'text'):
            if k not in b:
                return self._err('bad_request', missing=k)
        if not isinstance(b['id'], str) or not ID_OK.match(b['id']):
            return self._err('bad_request', missing='id')
        if not isinstance(b['text'], str) or not b['text'].strip():
            return self._err('bad_request', missing='text', id=b['id'])
        if b.get('new_talk'):
            self.history = []
        if 'ack' in b:
            a = b['ack']                 # 数なら「そこまで全部」、並びなら「その番号だけ」（できた順に届くため）
            for s in [s for s in self.undelivered if (s in a if isinstance(a, list) else s <= a)]:
                self.done.pop(self.undelivered[s]['id'], None)
                del self.undelivered[s]
        fp = sentence_mark(b, self.model)
        old = self.done.get(b['id'])
        if old is not None and old.get('_fp') == fp:
            return {k: v for k, v in old.items() if not k.startswith('_')}       # 同じ文の送り直し: 訳し直さずに控えを返す
        # 同じ番号でも、文・言語の組・モデル・添えた物のどれかが違えば別の文として訳す（アプリを開き直すと番号が 1 から始まる版がある。
        # 前の文の訳を返すと、別の文に誤った訳が付く）。前の文の控えは、届けていない分も捨てる。
        # 訳の控え（done）は 10 分で消えるが、届けていない分（undelivered）は受け取りの知らせまで残るので、控えが無くても同じ番号の分を捨てる
        self.done.pop(b['id'], None)
        for s_ in [s_ for s_, r in self.undelivered.items() if r.get('id') == b['id']]:
            del self.undelivered[s_]
        if self.phase != 'ready':
            return self._err('not_ready', phase=self.phase, id=b['id'])
        if b['src'] not in LANGS or b['tgt'] not in LANGS or b['src'] == b['tgt']:
            return self._err('lang', id=b['id'])
        text = b['text']
        if len(text) > self.max_chars:
            return self._err('too_long', id=b['id'])
        if 'sum' in b and b['sum'] != crc(text):
            return self._err('bad_sum', id=b['id'])
        if 'ttl_ms' in b and 'sent_at' in b and (now - b['sent_at']) * 1000 > b['ttl_ms']:
            self.n['expired'] += 1
            return self._err('expired', id=b['id'])
        if max(self.queue, self.cur.qn) >= self.window and not b.get('urgent') and len(text) > self.free_chars \
                or self.cur.qn >= self.window * 2:
            return self._err('busy', id=b['id'], retry_after_ms=1500)
        if b.get('async'):
            # 先頭詰まりを避ける形: 受け口はすぐ返し、訳は裏で進める。結果は pending で取る。
            if 'seq' not in b:
                return self._err('bad_request', missing='seq', id=b['id'])
            key = (self.client, b['id'])
            q0 = self.inflight.get(key)
            if q0 is not None and q0.get('_fp') != fp:
                del self.inflight[key]       # 同じ番号で別の文が来た: 待っている前の文は訳さない（下で新しい文を預かる）
                self.queue -= 1
                self.cur.qn -= 1
            eta = self.eta_ms(b, now)
            if key not in self.inflight:
                if eta is not None and 'deadline_ms' in b and eta > b['deadline_ms']:
                    # 間に合わないと分かっている文は預からない（溜めて遅らせない）。アプリはすぐ端末内で訳す
                    self.n['declined'] = self.n.get('declined', 0) + 1
                    return self._ok(id=b['id'], seq=b['seq'], state='declined', eta_ms=eta)
                q = dict(b); del q['async']; q['in_at'] = now; q['client'] = self.client; q['_fp'] = fp
                q.pop('ack', None); q.pop('new_talk', None)   # 受け付けたときに済ませた。訳し終えたときにもう一度やると、その間に届いた別の訳の控えを消してしまう
                self.inflight[key] = q
                self.queue += 1
                self.cur.qn += 1
            self.last_use = now
            res = self._ok(id=b['id'], seq=b['seq'], state='accepted')
            if eta is not None:
                res['eta_ms'] = eta      # いつ頃できるか。アプリはその頃に 1 回だけ取りに来る
            return res
        if b.get('replaces'):
            self.history = [h for h in self.history if h['id'] != b['replaces']]
        used, extra = self._extra(b)
        alts = b.get('alts') or []
        picked = 0
        try:
            out = self.translate(b['src'], b['tgt'], text, extra)
        except TooLong:
            return self._err('too_long', id=b['id'])
        res = self._ok(id=b['id'], text=out, used=used)
        if getattr(self, 'via', 'main') != 'main':
            res['via'] = self.via        # main 以外の係が訳したときだけ知らせる
        if 'sum' in b:                   # 中身の確かめは、頼まれたときだけ返す
            res.update(len=len(out), sum=crc(out))
        if self.model != self.said_model or 'boot' not in b:
            res['model'] = self.model    # モデル名は替わったときと、覚えの無い相手にだけ
            if 'boot' in b:
                self.said_model = self.model
        if 'seq' in b:
            res['seq'] = b['seq']
            self._hold(b['seq'], res, now)
        if alts:
            res['picked'] = picked
        if 'gsum' in b and b['gsum'] != self.gsum():
            res['need'] = ['glossary']   # 用語集が手元と違う（作り直し後など）→ 次の便で置き直す
        if 'psum' in b and b['psum'] != self.psum:
            res.setdefault('need', []).append('preload')
        if b.get('boot') not in (None, self.boot):
            res['rebooted'] = True       # アプリの覚えと違う起動 → 覚えを捨てて置き直す（訳は止めない）
        if b.get('check') == 'back':
            res['back'] = self.translate(b['tgt'], b['src'], out, {})
        self.done[b['id']] = dict(res, _at=now, _fp=fp)
        code, members = self.room_of(self.client)
        if code and b.get('share', True):
            # 同じ部屋の端末へ、元の文と訳を配る（それぞれの画面に同じ会話が出る）
            self.room_seq = getattr(self, 'room_seq', 0) + 1
            copy = dict(res, **{'from': self.client, 'src_text': text, 'src': b['src'], 'tgt': b['tgt']})
            for c in members - {self.client}:
                if c in self.sess:
                    self.sess[c].shared.append(copy)
                    if self.push:
                        try:
                            self.push({'type': 'shared', 'client': c, 'result': copy})
                        except Exception:
                            self.push = None
        self.history.append({'id': b['id'], 'src': b['src'], 'tgt': b['tgt']})
        self.history = self.history[-6:]
        self.n['translate'] += 1
        self.last_use = now
        return res

    def _extra(self, b, sess=None):
        """訳す係へ渡す添え物と、使った機能の名前。前の文（history）は、アプリがこの文に添えた行だけ（仲立ちは文を持たない）。
        機能の無いモデルには渡さない（used にも入れない）。"""
        s = sess or self.cur
        m = self._model(self.model)
        caps = m['caps'] if m else []
        used = []
        gl = list(self.pre.get('glossary', [])) + list(s.glossary) + list(b.get('glossary') or [])
        if gl and 'glossary' in caps:
            used.append('glossary')
        hist = clean_history(b.get('history')) if 'history' in caps else []
        if hist:
            used.append('history')
        opts = dict(self.pre.get('defaults', {}), **(b.get('options') if isinstance(b.get('options'), dict) else {}))
        if 'style' in opts and 'style' in caps:
            used.append('style')
        return used, {'glossary': gl if 'glossary' in used else [], 'history': hist, 'options': opts,
                      'keep': list(self.pre.get('keep', [])) + list(b.get('keep') or [])}

    def extra_for(self, q):
        """裏の訳す係が、預かった文（inflight の 1 件）を訳すときに渡す添え物。_translate が作る物と同じ。"""
        return self._extra(q, self.sess.get(q.get('client')))[1]

    # ---- コマンド ----
    def _cmd(self, b, now):
        cmd, args, req = b.get('cmd'), b.get('args') or {}, b.get('req')
        if cmd not in CMDS:
            return self._err('unknown_cmd')
        if not isinstance(req, str) or not ID_OK.match(req):
            return self._err('bad_request', missing='req')
        # 控えの答えを返すのは「同じ端末が、同じ合図を同じ中身で、少しの間に送り直したとき」だけ。
        # req だけで見分けると、アプリを開き直して番号が 1 から始まったとき、別の合図（止める、など）が実行されない
        what = mark_of(cmd, json.dumps(args, sort_keys=True, ensure_ascii=False, default=str), b.get('by'))
        old = self.seen_req.get((self.client, req))
        if old is not None and cmd not in FRESH and old[0] == what and now - old[1] <= REQ_KEEP and self._still_true(cmd, old[2]):
            return old[2]
        if cmd in NEEDS_USER and b.get('by') != 'user':
            return self._err('needs_user', req=req)
        res = getattr(self, 'c_' + cmd)(args, now)
        res['req'] = req
        res.setdefault('ok', 'error' not in res)
        if cmd not in FRESH:             # 何度でも実行する合図の返りは控えない（pending の返りには訳が入る。使わない控えに訳を残さない）
            self.seen_req[(self.client, req)] = (what, now, res)
        return res

    def _still_true(self, cmd, res):
        """控えの答えを返してよいか。準備の合図（prepare / switch / fetch）は、そのとき始めた仕事が今も続いている間だけ。
        仕事が終わった・失敗した・取りやめたあとは、もう一度実行する（「受け付けました」と返して何も始めない、を防ぐ）。"""
        if cmd not in HEAVY:
            return True
        return bool(res.get('job') and self.job and self.job['id'] == res['job'])

    def c_status(self, a, now):
        out = self.health(now)
        out['used_min'] = int((now - self.started) // 60)
        return out

    def c_help(self, a, now):
        return self._ok(cmds=[{'cmd': c, 'by': 'user' if c in NEEDS_USER else 'any'} for c in CMDS])

    def c_models(self, a, now):
        return self._ok(models=[{'id': m['id'], 'name': m.get('name', m['id']), 'size_gb': m['size_gb'], 'score': m.get('score'),
                                 'downloaded': m['id'] in self.downloaded,
                                 'fits': m['size_gb'] + 2.5 <= self.vram * 0.92 and self._runs_here(m),
                                 **({} if self._runs_here(m) else {'why': 'gpu'})} for m in self.models])

    def _runs_here(self, m):         # 大きさとは別に、この GPU の世代で動かせるか（一覧の min_cap。世代が分からないときは断らない）
        return not m.get('min_cap') or self.gpu_cap is None or self.gpu_cap >= m['min_cap']

    def _start(self, cmd, a, now):
        m = self._model(a.get('model'))
        if not m:
            return self._err('bad_request', missing='model')
        if m['size_gb'] > self.vram * 0.92:      # 重みだけで枠を超える（GPU が無いときも）
            return self._err('too_big', gpu_gb=round(self.vram, 1))
        if not self._runs_here(m):               # 大きさは足りるが、この GPU では動かせない: 落とし始める前に断る
            return self._err('too_big', gpu_gb=round(self.vram, 1), why='gpu')
        if self.job:
            return self._err('busy', job=self.job['id'])
        self.jobs += 1
        first = 'load' if (m['id'] in self.downloaded and cmd != 'fetch') else 'download'
        self.job = {'id': 'j-%d' % self.jobs, 'cmd': cmd, 'model': m['id'], 'phase': first,
                    'progress': 0, 'back_to': self.phase}
        if cmd != 'fetch':
            self.phase = first
            self.model = None
            self.error = None
            self.error_why = []
        self.last_use = now
        return self._ok(state='accepted', job=self.job['id'], phase=self.phase)

    def c_prepare(self, a, now):
        if self.phase == 'ready' and self.model == a.get('model'):
            return self._ok(state='done', phase='ready')
        return self._start('prepare', a, now)

    def c_switch(self, a, now):          # 別名。prepare が切り替えを兼ねる
        return self.c_prepare(a, now)

    def c_fetch(self, a, now):
        if a.get('model') in self.downloaded:
            return self._ok(state='done')
        return self._start('fetch', a, now)

    def c_cancel(self, a, now):
        if not self.job or (a.get('job') and a['job'] != self.job['id']):
            return self._ok(state='nothing')
        j, self.job = self.job, None
        if j['cmd'] != 'fetch':
            self.phase = 'idle'
        return self._ok(state='cancelled', job=j['id'])

    def c_set(self, a, now):
        if 'idle_min' in a:
            if a['idle_min'] not in (10, 30, 60):
                return self._err('bad_request')
            self.idle_min = a['idle_min']
        if 'max_min' in a:
            if type(a['max_min']) is not int or not 10 <= a['max_min'] <= 720:
                return self._err('bad_request')
            self.max_min = a['max_min']
        return self._ok(idle_min=self.idle_min, max_min=self.max_min)

    def c_extend(self, a, now):
        if a.get('min') not in (15, 30):
            return self._err('bad_request')
        self.max_min += a['min']
        return self._ok(stop_at=self.stop_at())

    def c_ping(self, a, now):
        self.last_use = now
        return self._ok(idle_stop_at=self.idle_stop_at())

    def c_stop(self, a, now):
        # どの段階でも受ける（落としている途中・読み込み中・失敗のあとでも）。
        # mode: drain（既定。残りの訳を返してから）/ now（残りを捨ててすぐ）。
        left = [] if a.get('mode') == 'now' else sorted(self.undelivered.values(), key=lambda r: r['seq'])
        self._stop()
        return self._ok(state='stopping', bye=True, results=left,
                        used_min=int((now - self.started) // 60))

    def c_selftest(self, a, now):
        if self.phase != 'ready':
            return self._err('not_ready', phase=self.phase)
        return self._ok(**self._selftest())

    def c_glossary(self, a, now):
        items = a.get('items') or []
        if a.get('mode', 'replace') == 'replace':
            self.glossary = []
        self.glossary += items
        self.glossary = self.glossary[:50]
        return self._ok(count=len(self.glossary), gsum=self.gsum())

    def c_preload(self, a, now):
        # 固定のデータを先にまとめて預かる。準備中（落としている間）でも受ける。
        # parts: glossary（ヒント表・自分の言葉）/ keep（名前）/ defaults（文体・相手）/ phrases（決まった言い方）
        parts = a.get('parts') or {}
        for k in parts:
            if k not in ('glossary', 'keep', 'defaults', 'phrases'):
                return self._err('bad_request', missing=k)
        if a.get('mode', 'replace') == 'replace':
            self.pre = {}
        self.pre.update(parts)
        self.psum = crc(repr(sorted(self.pre.items())))
        return self._ok(psum=self.psum, counts={k: len(v) for k, v in self.pre.items()})

    def c_join(self, a, now):
        # 部屋に入る。合言葉（6 字以上）は最初の端末の画面に出し、もう 1 台に本人が入れる
        code = a.get('room') or ''
        if len(code) < 6:
            return self._err('bad_request', missing='room')
        self.c_leave(a, now)
        self.rooms.setdefault(code, set()).add(self.client)
        return self._ok(members=len(self.rooms[code]))

    def c_leave(self, a, now):
        for code in list(self.rooms):
            self.rooms[code].discard(self.client)
            if not self.rooms[code]:
                del self.rooms[code]
        self.cur.shared = []
        return self._ok(state='done')

    def c_route(self, a, now):
        # 言語の組ごとに訳す係を決める（例: {"ja>vi": "m2"}）。空なら全部 main
        routes = a.get('routes') or {}
        for k, name in routes.items():
            if name not in self.engines:
                return self._err('bad_request', missing=name)
        self.routes = dict(routes)
        self.down = set()
        return self._ok(routes=dict(self.routes), engines=sorted(self.engines))

    def c_reset(self, a, now):
        n = len(self.history) + len(self.glossary)
        self.history, self.glossary = [], []
        return self._ok(cleared=n)

    def c_stats(self, a, now):
        return self._ok(counts=dict(self.n), marks=dict(self.marks))

    def c_rekey(self, a, now):
        return self._ok(state='done')

    def c_forget(self, a, now):
        if a.get('model') == self.model or (self.job and self.job['model'] == a.get('model')):
            return self._err('busy')
        self.downloaded.discard(a.get('model'))
        return self._ok(state='done')

    def c_pending(self, a, now):
        for s_ in a.get('got', []):        # 受け取り済みの番号を消してから、残りを全部返す
            r = self.undelivered.pop(s_, None)
            if r:
                self.done.pop(r['id'], None)
        since = a.get('since', 0)
        if self.cur.shared:
            shared, self.cur.shared = self.cur.shared, []
            return self._ok(results=[r for s, r in sorted(self.undelivered.items()) if s > since],
                            shared=shared)
        return self._ok(results=[r for s, r in sorted(self.undelivered.items()) if s > since])

    def c_alt(self, a, now):
        r = self.done.get(a.get('id'))
        if not r:
            return self._err('expired')
        return self._ok(id=a['id'], text=r['text'] + ' (alt)')

    def c_mark(self, a, now):
        k = a.get('kind')
        if k not in ('wrong', 'neg', 'num', 'med', 'other'):
            return self._err('bad_request')
        self.marks[k] = self.marks.get(k, 0) + 1
        return self._ok(count=self.marks[k])

    def c_clients(self, a, now):
        return self._ok(count=len(self.clients), max=self.max_clients)

    def c_back(self, a, now):
        r = self.done.get(a.get('id'))
        if not r:
            return self._err('expired')
        return self._ok(id=a['id'], text='<back>' + r['text'])

    def c_warm(self, a, now):
        if self.phase != 'ready':
            return self._err('not_ready', phase=self.phase)
        return self._ok(results=[{'src': i['src'], 'tgt': i['tgt'],
                                  'text': self.translate(i['src'], i['tgt'], i['text'], {})}
                                 for i in a.get('items', [])])

    def c_term(self, a, now):
        if self.phase != 'ready':
            return self._err('not_ready', phase=self.phase)
        return self._ok(text=self.translate(a['src'], a['tgt'], a['word'], {}))
