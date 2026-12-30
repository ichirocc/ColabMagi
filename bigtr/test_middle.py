"""仲立ち（middle.py）の机上検証。python3 bigtr/test_middle.py"""
import sys, os, time, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from middle import Middle

MODELS = [{'id': 'm1', 'size_gb': 17, 'caps': ['glossary', 'history']},
          {'id': 'm2', 'size_gb': 17, 'caps': []}]


class Fake:
    """字数に比例して時間がかかる偽のモデル（1 字 2 ms）。"""
    def __init__(self, fail=None):
        self.fail = fail; self.batches = []; self.busy = 0; self.max_busy = 0
    def download(self, m, progress):
        if self.fail == 'download': raise IOError()
        progress('download', 50); time.sleep(0.05)
    def load(self, m, progress):
        if self.fail == 'oom': raise MemoryError()
        time.sleep(0.05); self.model = m
    def translate_batch(self, items):
        self.batches.append([len(i[2]) for i in items])
        self.busy += 1; self.max_busy = max(self.max_busy, self.busy)     # 同時に動いている訳の数
        time.sleep(0.002 * max(len(i[2]) for i in items))
        self.busy -= 1
        return ['[%s>%s]%s' % (s, t, x) for s, t, x, e in items]


def wait(f, sec=3):
    t = time.time()
    while time.time() - t < sec:
        if f(): return True
        time.sleep(0.01)
    return False

n = [0]
def cmd(m, name, args=None, by='user'):
    n[0] += 1
    return m.handle('/cmd', {'v': 1, 'req': 'r%d' % n[0], 'cmd': name, 'args': args or {}, 'by': by})

def up(m, model='m1', **kw):
    assert cmd(m, 'prepare', {'model': model})['state'] == 'accepted'
    assert wait(lambda: m.hub.phase == 'ready'), (m.hub.phase, m.hub.error)

def send(m, i, seq, text, **more):
    b = {'v': 1, 'id': i, 'seq': seq, 'src': 'ja', 'tgt': 'ne', 'text': text, 'async': True}
    b.update(more)
    return m.handle('/translate', b)

T = []
def t(f): T.append(f); return f

@t
def 受け口はすぐ返り_準備は裏で進む():
    m = Middle(MODELS, Fake(), 'b1', own=[('ja', 'ne', 'a')])
    t0 = time.time(); r = cmd(m, 'prepare', {'model': 'm1'}); dt = time.time() - t0
    assert r['state'] == 'accepted' and dt < 0.03, dt
    assert m.handle('/health', {'v': 1})['ready'] is False        # 準備中も受け口は答える
    assert wait(lambda: m.handle('/health', {'v': 1})['ready'])
    m.close()

@t
def 準備の段の名前と進みが様子に出る():
    class Slow(Fake):
        def download(self, m, progress):
            progress('install', 0); time.sleep(0.15)
            progress('download', 30); time.sleep(0.15)
        def load(self, m, progress):
            progress('load', 10); time.sleep(0.15); self.model = m
    m = Middle(MODELS, Slow(), 'b1', own=[('ja', 'ne', 'a')]); cmd(m, 'prepare', {'model': 'm1'})
    seen = []
    def look():
        h = m.handle('/health', {'v': 1})
        if h.get('step') and h['step'] not in seen:
            seen.append(h['step'])
        return h['ready']
    assert wait(look)
    assert seen[:3] == ['install', 'download', 'load'], seen       # 自己試験の段は一瞬なので、見えないことがある
    h = m.handle('/health', {'v': 1})
    assert 'step' not in h and 'eta_s' not in h and h['gpu_gb'] == 24
    m.close()

@t
def 短い文が長い文を追い越す():
    got = []
    m = Middle(MODELS, Fake(), 'b1', push=lambda x: got.append(x['result']['id']) or True, max_batch=1)
    up(m)
    send(m, 'long', 1, 'な' * 150); time.sleep(0.02)                # 長い文を訳し始める
    send(m, 'mid', 2, 'ち' * 60); send(m, 'short', 3, 'はい')
    assert wait(lambda: len(got) == 3)
    assert got == ['long', 'short', 'mid'], got                    # 待っている中では短い順
    m.close()

@t
def まとめて訳す():
    f = Fake(); m = Middle(MODELS, f, 'b1', max_batch=8); up(m)
    with m.lock:                                                   # 同時に 5 文たまった状態を作る
        for i in range(5):
            send(m, 'u%d' % i, i + 1, 'あ' * (5 + i))
    assert wait(lambda: len(m.hub.undelivered) == 5)
    assert max(len(b) for b in f.batches) >= 4, f.batches          # まとめ訳の係（Kaggle）は、1 回にまとめて渡す
    assert m.hub.rate and m.hub.rate > 100
    m.close()

@t
def 同時に届いた文は重ねて訳す():
    f = Fake(); m = Middle(MODELS, f, 'b1', max_batch=8, overlap=True); up(m); f.max_busy = 0; m.hub.window = 1000
    with m.lock:                                                   # 同時に 5 文たまった状態を作る
        for i in range(5):
            send(m, 'u%d' % i, i + 1, 'あ' * (100 + i))
    t0 = time.time()
    assert wait(lambda: len(m.hub.undelivered) == 5)
    assert f.max_busy >= 4 and time.time() - t0 < 0.6, (f.max_busy, time.time() - t0)   # 1 文 0.2 秒。順番なら 1 秒かかる
    assert m.hub.rate and m.hub.rate > 100
    m.close()

@t
def 訳している途中に届いた文もすぐ訳し始める():
    f = Fake(); m = Middle(MODELS, f, 'b1', max_batch=8, overlap=True); up(m); f.max_busy = 0; m.hub.window = 1000
    t0 = time.time()
    send(m, 'a', 1, 'な' * 250); time.sleep(0.15)                  # 0.5 秒かかる文を訳している途中に
    send(m, 'b', 2, 'に' * 250)                                    # 次の文が届く
    assert wait(lambda: len(m.hub.undelivered) == 2)
    dt = time.time() - t0
    assert f.max_busy == 2 and dt < 0.9, (f.max_busy, dt)          # 前の文を待つと 1.0 秒。重ねるので 0.65 秒ほど
    f.max_busy = 0
    with m.lock:
        for i in range(12):
            send(m, 'c%d' % i, 10 + i, 'ぬ' * 100)
    assert wait(lambda: len(m.hub.undelivered) == 14) and f.max_busy == 8, f.max_busy   # 同時は 8 文まで。残りは空きしだい
    send(m, 'a', 30, 'な' * 250)                                   # 同じ番号・同じ文の送り直しは、訳し直さない
    n = len(f.batches); time.sleep(0.1)
    assert len(f.batches) == n
    m.close()

@t
def 訳している最中でも止まる():
    m = Middle(MODELS, Fake(), 'b1', max_batch=1); up(m)
    send(m, 'long', 1, 'な' * 400); time.sleep(0.05)
    t0 = time.time(); r = cmd(m, 'stop'); dt = time.time() - t0
    assert r['bye'] and dt < 0.05, dt
    time.sleep(1.0)
    assert m.hub.undelivered == {} and m.hub.done == {} and not m.alive
    assert m.handle('/translate', {'v': 1, 'id': 'x', 'src': 'ja', 'tgt': 'ne', 'text': 'a'})['error'] == 'not_ready'

@t
def 落とすのに失敗_記憶が足りない():
    m = Middle(MODELS, Fake(fail='download'), 'b1'); cmd(m, 'prepare', {'model': 'm1'})
    assert wait(lambda: m.hub.phase == 'error') and m.hub.error == 'download'; m.close()
    m = Middle(MODELS, Fake(fail='oom'), 'b1'); cmd(m, 'prepare', {'model': 'm1'})
    assert wait(lambda: m.hub.phase == 'error') and m.hub.error == 'oom'; m.close()

@t
def 失敗の手がかりの行が様子に出る():
    import subprocess

    class Why(Fake):
        def __init__(self, fail, exc=None):
            Fake.__init__(self, fail); self.exc = exc
        def download(self, m, progress):
            if self.exc: raise self.exc
            Fake.download(self, m, progress)
        def diag(self):
            return {'why': ['torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB', 'ValueError: こんにちは が長すぎます',
                            'RuntimeError: Engine core initialization failed'] + ['E%d: x' % i for i in range(9)] + ['K' * 500],
                    'pip.log': 'Collecting vllm\n\nERROR: No matching distribution found for vllm==9.9\n'}
    m = Middle(MODELS, Why('oom'), 'b1'); cmd(m, 'prepare', {'model': 'm1'})
    assert wait(lambda: m.hub.phase == 'error')
    h = m.handle('/health', {'v': 1})
    w = h['error_why']
    assert h['error_kind'] == 'oom' and w[0].startswith('MemoryError') and w[1].startswith('torch.OutOfMemoryError'), w
    assert len(w) <= 6 and all(x.isascii() and len(x) <= 200 for x in w), w          # 文が混じり得る行（ASCII でない行）は出さない
    cmd(m, 'prepare', {'model': 'm1'})                                              # やり直しを頼んだら、前の手がかりは消える
    assert 'error_why' not in m.handle('/health', {'v': 1}); m.close()
    m = Middle(MODELS, Why(None, subprocess.CalledProcessError(1, ['pip', 'install'])), 'b1'); cmd(m, 'prepare', {'model': 'm1'})
    assert wait(lambda: m.hub.phase == 'error')
    w = m.handle('/health', {'v': 1})['error_why']
    assert w[0].startswith('CalledProcessError') and 'No matching distribution' in w[-1] and not any('OutOfMemory' in x for x in w), w
    m.close()                                                                        # 落とす段では、エンジンの起動の記録を読まない
    m = Middle(MODELS, Fake(), 'b1'); up(m)
    assert 'error_why' not in m.handle('/health', {'v': 1}); m.close()               # 成功した準備には付かない

@t
def 準備の取りやめ():
    m = Middle(MODELS, Fake(), 'b1'); cmd(m, 'prepare', {'model': 'm1'})
    assert cmd(m, 'cancel')['state'] == 'cancelled'
    time.sleep(0.3)
    assert m.hub.phase == 'idle' and m.hub.model is None
    m.close()

@t
def モデルを替えても会話は切れない():
    m = Middle(MODELS, Fake(), 'b1', own=[('ja', 'ne', 'a')]); up(m)
    send(m, 'u1', 1, 'はい'); assert wait(lambda: 1 in m.hub.undelivered)
    cmd(m, 'prepare', {'model': 'm2'})
    r = send(m, 'u2', 2, 'はい')                                    # 替えている間は「まだ」とすぐ分かる
    assert r['error'] == 'not_ready'
    assert wait(lambda: m.hub.phase == 'ready' and m.hub.model == 'm2')
    assert send(m, 'u2', 2, 'はい')['state'] == 'accepted' and wait(lambda: 2 in m.hub.undelivered)
    assert m.hub.boot == 'b1'                                      # 起動の番号はそのまま＝アプリの覚えは生きる
    m.close()

@t
def たくさんの受け口が同時に来ても壊れない():
    m = Middle(MODELS, Fake(), 'b1', max_batch=8); up(m); m.hub.window = 1000
    def go(k):
        for i in range(25):
            send(m, 'c%d-%d' % (k, i), k * 100 + i + 1, 'あ' * (1 + i % 7))
    th = [threading.Thread(target=go, args=(k,)) for k in range(4)]
    [x.start() for x in th]; [x.join() for x in th]
    assert wait(lambda: len(m.hub.undelivered) == 100, 10), len(m.hub.undelivered)
    assert m.hub.queue == 0 and m.hub.inflight == {}
    m.close()

@t
def 複数の端末から同時に来ても混ざらない():
    m = Middle(MODELS, Fake(), 'b1', max_batch=8); up(m); m.hub.window = 1000; m.hub.max_clients = 5
    def go(c):
        for i in range(25):
            m.handle('/translate', {'v': 1, 'id': 'u%d' % i, 'seq': i + 1, 'src': 'ja', 'tgt': 'ne',
                                    'text': c * (1 + i % 7), 'async': True}, client=c)
    th = [threading.Thread(target=go, args=(c,)) for c in 'ABCD']
    [x.start() for x in th]; [x.join() for x in th]
    assert wait(lambda: all(len(m.hub.sess[c].undelivered) == 25 for c in 'ABCD'), 10)
    for c in 'ABCD':                                   # 各端末の訳は、その端末の文だけ
        r = m.handle('/cmd', {'v': 1, 'req': 'p' + c, 'cmd': 'pending'}, client=c)['results']
        assert len(r) == 25 and all(set(x['text'][7:]) == {c} for x in r), c
    assert m.hub.queue == 0 and m.hub.inflight == {}
    m.close()

@t
def 訳している間に同じ番号で別の文が来たら_新しい文の訳を返す():
    # アプリを開き直すと番号が 1 から始まる版がある。前の文を訳している最中に、同じ番号の別の文が届く場面
    f = Fake(); m = Middle(MODELS, f, 'b1', own=[('ja', 'ne', 'a')]); up(m)
    old = 'ふるい' * 60                                           # 訳すのに 0.36 秒かかる文
    send(m, 'u-1', 1, old)
    assert wait(lambda: [180] in f.batches)                       # 前の文を訳し始めた
    assert send(m, 'u-1', 1, 'あたらしい文')['state'] == 'accepted'
    assert wait(lambda: m.hub.inflight == {} and m.hub.queue == 0)
    r = m.handle('/cmd', {'v': 1, 'req': 'p-1', 'cmd': 'pending', 'args': {}})['results']
    assert [x['text'] for x in r] == ['[ja>ne]あたらしい文'], [x.get('text', '')[:20] for x in r]   # 前の文の訳は、どこにも出ない
    assert [6] in f.batches                                       # 新しい文は、次の回でまとめて訳した
    m.close()

@t
def 重ねて訳す形でも_止める_入れ替える_続けて失敗が効く():
    f = Fake(); m = Middle(MODELS, f, 'b1', max_batch=8, overlap=True, own=[('ja', 'ne', 'a')]); up(m); m.hub.window = 1000
    send(m, 'u-1', 1, 'ふるい' * 60); time.sleep(0.05)             # 0.36 秒かかる文を訳している途中に、同じ番号で別の文
    assert send(m, 'u-1', 1, 'あたらしい文')['state'] == 'accepted'
    assert wait(lambda: m.hub.inflight == {} and m.hub.queue == 0)
    r = m.handle('/cmd', {'v': 1, 'req': 'p-9', 'cmd': 'pending', 'args': {}})['results']
    assert [x['text'] for x in r] == ['[ja>ne]あたらしい文'], [x.get('text', '')[:20] for x in r]
    class Bad(Fake):                                               # 訳す係が毎回失敗する
        def translate_batch(self, items):
            if len(items[0][2]) > 3: raise IOError()
            return super().translate_batch(items)
    b = Bad(); m2 = Middle(MODELS, b, 'b2', max_batch=8, overlap=True); up(m2); m2.hub.window = 1000
    for i in range(4):
        send(m2, 'x%d' % i, i + 1, 'だめな文です')
    assert wait(lambda: m2.hub.phase == 'error'), m2.hub.phase      # 続けて失敗: 使えますのままにしない
    assert m2.hub.inflight == {}
    send(m, 'long', 5, 'な' * 400); time.sleep(0.05)
    assert cmd(m, 'stop')['bye']
    time.sleep(1.0)
    assert m.hub.done == {} and not m.alive                        # 止めたあとに訳し終えた文は、どこにも残らない
    m.close(); m2.close()

@t
def 前の文と設定は_どの形でも訳す係へ渡る():
    row = {'src': 'ja', 'text': 'お茶をどうぞ', 'tgt': 'ne', 'out': 'चिया'}
    class Keep(Fake):
        def translate_batch(self, items):
            self.items = getattr(self, 'items', []) + [i for i in items if i[2] != 'a']
            return Fake.translate_batch(self, items)
    for overlap in (False, True):
        e = Keep(); m = Middle(MODELS, e, 'b1', own=[('ja', 'ne', 'a')], overlap=overlap); up(m)
        send(m, 'u1', 1, 'はい', history=[row, 'ちがう形'], options={'rules': ['no_add']})
        send(m, 'u2', 2, 'いいえ')
        assert wait(lambda: len(cmd(m, 'pending')['results']) == 2)
        got = {i[2]: i[3] for i in e.items}
        assert got['はい']['history'] == [row] and got['はい']['options'] == {'rules': ['no_add']} and got['いいえ']['history'] == [], got
        rs = {r['id']: r for r in cmd(m, 'pending')['results']}
        assert rs['u1']['used'] == ['history'] and rs['u2']['used'] == []
        r = m.handle('/translate', {'v': 1, 'id': 'u3', 'src': 'ja', 'tgt': 'ne', 'text': 'どうも', 'history': [row]})   # 返りを待つ形でも同じ
        assert r['used'] == ['history'] and e.items[-1][3]['history'] == [row]
        assert 'お茶' not in repr(m.hub.done) + repr(m.hub.undelivered) + repr(m.hub.history) + repr(m.hub.inflight)   # 前の文は、訳し終えたら残らない
        m.close()
    e = Keep(); m = Middle(MODELS, e, 'b1', own=[('ja', 'ne', 'a')], overlap=True); up(m, 'm2')   # 機能の無いモデルには渡さない
    send(m, 'u1', 1, 'はい', history=[row])
    assert wait(lambda: len(cmd(m, 'pending')['results']) == 1) and e.items[-1][3]['history'] == []
    m.close()

@t
def 長すぎて入らない文は_その文だけ断り_係の失敗に数えない():
    class Long(Fake):
        def translate_batch(self, items):
            return [None if len(i[2]) > 5 else '[%s>%s]%s' % (i[0], i[1], i[2]) for i in items]
    for overlap in (False, True):
        m = Middle(MODELS, Long(), 'b1', own=[('ja', 'ne', 'a')], overlap=overlap); up(m)
        for k in range(4):                                         # 返りを待つ形: 何文続いても「使えます」のまま
            r = m.handle('/translate', {'v': 1, 'id': 's%d' % k, 'src': 'ja', 'tgt': 'ne', 'text': 'ながいながい文'})
            assert r['error'] == 'too_long' and r['id'] == 's%d' % k, r
        for k in range(4):                                         # 預かる形でも同じ
            send(m, 'u%d' % k, k + 1, 'ながいながい文')
        assert wait(lambda: len(cmd(m, 'pending')['results']) == 4)
        assert {r['error'] for r in cmd(m, 'pending')['results']} == {'too_long'} and m.hub.phase == 'ready' and m.fails == 0
        assert m.handle('/translate', {'v': 1, 'id': 's9', 'src': 'ja', 'tgt': 'ne', 'text': 'はい'})['text'] == '[ja>ne]はい'
        m.close()

@t
def できた訳を取りに来た側は_少しだけ待たせてもらえる():
    m = Middle(MODELS, Fake(), 'b1', own=[('ja', 'ne', 'a')], overlap=True); up(m)
    assert m.hub.window == 8                                       # 重ねて訳せる数までは預かる
    t0 = time.time(); r = cmd(m, 'pending', {'hold_ms': 150}); dt = time.time() - t0
    assert r['results'] == [] and 0.12 <= dt < 0.4, dt             # 何も無ければ、頼まれた時間だけ待って空で返る
    send(m, 'u1', 1, 'あ' * 40)                                    # 80 ms かかる文
    t0 = time.time(); r = cmd(m, 'pending', {'hold_ms': 5000}); dt = time.time() - t0
    assert [x['id'] for x in r['results']] == ['u1'] and dt < 0.28, dt   # できたらすぐ返る（上限 0.3 秒より前）
    t0 = time.time(); r = cmd(m, 'pending', {'hold_ms': 5000, 'got': [1]}); dt = time.time() - t0
    assert r['results'] == [] and 0.25 <= dt < 0.6, dt             # 受け取り済みの分だけなら待つ。どれだけ長く頼まれても 0.3 秒まで
    t0 = time.time(); cmd(m, 'pending', {'hold_ms': 'x'}); cmd(m, 'pending', {'hold_ms': -5}); cmd(m, 'pending', {'got': 'x'})
    assert time.time() - t0 < 0.1                                  # 形の合わない頼みは待たない（断りもしない）
    send(m, 'u2', 2, 'あ' * 100)                                   # 待っている間も、ほかの受け口は止まらない
    box = []
    th = threading.Thread(target=lambda: box.append(cmd(m, 'pending', {'hold_ms': 300}))); th.start()
    time.sleep(0.05); t0 = time.time(); h = m.handle('/health', {'v': 1}); dt = time.time() - t0
    assert h['ready'] and dt < 0.05, dt
    th.join(2); assert [x['id'] for x in box[0]['results']] == ['u2']
    cmd(m, 'stop'); t0 = time.time(); cmd(m, 'pending', {'hold_ms': 300}); assert time.time() - t0 < 0.1   # 止めたあとは待たない
    m.close()

bad = 0
for f in T:
    try:
        f(); print('OK  ', f.__name__)
    except AssertionError as e:
        bad += 1; print('NG  ', f.__name__, '|', e)
print('%d 件中 %d 件が NG' % (len(T), bad))
sys.exit(1 if bad else 0)
