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
        time.sleep(0.002 * max(len(i[2]) for i in items))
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
    assert max(len(b) for b in f.batches) >= 4, f.batches
    assert m.hub.rate and m.hub.rate > 100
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

bad = 0
for f in T:
    try:
        f(); print('OK  ', f.__name__)
    except AssertionError as e:
        bad += 1; print('NG  ', f.__name__, '|', e)
print('%d 件中 %d 件が NG' % (len(T), bad))
sys.exit(1 if bad else 0)
