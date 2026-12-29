"""仕様書 第 2 版の 9.2「足す試験」。python3 bigtr/test_spec2.py（本物の機械は使わない）"""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from proto import Hub, strict_check
from middle import Middle
from engine_vllm import clean

M = [{'id': 'm', 'size_gb': 17.2, 'caps': []}, {'id': 'mid', 'size_gb': 21, 'caps': []}, {'id': 'big', 'size_gb': 40, 'caps': []}]
OWN = [('ja', 'ne', 'こんにちは'), ('ja', 'vi', 'こんにちは'), ('ne', 'ja', 'नमस्ते'), ('vi', 'ja', 'Xin chào')]
GOOD = {'ne': 'नमस्ते', 'vi': 'Xin chào', 'ja': 'こんにちは'}
n = 0


def ok(name, cond):
    global n
    n += 1
    assert cond, name
    print('OK  ', name)


def cmd(h, c, now, by='user', **a):
    cmd.i += 1
    return h.handle('/cmd', {'v': 1, 'req': 'r%d' % cmd.i, 'cmd': c, 'args': a, 'by': by}, now)
cmd.i = 0


def hub(tr, **kw):
    return Hub(M, tr, 'b1', now=0, own=OWN, check=strict_check, **kw)


def prep(h, now=1):
    r = cmd(h, 'prepare', now, model='m'); h.advance_job(); h.advance_job(); return r


# 訳の後始末
ok('後始末: 考えを取る', clean('ja', '<think>考え</think>訳') == '訳')
ok('後始末: 印より後ろを捨てる', clean('ja', '訳<|plamo:tag|>余り') == '訳')
ok('後始末: 空白と改行', clean('vi', ' \n Xin chào \n') == 'Xin chào')
ok('後始末: 引用符', clean('ja', '「訳」') == '訳' and clean('vi', '"Xin"') == 'Xin')
ok('後始末: ne の数字だけ替える', clean('ne', 'ज्वरो ३८') == 'ज्वरो 38' and clean('ja', '३८') == '३८')

# 自己試験
for name, tr in [('良いモデル', lambda s, t, x, e: GOOD[t]), ('そのまま返す', lambda s, t, x, e: x),
                 ('別の言語で返す', lambda s, t, x, e: 'Hello'), ('書き続ける', lambda s, t, x, e: GOOD[t] * 200),
                 ('空を返す', lambda s, t, x, e: ' ')]:
    h = hub(tr); prep(h)
    want = 'ready' if name == '良いモデル' else 'error'
    ok('自己試験: %s → %s' % (name, want), h.phase == want and (want == 'ready' or h.health(2)['error_kind'] == 'selftest'))

# GPU と大きさ
h = hub(lambda s, t, x, e: GOOD[t], vram_gb=0)
ok('GPU なし: どのモデルも too_big、何も始めない', cmd(h, 'prepare', 1, model='m')['error'] == 'too_big' and h.job is None)
h = hub(lambda s, t, x, e: GOOD[t], vram_gb=24.15)
f = {m['id']: m['fits'] for m in cmd(h, 'models', 1, by='app')['models']}
ok('fits は目安、too_big は重みだけで超えるとき', f == {'m': True, 'mid': False, 'big': False}
   and cmd(h, 'prepare', 1, model='big')['error'] == 'too_big' and cmd(h, 'prepare', 1, model='mid')['state'] == 'accepted')

# 時間
h = hub(lambda s, t, x, e: GOOD[t]); cmd(h, 'set', 0, idle_min=10); cmd(h, 'prepare', 1, model='m')
h.handle('/health', {'v': 1}, 300); r = h.handle('/health', {'v': 1}, 660)
ok('準備中は「使わない時間」を数えない', r['phase'] == 'download')
ok('準備中でも上限では止まる', h.handle('/health', {'v': 1}, 3601) == {'v': 1, 'boot': 'b1', 'ready': False, 'phase': 'stopped', 'why': 'max'})
h = hub(lambda s, t, x, e: GOOD[t]); prep(h)
ok('ready からは数える', h.handle('/health', {'v': 1}, 1 + 30 * 60 + 1)['phase'] == 'stopped')

# 入口の確かめ
h = hub(lambda s, t, x, e: GOOD[t]); prep(h)
T = lambda **b: h.handle('/translate', dict({'v': 1, 'src': 'ja', 'tgt': 'ne'}, **b), 2)
ok('空の text', T(id='a', text='  ')['error'] == 'bad_request')
ok('形の違う id', T(id='a b', text='あ')['error'] == 'bad_request' and T(id=5, text='あ')['error'] == 'bad_request')
ok('null は無いのと同じ', T(id='a1', text='あ')['text'] and h.handle('/translate', {'v': 1, 'id': 'a2', 'src': None, 'tgt': None, 'text': 'あ'}, 2).get('text'))
ok('範囲の外の max_min', all(cmd(h, 'set', 2, max_min=v).get('error') == 'bad_request' for v in (-5, 5, 721, 1.5, 'x')) and h.max_min == 60)
ok('prepare の重なり', cmd(h, 'prepare', 2, model='m')['state'] == 'done')
ok('model なし・タップなし', cmd(h, 'prepare', 2).get('error') == 'bad_request' and cmd(h, 'prepare', 2, by='app', model='m')['error'] == 'needs_user')


# 続けて失敗
class Eng:
    bad = False
    def download(self, m, p): pass
    def load(self, m, p): pass
    def unload(self): pass
    def translate_batch(self, items):
        if Eng.bad:
            raise RuntimeError
        return [GOOD[t] for s, t, x, e in items]


m = Middle(M, Eng(), 'b1', own=OWN, check=strict_check)
m.handle('/cmd', {'v': 1, 'req': 'p', 'cmd': 'prepare', 'args': {'model': 'm'}, 'by': 'user'})
t0 = time.time()
while not m.handle('/health', {'v': 1})['ready'] and time.time() - t0 < 5: time.sleep(0.02)
Eng.bad = True
for i in range(3):
    try:
        m.handle('/translate', {'v': 1, 'id': 'f%d' % i, 'src': 'ja', 'tgt': 'ne', 'text': 'あ%d' % i})
    except RuntimeError:
        pass
hh = m.handle('/health', {'v': 1})
ok('モデルのサーバーが 3 回続けて失敗 → error', hh['phase'] == 'error' and hh['error_kind'] == 'load' and 'model' not in hh)
m.close()
print('spec2: %d 件 OK' % n)
