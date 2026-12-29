"""運び方 file（filecarrier.py）の机上検証。python3 bigtr/test_filecarrier.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from middle import Middle
from filecarrier import run

MODELS = [{'id': 'm1', 'size_gb': 17, 'caps': []}]


class Fake:
    def __init__(self, fail=None): self.fail = fail
    def download(self, m, progress): time.sleep(0.02)
    def load(self, m, progress):
        if self.fail == 'oom': raise MemoryError()
    def translate_batch(self, items):
        time.sleep(0.0005 * max(len(i[2]) for i in items))
        return ['[%s>%s]%s' % (s, t, x) for s, t, x, e in items]


def go(lines, fail=None):
    out = []
    m = Middle(MODELS, Fake(fail), 'b1', own=[('ja', 'ne', 'a')], carriers=('file',))
    st = run(m, [json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x for x in lines], out.append, wait_s=20)
    m.close()
    return st, [json.loads(x) for x in out]


PREP = {'path': '/cmd', 'body': {'req': 'p1', 'cmd': 'prepare', 'args': {'model': 'm1'}, 'by': 'user'}}
def tr(i, text, **kw):
    return {'path': '/translate', 'body': dict({'id': i, 'src': 'ja', 'tgt': 'ne', 'text': text}, **kw)}

# 1) 準備 → 200 文（window 4 を超える量）→ 全部が 1 回ずつ、正しい訳で返る
st, out = go([PREP] + [tr('s%d' % i, 'あ' * (1 + i % 40)) for i in range(200)])
res = {r['id']: r for r in out if r.get('id', '').startswith('s')}
assert st == {'lines': 201, 'bad': 0, 'left': 0}, st
assert len(res) == 200 and len([r for r in out if r.get('id', '').startswith('s')]) == 200
assert all(res['s%d' % i]['text'] == '[ja>ne]' + 'あ' * (1 + i % 40) for i in range(200))
assert not any(r.get('error') for r in out), [r for r in out if r.get('error')][:3]

# 2) 壊れた行は 1 行ぶんのエラーにして、残りは続ける
st, out = go([PREP, '{こわれた', tr('a', 'はい'), {'body': {}}])
assert st['bad'] == 2 and [r['text'] for r in out if r.get('id') == 'a'] == ['[ja>ne]はい'], (st, out)

# 3) 準備に失敗したら、訳の行は not_ready で返る（黙って捨てない）
st, out = go([PREP, tr('a', 'はい')], fail='oom')
assert any(r.get('error') == 'not_ready' for r in out), out

# 4) 準備なしの行だけ → not_ready。締め切りつきでも、ファイルでは断らない
st, out = go([tr('a', 'はい')])
assert out[0].get('error') == 'not_ready', out
st, out = go([PREP, tr('long', 'な' * 150, deadline_ms=1), tr('b', 'はい', deadline_ms=1)])
assert {r['id'] for r in out if 'text' in r} == {'long', 'b'}, out
print('file: 4 場面 OK')
