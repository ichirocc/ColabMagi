"""エンジンをしまう段・入れる段・まとめ訳のノートブックの机上検証（偽の pip、偽の vLLM）。本物の Kaggle では動かしていない。python3 bigtr/test_kaggle_env.py"""
import io, json, os, sys, tempfile, types, contextlib
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import kaggle_env
d = tempfile.mkdtemp(); calls = []
def R(rc=0): return types.SimpleNamespace(returncode=rc, stdout='', stderr='x')
def pip_ok(cmd, **kw):
    calls.append(cmd)
    if 'download' in cmd:
        o = cmd[cmd.index('-d') + 1]; open(o + '/vllm-0.36.0-py3-none-any.whl', 'w').write('w')
    return R()
assert kaggle_env.store(d + '/e0', run=lambda c, **k: R(1))['why'] == 'download' and kaggle_env.found(d + '/e*') is None
r = kaggle_env.store(d + '/e1', run=pip_ok); assert r['ok'] and r['files'] == 1
assert kaggle_env.found(d + '/e*') == d + '/e1'
json.dump({'python': '2.7'}, open(d + '/e1/ENGINE_OK', 'w')); assert kaggle_env.found(d + '/e*') is None   # 版が違えば使わない
kaggle_env.store(d + '/e1', run=pip_ok)
calls.clear(); r = kaggle_env.install(d + '/env', d + '/e*', run=pip_ok)
assert r['how'] == 'stored' and '--no-index' in calls[1] and len(calls) == 2
def first_fails(cmd, **kw):
    calls.append(cmd); return R(1 if '--no-index' in cmd else 0)
calls.clear(); r = kaggle_env.install(d + '/env', d + '/e*', run=first_fails)
assert r['ok'] and r['how'] == 'online' and len(calls) == 3                       # しまった物で失敗 → 通信で入れ直す
assert kaggle_env.install(d + '/env', d + '/none*', run=lambda c, **k: R(1))['ok'] is False

def cell(name): return ''.join(json.load(open(TOP + '/notebooks/%s.ipynb' % name, encoding='utf-8'))['cells'][0]['source'])
def run(src, g=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try: exec(compile(src, 'cell', 'exec'), dict(g or {}))
        except SystemExit: pass
    return buf.getvalue()
os.environ.update(MAGI_LOCAL=TOP, MAGI_OUT=d + '/out/engine')
assert 'しまいました' in run(cell('bigtr_kaggle_engine'), {'MAGI_RUN': pip_ok})
assert 'しまえませんでした' in run(cell('bigtr_kaggle_engine'), {'MAGI_RUN': lambda c, **k: R(1)}) and not os.path.exists(d + '/out/engine')

# まとめ訳のノートブック: 偽の vLLM を持つ Python で kaggle_batch.py を実際に走らせる
fake = d + '/fake'; os.makedirs(fake)
open(fake + '/vllm.py', 'w').write('''
import types
class LLM:
    def __init__(self, **kw): pass
    def get_tokenizer(self):
        return types.SimpleNamespace(apply_chat_template=lambda m, **k: m[0]["content"])
    def generate(self, ps, sp, use_tqdm=False):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="OK")]) for p in ps]
SamplingParams = lambda **kw: kw
''')
py = d + '/py.sh'; open(py, 'w').write('#!/bin/sh\nPYTHONPATH=%s exec %s "$@"\n' % (fake, sys.executable)); os.chmod(py, 0o755)
inp = d + '/input'; m = inp + '/a/models/qwen32'; os.makedirs(m); open(m + '/config.json', 'w').write('{}'); open(m + '/STORED_OK', 'w').write('x')
os.makedirs(d + '/work'); os.environ.update(MAGI_IN=inp, MAGI_OUT=d + '/work', MAGI_VRAM_GB='28')
b = cell('bigtr_kaggle_batch')
os.environ.pop('MAGI_PY', None)
assert '何もしていません' in run(b)                                              # MODEL も用件も無い
o = run(b.replace('MODEL = ""', 'MODEL = "qwen32"', 1))
assert 'GPU がありません' in o or 'エンジン' in o
os.environ['MAGI_PY'] = py
o = run(b.replace('MODEL = ""', 'MODEL = "qwen32"', 1))
assert '訳せた文: 6 / こわれた行: 0 / 残り: 0' in o and o.count('試しの訳') == 6, o
os.makedirs(inp + '/r'); rows = [{'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': 'qwen32'}, 'by': 'user'}}] + \
    [{'path': '/translate', 'body': {'id': 'x%d' % i, 'src': 'ja', 'tgt': 'vi', 'text': 'ひみつ%d' % i}} for i in range(20)]
open(inp + '/r/requests.jsonl', 'w', encoding='utf-8').write('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows))
o = run(b)
assert '訳せた文: 20' in o and '試しの訳' not in o and 'ひみつ' not in o, o          # 本物の用件のときは文を画面に出さない
print('kaggle_env: 14 件 OK')
