"""エンジンをしまう段・つなぐ段・まとめ訳のノートブックの机上検証（偽の pip、偽の vLLM、本物の tar）。本物の Kaggle では動かしていない。python3 bigtr/test_kaggle_env.py"""
import io, json, os, sys, tempfile, types, contextlib, shutil
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import kaggle_env
d = tempfile.mkdtemp(); calls = []
def R(rc=0): return types.SimpleNamespace(returncode=rc, stdout='', stderr='x')
def fill(site):
    for name, body in [('vllm/__init__.py', 'v'), ('torch/__init__.py', 't'), ('torch/lib/big.so', 'b' * 50000), ('-odd name/ファイル.py', 'x'),
                       ('nvidia/cublas/lib/a.so', 'c' * 30000), ('zz/__pycache__/m.cpython-313.pyc', 'p')]:
        os.makedirs(os.path.dirname(site + '/' + name), exist_ok=True); open(site + '/' + name, 'w').write(body)
    os.symlink('big.so', site + '/torch/lib/link.so'); os.symlink('torch', site + '/torchlink')
def pip_ok(cmd, **kw):
    calls.append(cmd)
    if 'venv' in cmd: os.makedirs(cmd[-1] + '/bin', exist_ok=True)
    if 'install' in cmd:
        fill(os.path.dirname(os.path.dirname(cmd[cmd.index('--python') + 1])) + '/lib/python' + kaggle_env.PYV + '/site-packages')
    return R()
B = d + '/build'
assert kaggle_env.store(d + '/e0', run=lambda c, **k: R(1), build=B)['why'] == 'venv' and kaggle_env.found(d + '/e*') is None
def no_vllm(cmd, **kw):
    if 'venv' in cmd: os.makedirs(cmd[-1] + '/bin', exist_ok=True)
    return R()
assert kaggle_env.store(d + '/e0', run=no_vllm, build=B)['why'] == 'no_vllm' and kaggle_env.found(d + '/e*') is None
r = kaggle_env.store(d + '/e1', run=pip_ok, build=B, shards=3); assert r['ok'] and r['files'] == 8 and r['shards'] >= 2, r
assert sorted(os.listdir(d + '/e1'))[0] == 'ENGINE_OK' and not os.path.exists(B)                 # 置き場には tar と印だけ。作業場は消す
assert kaggle_env.found(d + '/e*') == d + '/e1'
ok = json.load(open(d + '/e1/ENGINE_OK')); json.dump(dict(ok, python='2.7'), open(d + '/e1/ENGINE_OK', 'w'))
assert kaggle_env.found(d + '/e*') is None                                                       # 版が違えば使わない
json.dump(ok, open(d + '/e1/ENGINE_OK', 'w'))
os.makedirs(d + '/deep/x/y'); shutil.copytree(d + '/e1', d + '/deep/x/y/engine')
assert kaggle_env.found(d + '/deep/*/engine') == d + '/deep/x/y/engine'                           # つなぐ場所が 1 段深くても見つかる
calls.clear(); r = kaggle_env.install(d + '/env', d + '/e*', run=pip_ok)
site = d + '/env/lib/python' + kaggle_env.PYV + '/site-packages'
assert r['ok'] and r['how'] == 'stored' and len(calls) == 1, (r, calls)                          # pip は呼ばない（展開だけ）
assert open(site + '/torch/lib/big.so').read() == 'b' * 50000 and open(site + '/-odd name/ファイル.py').read() == 'x'
assert os.readlink(site + '/torch/lib/link.so') == 'big.so' and os.path.islink(site + '/torchlink') and os.path.exists(site + '/zz/__pycache__/m.cpython-313.pyc')
open(d + '/e1/engine0.tar', 'wb').write(b'broken')                                              # こわれた tar → 通信で入れ直す
calls.clear(); r = kaggle_env.install(d + '/env', d + '/e*', run=pip_ok)
assert r['ok'] and r['how'] == 'online' and any('install' in c for c in calls), r
assert kaggle_env.install(d + '/env', d + '/none*', run=lambda c, **k: R(1))['ok'] is False
if shutil.which('zstd'):
    z = kaggle_env.pack(site, d + '/z', shards=2, zst=True); u = kaggle_env.unpack(d + '/z', d + '/zsite')
    assert z['ok'] and u['ok'] and open(d + '/zsite/torch/lib/big.so').read() == 'b' * 50000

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
print('kaggle_env: 20 件 OK')
