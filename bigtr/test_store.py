"""しまう段（notebooks/bigtr_kaggle_store.ipynb）と、しまった物を使う側（engine_vllm.stored）の机上検証。python3 bigtr/test_store.py"""
import io, json, os, sys, tempfile, contextlib
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import engine_vllm
import re
cell = ''.join(json.load(open(TOP + '/notebooks/bigtr_kaggle_store.ipynb', encoding='utf-8'))['cells'][0]['source'])
cell = re.sub(r'^MODEL = "[^"]*"', 'MODEL = ""', cell, count=1, flags=re.M)   # 試験では空から始める
out = tempfile.mkdtemp(); os.environ.update(MAGI_LOCAL=TOP, MAGI_OUT=out + '/models')
calls = []
def fake(repo, d):
    calls.append(repo); os.makedirs(d, exist_ok=True); open(d + '/config.json', 'w').write('{}')
def run(model):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(cell.replace('MODEL = ""', 'MODEL = %r' % model, 1), 'cell', 'exec'), {'MAGI_FETCH': fake})
    return buf.getvalue()
assert '何も落としていません' in run('') and not calls            # 既定のモデルは無い
assert '一覧にありません' in run('nai') and not calls
pat = out + '/models/{id}'
assert engine_vllm.stored('plamo31', pat) is None
assert 'しまいました' in run('plamo31') and len(calls) == 1
d = engine_vllm.stored('plamo31', pat); assert d and d.endswith('/plamo31')
os.remove(d + '/STORED_OK'); assert engine_vllm.stored('plamo31', pat) is None   # 途中で切れた置き場は使わない
open(d + '/STORED_OK', 'w').write('x')
e = engine_vllm.VllmEngine({'plamo31': {'repo': 'r', 'size_gb': 1}}, work=out)
os.environ['MAGI_STORE'] = pat; e._fetch = lambda *a: (_ for _ in ()).throw(AssertionError('落としてはいけない'))
e.download('plamo31', lambda *a: None); assert e.path['plamo31'] == d
n = [0]
def flaky(repo, d):
    n[0] += 1
    if n[0] < 3: raise OSError('切れた')
    fake(repo, d)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(cell.replace('MODEL = ""', 'MODEL = "tg12"', 1), 'cell', 'exec'), {'MAGI_FETCH': flaky})
assert buf.getvalue().count('失敗しました') == 2 and 'しまいました' in buf.getvalue()      # 2 回切れても 3 回目でしまう
def full(repo, d): raise OSError(28, 'No space left on device')
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(cell.replace('MODEL = ""', 'MODEL = "tg27"', 1), 'cell', 'exec'), {'MAGI_FETCH': full})
assert 'しまえませんでした' in buf.getvalue() and engine_vllm.stored('tg27', pat) is None   # 置き場がいっぱい: 印を付けない
e.gpus = 2; seen = []
import subprocess
real = subprocess.Popen; subprocess.Popen = lambda cmd, **k: seen.append(cmd)
try: e._spawn('plamo31', d)
finally: subprocess.Popen = real
assert seen[0][seen[0].index('--tensor-parallel-size') + 1] == '2'                          # 2 枚にまたがる
assert 'free_gb' in e.diag()
print('store: 10 件 OK')
