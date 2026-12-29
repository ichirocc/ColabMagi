"""しまう段（notebooks/bigtr_kaggle_store.ipynb）と、しまった物を使う側（engine_vllm.stored）の机上検証。python3 bigtr/test_store.py"""
import io, json, os, sys, tempfile, contextlib
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import engine_vllm
cell = ''.join(json.load(open(TOP + '/notebooks/bigtr_kaggle_store.ipynb', encoding='utf-8'))['cells'][0]['source'])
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
print('store: 6 件 OK')
