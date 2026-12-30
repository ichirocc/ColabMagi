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
r = kaggle_env.store(d + '/e1', run=pip_ok, build=B, shards=3, big_min=20000); assert r['ok'] and r['files'] == 8 and r['shards'] >= 2, r
assert sorted(os.listdir(d + '/e1'))[0] == 'ENGINE_OK' and not os.path.exists(B)                 # 置き場には tar と印だけ。作業場は消す
assert kaggle_env.found(d + '/e*') == d + '/e1'
big = json.load(open(d + '/e1/big.json'))                                                        # 大きな共有ライブラリは tar に入れず、そのままの形で（先に読む順に）
assert [x[0] for x in big] == ['torch/lib/big.so', 'nvidia/cublas/lib/a.so'] and r['libs'] == 2 and json.load(open(d + '/e1/ENGINE_OK'))['libs'] == 2, big
assert sorted(os.listdir(d + '/e1/big')) == ['0000-big.so', '0001-a.so'] and open(d + '/e1/big/0000-big.so').read() == 'b' * 50000
assert not [n for n in os.listdir(d + '/e1') if n.startswith('list')]
ok = json.load(open(d + '/e1/ENGINE_OK')); json.dump(dict(ok, python='2.7'), open(d + '/e1/ENGINE_OK', 'w'))
assert kaggle_env.found(d + '/e*') is None                                                       # 版が違えば使わない
json.dump(ok, open(d + '/e1/ENGINE_OK', 'w'))
os.makedirs(d + '/deep/x/y'); shutil.copytree(d + '/e1', d + '/deep/x/y/engine')
assert kaggle_env.found(d + '/deep/*/engine') == d + '/deep/x/y/engine'                           # つなぐ場所が 1 段深くても見つかる
calls.clear(); r = kaggle_env.install(d + '/env', d + '/e*', run=pip_ok, big='link')                                       # リンクの形（書かない。決まりではない）
site = d + '/env/lib/python' + kaggle_env.PYV + '/site-packages'
assert r['ok'] and r['how'] == 'stored' and len(calls) == 1, (r, calls)                          # pip は呼ばない（展開だけ）
assert open(site + '/torch/lib/big.so').read() == 'b' * 50000 and open(site + '/-odd name/ファイル.py').read() == 'x'
assert os.readlink(site + '/torch/lib/link.so') == 'big.so' and os.path.islink(site + '/torchlink') and os.path.exists(site + '/zz/__pycache__/m.cpython-313.pyc')
assert os.readlink(site + '/torch/lib/big.so') == d + '/e1/big/0000-big.so' and os.readlink(site + '/nvidia/cublas/lib/a.so') == d + '/e1/big/0001-a.so'   # 実物は保管場所のまま（書かない）
assert r['big_how'] == 'link' and r['libs'] == 2 and r['warm']['full'] and r['warm']['files'] == 2, r                      # 中身は先に読んである
assert open(site + '/nvidia/cublas/lib/a.so').read() == 'c' * 30000 and open(site + '/torchlink/lib/link.so').read() == 'b' * 50000
r2 = kaggle_env.install(d + '/env2', d + '/e*', run=pip_ok)                                                              # 決まりの形: 細かく切って並べて置き場へ写す
site2 = d + '/env2/lib/python' + kaggle_env.PYV + '/site-packages'
assert r2['ok'] and r2['big_how'] == 'copy' and not os.path.islink(site2 + '/torch/lib/big.so') and open(site2 + '/torch/lib/big.so').read() == 'b' * 50000, r2
assert r2['copied'] == [2, 0.0] and r2['lazy'] == 0 and r2['warm'] is None and open(site2 + '/nvidia/cublas/lib/a.so').read() == 'c' * 30000, r2
n, bad = kaggle_env.copy_big(d + '/e1', d + '/site6', kaggle_env.big_rows(d + '/e1'), threads=3, chunk=7001)                 # 切れ目をまたいでも中身は同じ
assert (n, bad) == (80000, False) and open(d + '/site6/torch/lib/big.so').read() == 'b' * 50000 and open(d + '/site6/nvidia/cublas/lib/a.so').read() == 'c' * 30000
assert kaggle_env.copy_big(d + '/e1', d + '/site7', [['x/none.so', '9999-none.so', 10]])[1] is True                          # 実物が無ければ失敗と分かる
r3 = kaggle_env.install(d + '/env3', d + '/e*', run=pip_ok, big='link', warm_threads=0)                                 # 先に読まない指定
assert r3['ok'] and r3['warm'] is None and os.path.islink(d + '/env3/lib/python' + kaggle_env.PYV + '/site-packages/torch/lib/big.so'), r3
r4 = kaggle_env.install(d + '/env4', d + '/e*', run=pip_ok, lazy='cublas')                                               # 立ち上げで使わない物は写さず、リンクだけ張る
site4 = d + '/env4/lib/python' + kaggle_env.PYV + '/site-packages'
assert r4['ok'] and r4['copied'] == [1, 0.0] and r4['lazy'] == 1 and not os.path.islink(site4 + '/torch/lib/big.so') and os.readlink(site4 + '/nvidia/cublas/lib/a.so') == d + '/e1/big/0001-a.so', r4
keep = os.environ.get('MAGI_BIG'); os.environ['MAGI_BIG'] = 'link'                                                       # 環境の指定でも切り替えられる
assert kaggle_env.install(d + '/env5', d + '/e*', run=pip_ok)['big_how'] == 'link'
os.environ.pop('MAGI_BIG') if keep is None else os.environ.__setitem__('MAGI_BIG', keep)
old = kaggle_env.pack(site2, d + '/old', shards=3, big_min=None)                                                         # 全部を tar に入れた古い保管（今 Kaggle にある形）も、そのまま使える
u = kaggle_env.unpack(d + '/old', d + '/site4')
assert old['ok'] and old['libs'] == 0 and not os.path.exists(d + '/old/big.json') and u['ok'] and u['how'] == 'tar' and u['warm'] is None, (old, u)
assert open(d + '/site4/torch/lib/big.so').read() == 'b' * 50000 and not os.path.islink(d + '/site4/torch/lib/big.so')
os.rename(d + '/e1/big/0001-a.so', d + '/e1/big/x'); open(d + '/e1/big/0001-a.so', 'w').write('short')                    # 大きさが合わない実物 → 使わない
assert kaggle_env.unpack(d + '/e1', d + '/site5')['ok'] is False
os.remove(d + '/e1/big/0001-a.so'); os.rename(d + '/e1/big/x', d + '/e1/big/0001-a.so')
assert kaggle_env.unpack(d + '/e1', d + '/site5')['ok'] is True
assert kaggle_env.is_lib('a/libx.so.13') and kaggle_env.is_lib('x.cpython-313-x86_64-linux-gnu.so') and not kaggle_env.is_lib('a/x.sox') and not kaggle_env.is_lib('ptxas')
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
# エンジンの置き場: 出力の置き場に空きがあればその下（終わったら消す約束の隠しフォルダ）、無ければ /tmp の側
pe = tempfile.mkdtemp()
assert kaggle_env.pick_env(pe, pe + '/t', need_gb=0.001) == (pe + '/.magi_env', True)
assert kaggle_env.pick_env(pe, pe + '/t', need_gb=1e9) == (pe + '/t/magi_env', False)                 # 空きが足りない
assert kaggle_env.pick_env(pe + '/nai', pe + '/t', need_gb=0.001) == (pe + '/t/magi_env', False)      # 置き場が無い
print('kaggle_env: 40 件 OK')
