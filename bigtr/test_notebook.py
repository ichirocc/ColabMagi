"""本番のノートブック（notebooks/bigtr.ipynb）のセルを、偽の google.colab と偽の係で動かす机上検証。python3 bigtr/test_notebook.py
確かめるのは Python の側だけ（▶ がすぐ返る、受け口、準備から訳まで、止めると Colab を返す頼みを出して応答を控える）。ページの中の JavaScript と本物の Colab は試していない。"""
import json, os, sys, time, types, tempfile
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cell = ''.join(json.load(open(TOP + '/notebooks/bigtr.ipynb', encoding='utf-8'))['cells'][0]['source'])

reg, shown, gone = {}, [], []
colab = types.ModuleType('google.colab')
colab.output = types.SimpleNamespace(register_callback=lambda n, f: reg.__setitem__(n, f))
colab.runtime = types.SimpleNamespace(unassign=lambda: gone.append(1))
sys.modules['google'] = types.ModuleType('google'); sys.modules['google.colab'] = colab
disp = types.ModuleType('IPython.display')
disp.JSON = lambda d: d; disp.HTML = lambda s: s; disp.display = shown.append
sys.modules['IPython'] = types.ModuleType('IPython'); sys.modules['IPython.display'] = disp


class Fake:
    unloaded = False
    warmed = 0
    def warm(self): Fake.warmed += 1
    def download(self, m, progress): time.sleep(0.3)
    def load(self, m, progress): time.sleep(0.1)
    def translate_batch(self, items): return ['[%s>%s]%s' % (s, t, x) for s, t, x, e in items]
    def unload(self): Fake.unloaded = True


os.environ.update(MAGI_LOCAL=TOP, MAGI_WORK=tempfile.mkdtemp(), MAGI_VRAM_GB='24')
g = {'MAGI_ENGINE': Fake(), '__name__': 'cell', 'MAGI_RELEASE': lambda: gone.append(time.time()) or 200}   # 偽の「返す頼み」（本物は機械の中の管理係へ POST）
t0 = time.time(); exec(compile(cell, 'cell', 'exec'), g); dt = time.time() - t0
assert dt < 1.0, dt                                            # ▶ はすぐ終わる
call = lambda path, body=None, **kw: reg['magi'](json.dumps(dict({'path': path, 'body': dict(body or {}, v=1)}, **kw)))
h = call('/health')
assert h['phase'] == 'idle' and h['ready'] is False and 'plamo31' in [m['id'] for m in call('/cmd', {'req': 'm', 'cmd': 'models', 'args': {}, 'by': 'app'})['models']]
assert 'magiCallJson' in shown[0] and 'id="magi-bridge"' in shown[0]
assert 'const OVERLAP = false,' in shown[0] and '__OVERLAP__' not in shown[0]   # 重ねて訳せない係（まとめ訳の形）では、ページの橋はこれまでどおり返りを待つ
caps = {m['id']: m['caps'] for m in g['mid'].hub.models}
assert caps == {m['id']: list(m.get('caps') or []) for m in json.load(open(os.path.join(TOP, 'bigtr', 'models.json'), encoding='utf-8'))['models']}   # 渡せる添え物は一覧（models.json）から
assert call('/translate', {'id': 't0', 'src': 'ja', 'tgt': 'ne', 'text': 'はい'})['error'] == 'not_ready'
assert reg['magi']('こわれた')['error'] == 'internal'
t0 = time.time(); r = call('/cmd', {'req': 'p', 'cmd': 'prepare', 'args': {'model': 'plamo31'}, 'by': 'user'})
assert r['state'] == 'accepted' and time.time() - t0 < 0.1      # 準備の合図もすぐ返る
assert call('/health')['phase'] in ('download', 'load')         # 落としている間も受け口は答える
while not call('/health')['ready'] and time.time() - t0 < 10: time.sleep(0.05)
r = call('/translate', {'id': 't1', 'src': 'ja', 'tgt': 'ne', 'text': 'はい'})
assert r['text'] == '[ja>ne]はい' and r['model'] == 'plamo31', r
assert call('/translate', {'id': 't2', 'text': 'いいえ'}, client='b')['error'] == 'bad_request'   # 別の端末は言語を引き継がない
boot = call('/health')['boot']; n = len(shown); exec(compile(cell, 'cell', 'exec'), g)      # セルの実行し直し = つなぎ直し
h = call('/health'); assert h['boot'] == boot and h['ready'] and len(shown) == n + 1, h
class SlowDown(Fake):                                           # GPU を降ろすのに時間がかかる係（大きなモデル）
    def unload(self): time.sleep(1.5); Fake.unloaded = True
g['engine'].__class__ = SlowDown
assert 'release' not in call('/health')                         # 止める前の返りには、返す頼みのようすは付かない
r = call('/cmd', {'req': 's', 'cmd': 'stop', 'args': {}, 'by': 'user'})
assert r['bye'] is True
t0 = time.time()
while not gone and time.time() - t0 < 5: time.sleep(0.05)
assert gone and not Fake.unloaded                               # 返す頼みは、GPU を降ろし終えるのを待たずに出る
h = call('/health')                                             # 受け口は固まらずに答え、返す頼みのようすが付く（アプリが記録に残せる）
assert h['phase'] == 'stopped' and h['release']['n'] >= 1 and h['release']['last'] == 200 and h['release']['ok'] >= 1, h
while not Fake.unloaded and time.time() - t0 < 6: time.sleep(0.05)
assert Fake.unloaded                                            # 機械が返らなかったときのために、GPU も降ろしてある
time.sleep(3.2); assert len(gone) >= 2                          # 機械が消えるまで、間をあけて繰り返す（3 秒後に 2 回目）
assert 'runtime.unassign' not in cell                           # 受け口の中から、時間切れの無い公式の関数は呼ばない
old_rel = g['STOPPED']['rel']; exec(compile(cell, 'cell', 'exec'), g)       # 返らないまま ▶ を押し直した: 新しい回が始まり、前の繰り返しはやむ
h = call('/health'); assert old_rel.off and h['phase'] == 'idle' and h['boot'] != boot and 'release' not in h, h
n_gone = len(gone); time.sleep(5.5); assert len(gone) <= n_gone + 1, (n_gone, len(gone))   # やんだあとは、もう送らない
g['mid'].close(); os.environ['MAGI_KEEP'] = '1'; g['mid'].hub._stop(); time.sleep(1.3); del os.environ['MAGI_KEEP']

# ▶ の直後に、係の warm()（訳す道具を先に入れ始める）を 1 回だけ呼ぶ。つなぎ直しの実行し直しでは呼ばない。GPU が無ければ呼ばない。
# 道具の入れ方そのもの（速い道、入らなかったときの戻り道）は bigtr/test_engine.py の 8〜12
assert Fake.warmed == 2, Fake.warmed                            # 最初の ▶ と、止めたあとの押し直し（新しい回）の 2 回
os.environ['MAGI_VRAM_GB'] = '0'
g0 = {'MAGI_ENGINE': Fake(), '__name__': 'cell'}; exec(compile(cell, 'cell', 'exec'), g0)
assert Fake.warmed == 2 and g0['mid'].handle('/health', {'v': 1})['gpu_gb'] == 0
g0['mid'].close(); os.environ['MAGI_KEEP'] = '1'; g0['mid'].hub._stop(); time.sleep(1.3)
class Over(Fake):
    overlap = True                                             # 重ねて頼める係（本物の vLLM の係と同じ知らせ）
for env, want in ((None, 'true'), ('0', 'false')):             # ページの橋は、重ねて頼める係のときだけ「預ける → 取りに行く」に包む。MAGI_OVERLAP=0 で切れる
    os.environ.pop('MAGI_OVERLAP', None)
    if env is not None:
        os.environ['MAGI_OVERLAP'] = env
    g1 = {'MAGI_ENGINE': Over(), '__name__': 'cell'}; exec(compile(cell, 'cell', 'exec'), g1)
    assert 'const OVERLAP = %s,' % want in shown[-1] and g1['mid'].overlap and g1['mid'].hub.window == 8, shown[-1][:300]
    g1['mid'].close(); g1['mid'].hub._stop(); time.sleep(1.3)
os.environ.pop('MAGI_OVERLAP', None); del os.environ['MAGI_KEEP']
assert 'class Engine' not in cell and 'engine_llama.Router(SPECS, work=WORK)' in cell   # 道具の入れ方は係が持つ（モデルごとに vLLM / llama.cpp を選ぶ engine_llama.Router）

# 機械の種類ごとのノートブック（bigtr.ipynb = T4、bigtr_l4.ipynb = L4）は、頼む機械のほかは同じ中身
sys.path.insert(0, TOP + '/bigtr')
import sync_notebooks
assert sync_notebooks.main(check=True) == 0, 'python3 bigtr/sync_notebooks.py で写し直す'
kinds = {f: json.load(open(TOP + '/notebooks/' + f, encoding='utf-8'))['metadata']['colab']['gpuType'] for f in ('bigtr.ipynb', 'bigtr_l4.ipynb')}
assert kinds == {'bigtr.ipynb': 'T4', 'bigtr_l4.ipynb': 'L4'}, kinds
print('notebook: OK（▶ %.2f 秒）' % dt)
