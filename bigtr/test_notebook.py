"""本番のノートブック（notebooks/bigtr.ipynb）のセルを、偽の google.colab と偽の係で動かす机上検証。python3 bigtr/test_notebook.py
確かめるのは Python の側だけ（▶ がすぐ返る、受け口、準備から訳まで、止めると Colab を返す）。ページの中の JavaScript と本物の Colab は試していない。"""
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
    def download(self, m, progress): time.sleep(0.3)
    def load(self, m, progress): time.sleep(0.1)
    def translate_batch(self, items): return ['[%s>%s]%s' % (s, t, x) for s, t, x, e in items]
    def unload(self): Fake.unloaded = True


os.environ.update(MAGI_LOCAL=TOP, MAGI_WORK=tempfile.mkdtemp(), MAGI_VRAM_GB='24')
g = {'MAGI_ENGINE': Fake(), '__name__': 'cell'}
t0 = time.time(); exec(compile(cell, 'cell', 'exec'), g); dt = time.time() - t0
assert dt < 1.0, dt                                            # ▶ はすぐ終わる
call = lambda path, body=None, **kw: reg['magi'](json.dumps(dict({'path': path, 'body': dict(body or {}, v=1)}, **kw)))
h = call('/health')
assert h['phase'] == 'idle' and h['ready'] is False and 'plamo31' in [m['id'] for m in call('/cmd', {'req': 'm', 'cmd': 'models', 'args': {}, 'by': 'app'})['models']]
assert 'magiCallJson' in shown[0] and 'id="magi-bridge"' in shown[0]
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
r = call('/cmd', {'req': 's', 'cmd': 'stop', 'args': {}, 'by': 'user'})
assert r['bye'] is True
t0 = time.time()
while not gone and time.time() - t0 < 5: time.sleep(0.05)
assert gone and Fake.unloaded                                   # GPU を降ろして Colab を返した
print('notebook: OK（▶ %.2f 秒）' % dt)
