"""Kaggle 用のノートブック（notebooks/bigtr_kaggle.ipynb）のセルを、偽の画面の部品と偽の係で動かす机上検証。python3 bigtr/test_notebook_kaggle.py
確かめるのは Python の側（画面の部品の道、直接の道の受け側）。ページの中の JavaScript と本物の Kaggle は試していない。"""
import asyncio, json, os, sys, time, types, tempfile
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cell = ''.join(json.load(open(TOP + '/notebooks/bigtr_kaggle.ipynb', encoding='utf-8'))['cells'][0]['source'])


class Box:
    def __init__(self): self._v = ''; self._f = []
    def add_class(self, c): self.c = c
    def observe(self, f, names=None): self._f.append(f)
    @property
    def value(self): return self._v
    @value.setter
    def value(self, v):
        self._v = v
        for f in self._f: f({'new': v})


sys.modules['ipywidgets'] = types.SimpleNamespace(Textarea=Box)
shown = []
disp = types.ModuleType('IPython.display'); disp.HTML = lambda s: s; disp.display = lambda *a: shown.extend(a)
sys.modules['IPython'] = types.ModuleType('IPython'); sys.modules['IPython.display'] = disp


class Fake:
    unloaded = False
    def download(self, m, progress): time.sleep(0.2)
    def load(self, m, progress): time.sleep(0.1)
    def translate_batch(self, items): return ['[%s>%s]%s' % (s, t, x) for s, t, x, e in items]
    def unload(self): Fake.unloaded = True


async def main():
    os.environ.update(MAGI_LOCAL=TOP, MAGI_WORK=tempfile.mkdtemp(), MAGI_VRAM_GB='24')
    g = {'MAGI_ENGINE': Fake(), '__name__': 'cell'}
    t0 = time.time(); exec(compile(cell, 'cell', 'exec'), g); assert time.time() - t0 < 1.0
    req, res = g['req'], g['res']; n = [0]
    def call(path, body=None):
        n[0] += 1; req.value = json.dumps({'n': n[0], 'path': path, 'body': dict(body or {}, v=1)})
        r = json.loads(res.value); assert r['n'] == n[0], r; return r['res']
    assert call('/health')['phase'] == 'idle'
    req.value = 'こわれた'; assert json.loads(res.value)['res']['error'] == 'internal'
    assert any('magiCallJson' in s for s in shown if isinstance(s, str))
    big = [m['id'] for m in call('/cmd', {'req': 'm', 'cmd': 'models', 'args': {}, 'by': 'app'})['models']]
    mdl = 'plamo31'
    assert call('/cmd', {'req': 'p', 'cmd': 'prepare', 'args': {'model': mdl}, 'by': 'user'})['state'] == 'accepted'
    t0 = time.time()
    while not call('/health')['ready'] and time.time() - t0 < 10: await asyncio.sleep(0.05)
    assert call('/translate', {'id': 't1', 'src': 'ja', 'tgt': 'ne', 'text': 'はい'})['text'] == '[ja>ne]はい'
    # 直接の道: こちらがスマホ役
    from aiortc import RTCPeerConnection, RTCSessionDescription
    pc = RTCPeerConnection(); ch = pc.createDataChannel('magi'); got = asyncio.Queue()
    ch.on('message', lambda m: got.put_nowait(json.loads(m)))
    opened = asyncio.Event(); ch.on('open', lambda: opened.set())
    await pc.setLocalDescription(await pc.createOffer())
    req.value = json.dumps({'n': 99, 'path': '/rtc', 'body': {'sdp': pc.localDescription.sdp}})
    t0 = time.time()
    while json.loads(res.value).get('n') != 99 and time.time() - t0 < 10: await asyncio.sleep(0.05)
    a = json.loads(res.value)['res']; assert 'sdp' in a, a
    await pc.setRemoteDescription(RTCSessionDescription(sdp=a['sdp'], type='answer'))
    await asyncio.wait_for(opened.wait(), 15)
    ch.send(json.dumps({'n': 7, 'path': '/translate', 'body': {'v': 1, 'id': 't2', 'src': 'ja', 'tgt': 'vi', 'text': 'いいえ'}}))
    r = await asyncio.wait_for(got.get(), 10); assert r['n'] == 7 and r['res']['text'] == '[ja>vi]いいえ', r
    assert call('/cmd', {'req': 's', 'cmd': 'stop', 'args': {}, 'by': 'user'})['bye'] is True
    t0 = time.time()
    while not Fake.unloaded and time.time() - t0 < 6: await asyncio.sleep(0.05)
    assert Fake.unloaded
    await pc.close()
    for p in g['RTC']['pcs']: await p.close()
    print('notebook kaggle: OK')

asyncio.run(main())
