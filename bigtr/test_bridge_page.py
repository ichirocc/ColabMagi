"""ノートブックのページの橋（notebooks/bigtr.ipynb の <script>）を、本物のブラウザーで動かす机上検証。
python3 bigtr/test_bridge_page.py（Chromium と node の playwright が要る。無ければ「飛ばした」と言って 0 で終わる）

Colab の代わり: ページの google.colab.kernel.invokeFunction を、この機械の小さなサーバーへの呼び出しに差し替える。
サーバーは Colab のカーネルと同じく、呼び出しを 1 つずつ順に進める（前の呼び出しが返るまで、次は待つ）。
中では本物の仲立ち（middle.py）と、字数に比例して時間がかかる偽の訳す係が動く。文は作り物だけ。
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import middle  # noqa: E402

MODELS = [{'id': 'm1', 'size_gb': 1, 'caps': ['history']}]


class Slow:
    """1 字 20 ms かかる偽の係。重ねて頼める（overlap）。同時に動いた数と、受け取った添え物を控える。"""
    overlap = True

    def __init__(self):
        self.now, self.most, self.calls, self.extras = 0, 0, [], {}

    def download(self, m, progress):
        pass

    def load(self, m, progress):
        self.model = m

    def unload(self):
        pass

    def translate_batch(self, items):
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            for s, t, x, e in items:
                self.calls.append(x)
                self.extras[x] = e
                time.sleep(0.02 * len(x))
            return ['[%s>%s]%s' % (s, t, x) for s, t, x, e in items]
        finally:
            self.now -= 1


class World:
    def __init__(self):
        self.kernel = threading.Lock()          # Colab のカーネル: 呼び出しは 1 つずつ
        self.dead = False
        self.n = {}                             # 道ごとの呼び出しの数
        self.boots = 0
        self.fresh()

    def fresh(self):
        self.boots += 1
        self.engine = Slow()
        self.mid = middle.Middle(MODELS, self.engine, boot='b%d' % self.boots, own=[('ja', 'ne', 'a')], vram_gb=24)

    def invoke(self, packet):
        with self.kernel:
            p = json.loads(packet)
            key = p['path'] + (':' + str((p.get('body') or {}).get('cmd')) if p['path'] == '/cmd' else '')
            self.n[key] = self.n.get(key, 0) + 1
            return self.mid.handle(p['path'], p.get('body') or {}, p.get('client', 'a'))

    def ctl(self, q):
        if q.get('dead') is not None:
            self.dead = bool(q['dead'])
        if q.get('fresh'):
            self.mid.close()
            self.fresh()
        hub = self.mid.hub
        return {'most': self.engine.most, 'calls': list(self.engine.calls), 'n': dict(self.n), 'phase': hub.phase, 'boot': hub.boot,
                'held': sum(len(s.undelivered) for s in hub.sess.values()), 'done': sum(len(s.done) for s in hub.sess.values()),
                'inflight': len(hub.inflight), 'window': hub.window,
                'extras': {k: v for k, v in self.engine.extras.items()}}


def page(overlap=True, wait_ms=None):
    nb = json.load(open(os.path.join(os.path.dirname(HERE), 'notebooks', 'bigtr.ipynb'), encoding='utf-8'))
    src = ''.join(nb['cells'][0]['source'])
    html = src[src.index('display(HTML("""') + len('display(HTML("""'):src.index('""".replace("__OVERLAP__"')]
    assert 'setTimeout' not in html and 'setInterval' not in html      # タイマーに頼らない（裏の画面ではタイマーが遅くなる）
    stub = '''<!doctype html><meta charset="utf-8"><script>
window.google = {colab: {kernel: {invokeFunction: async function (name, args, kwargs) {
  if (name !== "magi") throw new Error("no such function");
  const r = await fetch("/invoke", {method: "POST", body: args[0]});
  if (!r.ok) throw new Error("kernel " + r.status);
  return {data: {"application/json": await r.json()}};
}}}};
</script>'''
    if wait_ms:                                                        # 試験用: 訳を待つ上限（本物は 60 秒）を短くした画面
        assert html.count('WAIT_MS = 60000') == 1
        html = html.replace('WAIT_MS = 60000', 'WAIT_MS = %d' % wait_ms)
    return stub + html.replace('__OVERLAP__', 'true' if overlap else 'false')


def serve(world):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, kind='application/json'):
            data = body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith('/page'):
                return self._send(200, page('plain' not in self.path, 700 if 'short' in self.path else None), 'text/html')
            self._send(404, '{}')

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get('Content-Length') or 0)).decode('utf-8')
            if self.path == '/invoke':
                if world.dead:
                    return self._send(500, '{}')
                return self._send(200, json.dumps(world.invoke(body), ensure_ascii=False))
            if self.path == '/ctl':
                return self._send(200, json.dumps(world.ctl(json.loads(body or '{}')), ensure_ascii=False))
            self._send(404, '{}')

    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    node = shutil.which('node')
    if not node or subprocess.run([node, '-e', 'require("playwright")'], capture_output=True).returncode:
        print('bridge page: 飛ばした（node の playwright が無い）')
        return 0
    world = World()
    srv = serve(world)
    try:
        r = subprocess.run([node, os.path.join(HERE, 'test_bridge_page.js'), 'http://127.0.0.1:%d' % srv.server_address[1]], timeout=300)
        return r.returncode
    finally:
        srv.shutdown()


if __name__ == '__main__':
    sys.exit(main())
