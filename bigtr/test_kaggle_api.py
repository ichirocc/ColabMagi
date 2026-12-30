"""Kaggle の API を呼ぶ手本（kaggle_api.py）の机上検証。手元に偽の Kaggle を立てて、置く → 状態 → 一覧 → 受け取りを通す。python3 bigtr/test_kaggle_api.py"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_api, kaggle_job

S = {'seq': [], 'auth': [], 'pushed': [], 'signed_auth': []}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def out(self, code, obj=None, raw=None, loc=None):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        if loc: self.send_header('Location', loc)
        self.send_header('Content-Type', 'application/json' if raw is None else 'application/octet-stream')
        self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def status(self):
        s = S['seq'].pop(0) if len(S['seq']) > 1 else S['seq'][0]
        return {'status': s, 'failureMessage': 'こわれました' if s == 'ERROR' else ''}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        S['auth'].append(self.headers.get('Authorization'))
        assert self.headers.get('Content-Type') == 'application/json'
        m = self.path.rsplit('/', 1)[1]
        if m in ('SaveKernel', 'push'):
            if not body.get('slug'): return self.out(400, {'code': 400, 'message': 'slug がありません'})
            S['pushed'].append(body); return self.out(200, {'ref': '/u/s', 'url': 'x', 'versionNumber': len(S['pushed']), 'error': ''})
        if m == 'GetKernelSessionStatus':
            if body != {'userName': 'someone', 'kernelSlug': 'magi-bigtr-batch'}: return self.out(404, {'code': 404, 'message': 'no such kernel'})
            return self.out(200, self.status())
        if m == 'ListKernelSessionOutput':
            return self.out(200, {'files': [{'url': BASE + '/signed/replies.jsonl?sig=1', 'fileName': 'replies.jsonl'},
                                            {'url': BASE + '/signed/times.json?sig=1', 'fileName': 'times.json'}], 'log': '[]'})
        self.out(404, {'code': 404, 'message': 'no'})

    def do_GET(self):
        if self.path.startswith('/signed/'):
            S['signed_auth'].append(self.headers.get('Authorization'))
            if self.headers.get('Authorization'): return self.out(400, raw=b'two auths')
            return self.out(200, raw='{"id":"s0","text":"試し（ja→ne）: あ"}\n'.encode() if 'replies' in self.path else b'{"load_s": 1}')
        S['auth'].append(self.headers.get('Authorization'))
        if self.path.startswith('/api/v1/kernels/status?userName=someone&kernelSlug=magi-bigtr-batch'): return self.out(200, self.status())
        if self.path.startswith('/api/v1/kernels/output/download/someone/magi-bigtr-batch/replies.jsonl'):
            return self.out(302, raw=b'', loc='/signed/replies.jsonl?sig=2')
        if self.path.startswith('/api/v1/kernels/output?'):
            return self.out(200, {'files': [{'url': BASE + '/signed/replies.jsonl?sig=1', 'fileName': 'replies.jsonl'}]})
        self.out(404, {'code': 404, 'message': 'no'})


srv = HTTPServer(('127.0.0.1', 0), H); BASE = 'http://127.0.0.1:%d' % srv.server_port
threading.Thread(target=srv.serve_forever, daemon=True).start()
kw = dict(new=BASE + '/v1/kernels.KernelsApiService/', old=BASE + '/api/v1/kernels/')
body = kaggle_job.push_body('someone', kaggle_job.sample_lines(), echo=True)
tick = [0.0]
def now(): tick[0] += 1; return tick[0]
go = lambda api, b=body: kaggle_api.run(api, b, want=('replies.jsonl', 'times.json'), sleep=lambda s: None, now=now)

S['seq'] = ['QUEUED', 'QUEUED', 'RUNNING', 'RUNNING', 'COMPLETE']
r = go(kaggle_api.Api('someone', token='KGAT_x', **kw))
assert r['ok'] and r['stage'] == 'done' and [s for _, s in r['seen']] == ['queued', 'running', 'complete'], r
assert 'running_s' in r and r['done_s'] > r['running_s'] and r['total_s'] >= r['done_s']
assert r['files']['replies.jsonl'].decode().startswith('{"id":"s0"') and r['files']['times.json'] == b'{"load_s": 1}'
assert set(S['auth']) == {'Bearer KGAT_x'} and set(S['signed_auth']) == {None}            # 署名つきの URL には鍵を送らない
assert S['pushed'][-1]['isPrivate'] is True and S['pushed'][-1]['slug'] == 'someone/magi-bigtr-batch'

S['seq'] = [None] * 12 + ['RUNNING', 'COMPLETE']                                           # GPU が混んで長く待つ: 状態の項目が無い答えが 12 回続いても、あきらめずに待つ
r = go(kaggle_api.Api('someone', token='KGAT_x', **kw))
assert r['ok'] and [s for _, s in r['seen']] == ['queued', 'running', 'complete'], r
S['seq'] = [None]; a = kaggle_api.Api('someone', token='KGAT_x', **kw); q = a.queued_shape('magi-bigtr-batch')   # 順番待ちの答えを、2 つの呼び方で見比べる（呼び方は元に戻る）
assert a.form == 'new' and q == {f: {'http': 200, 'keys': ['failureMessage', 'status'], 'status': None} for f in ('new', 'old')}, q
S['seq'] = [None] * 4 + ['RUNNING', 'COMPLETE']; n = []
r = kaggle_api.run(a, body, sleep=lambda s: None, now=now, peek=lambda slug: n.append(slug) or 'shape')
assert r['ok'] and r['queued_shape'] == 'shape' and n == ['magi-bigtr-batch'], r                    # 見比べるのは 1 度だけ
S['auth'].clear(); S['seq'] = ['complete']                                                # 古い形の鍵（Basic）、小文字の状態
r = go(kaggle_api.Api('someone', key='k1', **kw)); assert r['ok'], r
assert set(S['auth']) == {'Basic c29tZW9uZTprMQ=='}

S['seq'] = ['running', 'ERROR']; r = go(kaggle_api.Api('someone', token='t', **kw))
assert not r['ok'] and r['stage'] == 'wait' and r['why'] == 'こわれました', r
r = go(kaggle_api.Api('someone', token='t', **kw), dict(body, slug='someone/nai'))       # 状態が続けて読めないときは、あきらめて返す（待ち続けない）
assert not r['ok'] and r['stage'] == 'wait' and r['why'] == 'status' and len(r['seen']) == 1, r
r2 = kaggle_api.Api('someone', token='t', **kw).push({'text': 'x'}); assert r2['error'] == 'slug がありません' and r2['_http'] == 400

S['seq'] = ['running', 'complete']; old = kaggle_api.Api('someone', token='t', form='old', **kw)   # 以前の形も同じ流れで通る
r = go(old); assert r['ok'] and r['files']['replies.jsonl'], r
code, data = old.fetch_old('magi-bigtr-batch', 'replies.jsonl'); assert code == 200 and data.startswith(b'{"id"') and S['signed_auth'][-1] is None

dead = kaggle_api.Api('someone', token='t', new='http://127.0.0.1:9/', old='http://127.0.0.1:9/')   # つながらない: 例外にせず、置く段の失敗として返す
r = go(dead); assert not r['ok'] and r['stage'] == 'push' and r['push']['error'], r
srv.shutdown()
print('kaggle_api: 18 件 OK')
