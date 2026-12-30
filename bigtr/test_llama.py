"""llama.cpp の係の机上検証。本物の llama-server も GPU も使っていない（llama-server の役は、同じ受け口を持つ偽のプログラム）。
python3 bigtr/test_llama.py
見る物: 道具の入手（決めた中身と違う物は使わない）、起動の言葉、しまったモデルの写し、起動のやり直し（知らない言葉、記憶不足）、
指示文と残りの長さ、係の選び分け（Router）、Kaggle のまとめ訳と「つなぐ段」「しまう段」が llama.cpp の道へ分かれること。"""
import hashlib, http.server, io, json, os, sys, tarfile, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp()
os.environ['MAGI_TMP'] = TMP                      # 印のファイルと用件の置き場を、この試験の中だけにする
os.environ['MAGI_LLAMA_PORT'] = '8773'            # 受け口の番号も、この試験だけのものにする（同じ機械で動いている本物のサーバーに触らない）
import engine_llama, engine_vllm

n = 0


def ok(cond, what=''):
    global n
    assert cond, what
    n += 1


# ---- 偽の llama-server（受け口の形だけ同じ。訳は「[訳先の言語] 元の文」を返す） ----
FAKE = r'''#!/usr/bin/env python3
import http.server, json, os, sys, time
a = sys.argv[1:]
val = lambda k, d=None: a[a.index(k) + 1] if k in a else d
if os.environ.get('FAKE_BAD_ARG') and '--no-webui' in a:
    print('error: invalid argument: --no-webui'); sys.exit(1)
if os.environ.get('FAKE_OOM'):
    print('ggml_backend_cuda_buffer_type_alloc_buffer: allocating 18000.00 MiB on device 0: cudaMalloc failed: out of memory'); sys.exit(1)
if not os.path.exists(val('-m', '')):
    print('error: failed to load model'); sys.exit(1)
if os.environ.get('FAKE_OFFLOAD'):
    print('load_tensors: offloaded %s layers to GPU' % os.environ['FAKE_OFFLOAD'], flush=True)
open(os.environ['FAKE_SEEN'], 'w').write(json.dumps({'argv': a, 'ld': os.environ.get('LD_LIBRARY_PATH', '')}))
CTX, T0 = int(val('-c')) // int(val('-np')), time.time() + float(os.environ.get('FAKE_SLOW') or 0)
count = lambda s: len(s) // 2
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def send(self, code, o):
        b = json.dumps(o).encode(); self.send_response(code); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.send(200, {'status': 'ok'}) if time.time() - T0 > 0.3 else self.send(503, {'error': {'message': 'Loading model'}})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/apply-template':
            return self.send(200, {'prompt': '<U>' + b['messages'][0]['content'] + '<A>'})
        if self.path == '/tokenize':
            return self.send(200, {'tokens': list(range(count(b['content'])))})
        text = b['messages'][0]['content']
        if count(text) + 8 > CTX:
            return self.send(400, {'error': {'code': 400, 'type': 'exceed_context_size_error'}})
        lang = 'Nepali' if 'into Nepali' in text else 'Vietnamese' if 'into Vietnamese' in text else 'Japanese'
        cut = int(b.get('max_tokens', 400)) < 5
        self.send(200, {'choices': [{'message': {'content': '<think></think>[%s] %s' % (lang, text.strip().split('\n')[-1])},
                                     'finish_reason': 'length' if cut else 'stop'}], 'seen': sorted(b)})
http.server.ThreadingHTTPServer(('127.0.0.1', int(val('--port'))), H).serve_forever()
'''
SEEN = TMP + '/seen.json'
os.environ['FAKE_SEEN'] = SEEN


def make_tar(path, extra=None):
    with tarfile.open(path, 'w:gz') as t:
        for name, data, mode in [('llama-b1/llama-server', FAKE.encode(), 0o644), ('llama-b1/libllama.so', b'x', 0o644)] + (extra or []):
            info = tarfile.TarInfo(name); info.size, info.mode = len(data), mode
            t.addfile(info, io.BytesIO(data))
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


# ---- 1. 道具の入手 ----
src_tar, lib_tar = TMP + '/a.tar.gz', TMP + '/b.tar.gz'
sha_a = make_tar(src_tar)
with tarfile.open(lib_tar, 'w:gz') as t:
    info = tarfile.TarInfo('cuda/libcublas.so.12'); info.size = 1; t.addfile(info, io.BytesIO(b'y'))
sha_b = hashlib.sha256(open(lib_tar, 'rb').read()).hexdigest()
PINNED = {'tag': 'b1', 'base': 'http://x', 'sets': {'cuda': [{'file': 'a.tar.gz', 'sha256': sha_a, 'bytes': 10}, {'file': 'b.tar.gz', 'sha256': sha_b, 'bytes': 5}],
                                                     'cpu': [{'file': 'a.tar.gz', 'sha256': sha_a}], 'loose': [{'file': 'a.tar.gz'}]}}
calls, steps = [], []


def fake_get(url, dst, want, note=None):
    calls.append(url)
    data = open(src_tar if url.endswith('a.tar.gz') else lib_tar, 'rb').read()
    open(dst, 'wb').write(data)
    if note:
        note(len(data))
    return True, hashlib.sha256(data).hexdigest(), None


BIN = TMP + '/bin'
r = engine_llama.fetch_bin(BIN, 'cuda', PINNED, get=fake_get, progress=lambda ph, pct: steps.append((ph, pct)))
ok(r['ok'] and r['how'] == 'fetched' and os.path.exists(r['bin'] + '/llama-server') and os.access(r['bin'] + '/llama-server', os.X_OK), r)
ok(len(r['libs']) == 2 and calls == ['http://x/b1/a.tar.gz', 'http://x/b1/b.tar.gz'] and steps and steps[0][0] == 'install', (r, calls))
ok(not os.path.exists(BIN + '/dl'))                                                      # 落とした包みは残さない
r2 = engine_llama.fetch_bin(BIN, 'cuda', PINNED, get=fake_get)
ok(r2['ok'] and r2['how'] == 'kept' and len(calls) == 2 and r2['bin'] == r['bin'])       # 同じ版・同じ中身なら落とし直さない
ok(engine_llama.fetch_bin(BIN, 'cpu', PINNED, get=fake_get)['how'] == 'fetched')         # 種類が違えば入れ直す
ok(engine_llama.fetch_bin(TMP + '/b2', 'loose', PINNED, get=fake_get) == {'ok': False, 'tag': 'b1', 'kind': 'loose', 'why': 'unpinned'})   # 中身を決めていない物は落とさない
ok(engine_llama.fetch_bin(TMP + '/b2', 'none', PINNED, get=fake_get)['why'] == 'unpinned')
bad = engine_llama.fetch_bin(TMP + '/b3', 'cpu', PINNED, get=lambda u, d, w, note=None: (False, 'f' * 64, 'sha256'))
ok(not bad['ok'] and bad['why'] == 'sha256' and bad['file'] == 'a.tar.gz' and not os.path.exists(TMP + '/b3/BIN_OK'), bad)
evil = TMP + '/evil.tar.gz'
sha_e = make_tar(evil, [('../outside.txt', b'z', 0o644)])                               # 置き場の外へ出る名前の入った包みは、展開しない
bad = engine_llama.fetch_bin(TMP + '/b4', 'cpu', {'tag': 'b1', 'base': 'http://x', 'sets': {'cpu': [{'file': 'evil.tar.gz', 'sha256': sha_e}]}},
                             get=lambda u, d, w, note=None: (open(d, 'wb').write(open(evil, 'rb').read()) and True, sha_e, None))
ok(not bad['ok'] and bad['why'].startswith('unpack') and not os.path.exists(TMP + '/outside.txt') and not os.path.exists(TMP + '/b4/BIN_OK'), bad)

# GPU の世代に合わせて組み立てた道具: 全部同じ世代で、組み立てた物があるときだけ、先に試す
own_tar = TMP + '/t4.tar.gz'
sha_o = make_tar(own_tar, [('llama-b1/libggml-cuda.so', b't4', 0o644)])
OWN = dict(PINNED, cuda=[12, 8], fit={'7.5': 'cuda_75', '8.9': 'cuda_89'},
           sets=dict(PINNED['sets'], cudart=PINNED['sets']['cuda'][1:], cuda_75=[{'file': 't4.tar.gz', 'url': 'http://own/t4.tar.gz', 'sha256': sha_o, 'bytes': 7}]))
have, lack = (lambda least: ['/host/cuda']), (lambda least: None)
names = lambda *a, **k: [x[0] for x in engine_llama.plans(*a, **k)]
ok(names('cuda', OWN, ['7.5'], have) == names('cuda', OWN, ['7.5', '7.5'], have) == ['cuda_75', 'cuda'])
ok(names('cuda', OWN, ['8.9'], have) == names('cuda', OWN, ['7.5', '8.9'], have) == names('cuda', OWN, [], have) == names('cuda', OWN, ['8.6'], have) == ['cuda'])   # 組み立てた物が無い、世代が混じる、読めない: 公式
ok(names('cpu', OWN, ['7.5'], have) == ['cpu'] and names('cuda', PINNED, ['7.5'], have) == ['cuda'])
ok([len(x[1]) for x in engine_llama.plans('cuda', OWN, ['7.5'], have)] == [1, 2] and [len(x[1]) for x in engine_llama.plans('cuda', OWN, ['7.5'], lack)] == [2, 2])   # CUDA の部品が機械に無ければ、公式の包みから足す
os.environ['MAGI_LLAMA_SET'] = 'official'
ok(names('cuda', OWN, ['7.5'], have) == ['cuda']); del os.environ['MAGI_LLAMA_SET']


def own_get(url, dst, want, note=None):
    if url != 'http://own/t4.tar.gz':
        return fake_get(url, dst, want, note)
    calls.append(url)
    open(dst, 'wb').write(open(own_tar, 'rb').read())
    return True, sha_o, None


mine = len(calls)
r5 = engine_llama.fetch_bin(TMP + '/b5', 'cuda', OWN, get=own_get, caps=['7.5'], host=have)
ok(r5['ok'] and r5['set'] == 'cuda_75' and r5['host'] is True and r5['kind'] == 'cuda' and r5['libs'][-1] == '/host/cuda' and calls[mine:] == ['http://own/t4.tar.gz'] and engine_llama.fit_name(r5) == 'cuda_75', r5)
ok(engine_llama.fetch_bin(TMP + '/b5', 'cuda', OWN, get=own_get, caps=['7.5'], host=have)['how'] == 'kept' and len(calls) == mine + 1)
r6 = engine_llama.fetch_bin(TMP + '/b5', 'cuda', OWN, get=own_get, caps=['7.5'], host=lack)
ok(r6['ok'] and r6['set'] == 'cuda_75' and r6['host'] is False and calls[-1] == 'http://x/b1/b.tar.gz' and len(r6['libs']) == 2, r6)
r7 = engine_llama.fetch_bin(TMP + '/b6', 'cuda', OWN, caps=['7.5'], host=have, get=lambda u, d, w, note=None: (False, None, 'fetch: URLError') if 'own' in u else fake_get(u, d, w, note))
ok(r7['ok'] and r7['set'] == 'cuda' and r7['first'] == 'cuda_75: fetch: URLError' and engine_llama.fit_name(r7) is None, r7)                 # 落とせなければ、公式の配布物で続ける
r8 = engine_llama.fetch_bin(TMP + '/b7', 'cuda', OWN, caps=['7.5'], host=have, get=lambda u, d, w, note=None: (False, None, 'fetch: URLError'))
ok(not r8['ok'] and r8['why'] == 'fetch: URLError' and r8['first'].startswith('cuda_75'), r8)
del calls[mine:]

# 機械にある CUDA の部品: 3 つとも、組み立てた版以上のときだけ使う
def lib_dir(name, ver, parts=engine_llama.CUDA_PARTS):
    d = '%s/%s' % (TMP, name); os.makedirs(d)
    for x in parts:
        full = x + ver
        open('%s/%s' % (d, full), 'w').close(); os.symlink(full, '%s/%s' % (d, x)) if ver else None
    return d


new, old, part, bare = lib_dir('cu128', '.8.90'), lib_dir('cu125', '.5.39'), lib_dir('cu129', '.9.1', engine_llama.CUDA_PARTS[:2]), lib_dir('cuxx', '')
none = {'no-such-package-magi': ('x',)}
ok(engine_llama.host_cuda((12, 8), [old, part, new], none) == [new] and engine_llama.host_cuda((12, 8), [old, part, bare, TMP + '/nowhere'], none) is None)
ok(engine_llama.host_cuda((12, 8), [TMP + '/cu12*'], none) == [new] and engine_llama.host_cuda((12, 5), [TMP + '/cu125'], none) == [old])
ok(engine_llama.cuda_seen([TMP + '/cu12*', TMP + '/nowhere']) == ['12.5.39', '12.8.90', '12.9.1'] and engine_llama.cuda_seen([TMP + '/nowhere']) == [])
smi = lambda out, rc=0: (lambda *a, **k: type('R', (), {'returncode': rc, 'stdout': out})())
ok(engine_llama.gpu_caps(smi('7.5\n7.5\n')) == ['7.5', '7.5'] and engine_llama.gpu_caps(smi('', 9)) == [] and engine_llama.gpu_caps(lambda *a, **k: 1 / 0) == [])

# 本物の落とし方（_get）: 手元の HTTP から落として、SHA-256 を確かめる
web = http.server.ThreadingHTTPServer(('127.0.0.1', 0), lambda *a: http.server.SimpleHTTPRequestHandler(*a, directory=TMP))
web.RequestHandlerClass.log_message = lambda *a: None
threading.Thread(target=web.serve_forever, daemon=True).start()
url = 'http://127.0.0.1:%d/a.tar.gz' % web.server_address[1]
got = []
ok(engine_llama._get(url, TMP + '/got.bin', sha_a, got.append) == (True, sha_a, None) and sum(got) == os.path.getsize(src_tar))
res = engine_llama._get(url, TMP + '/got2.bin', '0' * 64)
ok(res[0] is False and res[1] == sha_a and res[2] == 'sha256' and not os.path.exists(TMP + '/got2.bin') and not os.path.exists(TMP + '/got2.bin.part'), res)
res = engine_llama._get(url + '.none', TMP + '/got3.bin', sha_a, tries=1)
ok(res[0] is False and res[2].startswith('fetch') and not os.path.exists(TMP + '/got3.bin'), res)
p = engine_llama.pin()                                                                    # 置いてある決まり: 版と、どの包みにも SHA-256
ok(p['tag'] and all(len(f['sha256']) == 64 and p['tag'] in f['file'] for k in ('cuda', 'cpu') for f in p['sets'][k]) and len(p['sets']['cuda']) == 2)
ok(all(len(f['sha256']) == 64 and f['bytes'] > 0 and p['tag'] in f['file'] and f['url'].endswith('/' + f['file']) for k in p['fit'].values() for f in p['sets'][k]))   # 組み立てた道具
ok(p['fit'].get('7.5') == 'cuda_75' and all(engine_llama.plans('cuda', p, [c], lambda least: d)[0][1] == p['sets'][n] + ([] if d else p['sets']['cudart'])
                                            for c, n in p['fit'].items() for d in (['/x'], None)))
ok([x[0] for x in engine_llama.plans('cuda', p, ['8.9'], lambda least: ['/x'])] == ['cuda'])       # L4 は、確かめるまで公式の配布物

# ---- 2. 起動の言葉 ----
d = tempfile.mkdtemp(); open(d + '/a.gguf', 'w').close(); open(d + '/z.gguf', 'w').close()
specs = {'m': {'repo': 'r', 'gguf': {'file': 'z.gguf'}, 'prompt': 'hymt', 'engine': 'llama', 'size_gb': 1}, 'n': {'repo': 'r'},
         'v': {'repo': 'r', 'prompt': 'chat', 'vllm': {}}}
e = engine_llama.LlamaEngine(specs, work=d, bin_dir='/b', cpu=False)
c = e.command('m', d)
ok(c[0] == '/b/llama-server' and c[c.index('-m') + 1].endswith('/z.gguf') and c[c.index('--split-mode') + 1] == 'layer' and '-fa' not in c)
ok(c[c.index('-ngl') + 1] == '99' and c[c.index('-c') + 1] == '8192' and c[c.index('-np') + 1] == '8' and '--jinja' in c and '--no-slots' in c and c[c.index('--cache-ram') + 1] == '0' and c[c.index('--port') + 1] == '8773')
nn = e.command('n', d); ok(nn[nn.index('-m') + 1].endswith('/a.gguf'))                    # 名前の指定が無ければ、置き場の最初の GGUF
t = engine_llama.LlamaEngine(specs, work=d, bin_dir='/b', split='tensor', cpu=False).command('m', d)
ok(t[t.index('--split-mode') + 1] == 'tensor' and t[t.index('-fa') + 1] == 'on' and t[t.index('-ctk') + 1] == 'f16')
ok(engine_llama.LlamaEngine(specs, work=d, split='へん').split == 'layer')                # 知らない分け方は既定に戻す
cc = engine_llama.LlamaEngine(specs, work=d, bin_dir='/b', cpu=True)
k = cc.command('m', d)
ok(k[k.index('-ngl') + 1] == '0' and k[k.index('-c') + 1] == '2048' and k[k.index('-np') + 1] == '2' and '--split-mode' not in k and '-t' in k and cc.http_timeout == 900)
e.lean = True; ok('--no-webui' not in e.command('m', d) and '--jinja' in e.command('m', d)); e.lean = False
os.environ['MAGI_LLAMA_ARGS'] = '--no-mmap -b 512'; ok(e.command('m', d)[-3:] == ['--no-mmap', '-b', '512']); del os.environ['MAGI_LLAMA_ARGS']
try:
    e.gguf('m', tempfile.mkdtemp()); raise SystemExit('NG')
except RuntimeError:
    n += 1
ok(e._alive() is False)

# ---- 3. しまったモデルを使って、偽のサーバーで訳す ----
store = TMP + '/store/models/m'
os.makedirs(store); open(store + '/z.gguf', 'wb').write(b'G' * 5000)
os.environ['MAGI_STORE'] = TMP + '/store/models/{id}'
ok(engine_vllm.stored('m') is None)                                                       # 印が無い置き場は使わない
open(store + '/STORED_OK', 'w').write('m')
ok(engine_vllm.stored('m') == store)                                                      # GGUF 1 本の置き場も「しまってある」と見る
work = TMP + '/w1'
eng = engine_llama.LlamaEngine(specs, work=work, bin_dir=r['bin'], cpu=True, offline=True, local=TMP + '/local', port=8765)
eng.libs = r['libs']
eng.download('m', lambda *a: None)
ok(eng.path['m'] == TMP + '/local' and eng.placed['how'] == 'copy' and open(TMP + '/local/z.gguf', 'rb').read() == b'G' * 5000, eng.placed)
try:
    eng.download('n', lambda *a: None); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'not stored')                                                            # まとめ訳では、しまっていないモデルを落とさない
eng.load('m', lambda *a: None, wait_s=20)
seen = json.load(open(SEEN))
ok(seen['argv'][seen['argv'].index('-m') + 1] == TMP + '/local/z.gguf' and seen['ld'].split(':')[0] == r['bin'] and all(x in seen['ld'] for x in r['libs']), seen)
out = eng.translate_batch([('ja', 'ne', '明日の朝は九時に来てください。', {}), ('ne', 'ja', 'म भोलि आउँछु।', {}), ('ja', 'vi', '昼ごはんは食べましたか。', None)])
ok(out == ['[Nepali] 明日の朝は九時に来てください。', '[Japanese] म भोलि आउँछु।', '[Vietnamese] 昼ごはんは食べましたか。'], out)   # 考えた跡（<think>）は外す
ok(eng.translate_batch([('ja', 'ne', 'あ' * 3000, {})]) == [None])                         # 長すぎる文は None（仲立ちが too_long で断る）
eng.max_tokens = 4; ok(eng.translate_batch([('ja', 'ne', 'はい', {})]) == [None]); eng.max_tokens = 400   # 枠の終わりで切れた訳は渡さない
msg = [{'role': 'user', 'content': 'x' * 100}]
ok(eng._room(msg, {}) == 1024 - (100 + 6) // 2)                                           # 残りの長さ = 1 口の長さ - 型に入れた指示の長さ
H = [{'src': 'ja', 'text': '母は熱があります。' * 80, 'tgt': 'ne', 'out': 'आमा' * 150}, {'src': 'ja', 'text': '先生は？', 'tgt': 'ne', 'out': 'डाक्टर?'}]
sent = []
post0 = eng._post
eng._post = lambda path, body: (sent.append((path, body)), post0(path, body))[1]
specs['m']['sampling'] = {'repeat_penalty': 1.05}
o = eng.translate_batch([('ja', 'ne', 'もうすぐ来ます。' * 40, {'history': H})])
asks = [b for pth, b in sent if pth == '/v1/chat/completions']
ok(o[0] and len(asks) == 1 and '先生は？' in asks[0]['messages'][0]['content'] and '母は熱' not in asks[0]['messages'][0]['content'], o)   # 訳の分が残るだけ、新しい方から付ける
ok(asks[0]['repeat_penalty'] == 1.05 and asks[0]['temperature'] == 0 and 'chat_template_kwargs' not in asks[0] and asks[0]['messages'][0]['content'].startswith('[Background Information]\n'))
eng._post = post0; del specs['m']['sampling']
di = eng.diag(); ok('vllm.log' in di and 'free_gb' in di)
eng.unload(); time.sleep(0.3); ok(eng._alive() is False and eng.proc is None)

# 起動の言葉を知らないと言われたら、無くても動く物を外して 1 回だけやり直す
os.environ['FAKE_BAD_ARG'] = '1'
e2 = engine_llama.LlamaEngine(specs, work=TMP + '/w2', bin_dir=r['bin'], cpu=True, offline=True, port=8766); os.makedirs(e2.work)
e2.path['m'] = store
e2.load('m', lambda *a: None, wait_s=20)
ok(e2.lean and e2._alive() and '--no-webui' not in json.load(open(SEEN))['argv'])
ok(any('invalid argument' in x for x in e2.diag()['retried']) and 'why' not in e2.diag(), e2.diag())   # 手がかりに、断られた行が残る（やり直した起動の記録とは分けて）
e2.unload(); del os.environ['FAKE_BAD_ARG']
os.environ['FAKE_OOM'] = '1'                                                              # 記憶不足は、やり直さずに記憶不足として知らせる
e3 = engine_llama.LlamaEngine(specs, work=TMP + '/w3', bin_dir=r['bin'], cpu=False, offline=True, port=8767); os.makedirs(e3.work)
e3.path['m'] = store
try:
    e3.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except MemoryError:
    ok(not e3.lean)
del os.environ['FAKE_OOM']
# GPU で動かすはずなのに、GPU の記憶が使われていない（GPU 用の部品を読めず、黙って CPU で動いた）: 使わずに知らせる
big_store = TMP + '/bigstore'; os.makedirs(big_store); open(big_store + '/z.gguf', 'wb').write(b'G' * 4000000)
real_used = engine_llama.gpu_used_mb
ea = engine_llama.LlamaEngine(specs, work=TMP + '/wa', bin_dir=r['bin'], cpu=False, offline=True, port=8776); os.makedirs(ea.work)
ea.path['m'] = big_store
engine_llama.gpu_used_mb = lambda: 1
try:
    ea.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'no gpu offload' and ea.proc is None and ea.model is None)
seq = iter([100, 5100])                                                                    # 起こす前 100、読み込んだあと 5100 = このモデルで 5000 増えた
engine_llama.gpu_used_mb = lambda: next(seq)
ea.load('m', lambda *a: None, wait_s=20)
ok(ea.gpu_mb == 5000 and ea.diag()['gpu_mb'] == 5000 and ea._alive()); ea.unload()
engine_llama.gpu_used_mb = lambda: None                                                    # 読めないときは、止めない
ea.load('m', lambda *a: None, wait_s=20); ok(ea._alive() and 'gpu_mb' not in ea.diag()); ea.unload()
# llama.cpp が「載せた層の数」を書いていれば、それで決める: 0 層なら、記憶が使われていても断る / 全部載っていれば、記憶の読みが小さくても使う
os.environ['FAKE_OFFLOAD'] = '0/33'
engine_llama.gpu_used_mb = lambda: 9000
try:
    ea.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'no gpu offload' and ea.proc is None and ea.offload == [0, 33])
os.environ['FAKE_OFFLOAD'] = '33/33'
engine_llama.gpu_used_mb = lambda: 1
ea.load('m', lambda *a: None, wait_s=20)
ok(ea._alive() and ea.diag()['offload'] == [33, 33] and ea.diag()['gpu_mb'] == 0, ea.diag()); ea.unload()
del os.environ['FAKE_OFFLOAD']
# 起こす前から使われていた記憶は数えない（ほかのプログラムの分を、このモデルの分と取り違えない）
seq = iter([5000, 5001])
engine_llama.gpu_used_mb = lambda: next(seq)
try:
    ea.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'no gpu offload' and ea.gpu_mb == 1)
# 組み立てた道具で GPU に載らない: 公式の配布物に入れ替えて、1 回だけやり直す
def own_engine(work, port, **kw):
    e = engine_llama.LlamaEngine(specs, work=TMP + work, cpu=False, offline=True, port=port, get_bin=lambda dst, kind, progress=None, caps=None:
                                 engine_llama.fetch_bin(dst, kind, OWN, get=own_get, progress=progress, caps=['7.5'] if caps is None else caps, host=have), **kw)
    e.download('m', lambda *a: None)
    e.path['m'] = big_store
    return e


mine = len(calls)
ef = own_engine('/wf', 8777)
ok(ef.fit == 'cuda_75' and ef.libs[-1] == '/host/cuda' and ef.fell is None)
seq = iter([0, 1, 0, 5000])                                                               # 1 回目は載らず、入れ替えた後は載る
engine_llama.gpu_used_mb = lambda: next(seq)
ef.load('m', lambda *a: None, wait_s=20)
ok(ef._alive() and ef.fell == 'cuda_75: no gpu offload' and ef.fit is None and ef.bin['set'] == 'cuda' and ef.diag()['fell'] == ef.fell
   and calls[mine:] == ['http://own/t4.tar.gz', 'http://x/b1/a.tar.gz', 'http://x/b1/b.tar.gz'], (ef.fell, calls[mine:]))
ef.unload()
eg = own_engine('/wg', 8778)                                                              # 組み立てた道具で動けば、そのまま使う
engine_llama.gpu_used_mb = lambda: None
eg.load('m', lambda *a: None, wait_s=20); ok(eg._alive() and eg.fell is None and eg.fit == 'cuda_75' and eg.diag()['llama']['set'] == 'cuda_75'); eg.unload()
os.environ['FAKE_OOM'] = '1'                                                              # 記憶が足りないのは、道具のせいではない: 入れ替えない
try:
    eg.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except MemoryError:
    ok(eg.fell is None and eg.fit == 'cuda_75')
del os.environ['FAKE_OOM']
eh = own_engine('/wh', 8779)                                                              # 読み込みの途中で止められたら、入れ替えて起こし直さない
os.environ['FAKE_SLOW'] = '30'
before = len(calls)
threading.Timer(1.5, eh.unload).start()
try:
    eh.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except Exception as x:
    ok(eh.cancelled and eh.fell is None and len(calls) == before and eh.proc is None, (type(x).__name__, x, eh.cancelled, eh.fell))
del os.environ['FAKE_SLOW']
del calls[mine:]
engine_llama.gpu_used_mb = real_used
e4 = engine_llama.LlamaEngine(specs, work=TMP + '/w4', bin_dir=r['bin'], cpu=True, offline=True, port=8768); os.makedirs(e4.work)
e4.path['m'] = tempfile.mkdtemp(); open(e4.path['m'] + '/q.gguf', 'w').close(); os.remove(e4.path['m'] + '/q.gguf')
try:
    e4.load('m', lambda *a: None, wait_s=5); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'no gguf')

# 前の回に起こしたサーバーが同じ番号で残っていたら、止めてから起こす（残りの答えを、新しいモデルと取り違えない）
import subprocess
old_srv = subprocess.Popen([r['bin'] + '/llama-server', '-m', store + '/z.gguf', '--port', '8769', '-c', '2048', '-np', '2'])
e8 = engine_llama.LlamaEngine(specs, work=TMP + '/w8', bin_dir=r['bin'], cpu=True, offline=True, port=8769); os.makedirs(e8.work)
for _ in range(100):
    if e8._alive():
        break
    time.sleep(0.1)
ok(e8._alive() and e8.strays() == [old_srv.pid], e8.strays())
os.remove(SEEN)
e8.path['m'] = store
e8.load('m', lambda *a: None, wait_s=20)
ok(e8.swept == 1 and old_srv.wait(5) is not None and e8.proc.poll() is None and e8.strays() == [] and e8.diag()['swept'] == 1)
ok('--alias' in json.load(open(SEEN))['argv'])                                           # 答えているのは、今起こした方
e8.unload()
busy = http.server.ThreadingHTTPServer(('127.0.0.1', 8771), type('B', (http.server.BaseHTTPRequestHandler,), {
    'log_message': lambda *a: None,
    'do_GET': lambda h: (h.send_response(200), h.send_header('Content-Length', '15'), h.end_headers(), h.wfile.write(b'{"status":"ok"}'))}))
threading.Thread(target=busy.serve_forever, daemon=True).start()
e9 = engine_llama.LlamaEngine(specs, work=TMP + '/w9', bin_dir=r['bin'], cpu=True, offline=True, port=8771); os.makedirs(e9.work)
e9.path['m'] = store
try:
    e9.load('m', lambda *a: None, wait_s=20); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'port busy' and e9.proc is None and e9.model is None)                    # 別のプログラムが使っている番号では、起こさずに知らせる
busy.shutdown()

# 道具が無ければ、落とす段で入れる（入らなければ、準備の失敗として知らせる）
e5 = engine_llama.LlamaEngine(specs, work=TMP + '/w5', cpu=True, offline=True, get_bin=lambda dst, kind, progress=None: {'ok': False, 'why': 'sha256', 'kind': kind})
try:
    e5.download('m', lambda *a: None); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'llama bin: sha256' and e5.diag()['llama'] == {'kind': 'cpu', 'why': 'sha256'})
e6 = engine_llama.LlamaEngine(specs, work=TMP + '/w6', cpu=True, offline=True,
                              get_bin=lambda dst, kind, progress=None: engine_llama.fetch_bin(dst, kind, PINNED, get=fake_get, progress=progress))
e6.download('m', lambda *a: None)
ok(e6.bin_dir.startswith(TMP + '/w6/llama_bin') and e6.placed == {'how': 'direct'} and e6.path['m'] == store)   # local を言わなければ、しまった場所のまま使う

# しまっていないモデル（Colab）: 決めたファイル 1 本を落とす
got = []
e7 = engine_llama.LlamaEngine(specs, work=TMP + '/w7', bin_dir=r['bin'], cpu=True, fetch=lambda model, progress: got.append(model) or d)
del os.environ['MAGI_STORE']
e7.download('m', lambda *a: None)
ok(got == ['m'] and e7.path['m'] == d)
# 道具とモデルは並べて落とす。どちらが遅くても、そろうまで待つ
both, mine = threading.Barrier(2, timeout=10), len(calls)


def side_by_side(work, tool_s, model_s, bad=None, tool=None):
    def get_bin(dst, kind, progress=None):
        both.wait(); time.sleep(tool_s); progress('install', 50); done.append('tool')
        return tool() if tool else engine_llama.fetch_bin(dst, kind, PINNED, get=fake_get)

    def fetch(model, progress):
        both.wait(); time.sleep(model_s); done.append('model')
        if bad:
            raise bad
        return d
    return engine_llama.LlamaEngine(specs, work=TMP + work, cpu=True, get_bin=get_bin, fetch=fetch)


for tool_s, model_s in ((0, 0.4), (0.4, 0)):
    done, said = [], []
    eb = side_by_side('/wb%d' % (tool_s > 0), tool_s, model_s)
    eb.download('m', lambda step, pct: said.append(step))
    ok(sorted(done) == ['model', 'tool'] and eb.path['m'] == d and os.path.exists(eb.bin_dir + '/llama-server') and said[0] == 'install' and 'download' in said, (done, said))
done = []
try:
    side_by_side('/wb2', 0.3, 0, bad=OSError('x')).download('m', lambda *a: None); raise SystemExit('NG')
except OSError:
    ok(done == ['model', 'tool'])                                                         # モデルで失敗しても、道具の片付けを待ってから知らせる
try:
    side_by_side('/wb3', 0, 0, tool=lambda: 1 / 0).download('m', lambda *a: None); raise SystemExit('NG')
except RuntimeError as x:
    ok(str(x) == 'llama bin: ZeroDivisionError')
# 読み込みの目安の長さ: T4 で公式の配布物を使うときだけ長い
real_caps = engine_llama.gpu_caps
engine_llama.gpu_caps = lambda: ['7.5']
eb.cpu, eb.fit = False, None; slow = eb.load_guess(); eb.fit = 'cuda_75'; quick = eb.load_guess(); eb.fit = None
engine_llama.gpu_caps = lambda: ['8.9']
ok(slow > 60 > quick == eb.load_guess(), (slow, quick)); engine_llama.gpu_caps = real_caps
del calls[mine:]

# ---- 4. 係の選び分け ----
class Fake:
    def __init__(self, name): self.name, self.log, self.work = name, [], TMP + '/' + name
    def warm(self): self.log.append('warm'); return 'w'
    def download(self, m, progress): self.log.append('download ' + m)
    def load(self, m, progress, *a): self.log.append('load ' + m)
    def unload(self): self.log.append('unload')
    def translate_batch(self, items): return [self.name] * len(items)
    def diag(self): return {'who': self.name}


fv, fl = Fake('vllm'), Fake('llama')
ro = engine_llama.Router(specs, vllm=fv, llama=fl)
ok(ro.overlap is True and ro.warm() == 'w' and fv.log == ['warm'] and ro.diag() == {'who': 'vllm'})
try:
    ro.translate_batch([1]); raise SystemExit('NG')
except RuntimeError:
    n += 1
ro.download('m', None); ok(ro.diag() == {'who': 'llama'})                                 # 落とす段で止まっても、手がかりは頼んだ係のもの
ro.load('m', None)
ok(fl.log == ['download m', 'load m'] and fv.log == ['warm', 'unload'] and ro.translate_batch([1, 2]) == ['llama', 'llama'] and ro.diag() == {'who': 'llama'})
ro.download('v', None); ro.load('v', None, 5)
ok(fv.log[-2:] == ['download v', 'load v'] and fl.log[-1] == 'unload' and ro.translate_batch([1]) == ['vllm'] and ro.name == 'vllm')   # 別の係のモデルは先に降ろす
ro.unload(); ok(fv.log[-1] == 'unload' and fl.log[-1] == 'unload' and ro.cur is None)
real = engine_llama.Router(specs, work=TMP + '/rw')
ok(isinstance(real.kinds['llama'], engine_llama.LlamaEngine) and real.kinds['llama'].work == TMP + '/rw/llama' and real.kinds['vllm'].port != real.kinds['llama'].port)

# ---- 5. Kaggle の道: つなぐ段、まとめ訳、しまう段 ----
import kaggle_env, kaggle_batch, kaggle_store, kaggle_job
models = {m['id']: m for m in json.load(open(HERE + '/models.json', encoding='utf-8'))['models']}
big = [i for i, m in models.items() if m.get('engine') == 'llama']
ok({'plamo8', 'hymt30', 'hymt7'} <= set(big) and all(models[i]['prompt'] in ('hymt', 'plamo') and len(models[i]['gguf']['sha256']) == 64 and len(models[i]['gguf']['rev']) == 40
                                              and models[i]['gguf']['file'].endswith('.gguf') and abs(models[i]['gguf']['bytes'] / 1e9 - models[i]['size_gb']) < 0.06 for i in big))
req = TMP + '/requests.jsonl'
open(req, 'w', encoding='utf-8').write('\n'.join(kaggle_job.probe_lines('hymt30', edges=True)))
ok(kaggle_env.llama_model() == 'hymt30' and kaggle_env.llama_model(TMP + '/none.jsonl') is None)
open(TMP + '/q.jsonl', 'w', encoding='utf-8').write('\n'.join(kaggle_job.sample_lines('qwen32', 2)))
ok(kaggle_env.llama_model(TMP + '/q.jsonl') is None)                                      # vLLM のモデルは、これまでどおりの道
bad = kaggle_env.install_llama(TMP + '/out/.magi_env', fetch=lambda dst, kind: {'ok': False, 'why': 'sha256', 'kind': kind, 'tag': 'b1'}, gpu=True)
ok(bad['ok'] is False and bad['why'] == 'llama' and {k: v for k, v in bad['llama'].items() if k != 'cuda'} == {'tag': 'b1', 'kind': 'cuda', 'why': 'sha256'} and isinstance(bad['llama']['cuda'], list) and engine_llama.read_marker() == {}, bad)
inst = kaggle_env.install_llama(TMP + '/out/.magi_env', fetch=lambda dst, kind: engine_llama.fetch_bin(dst, kind, PINNED, get=fake_get), gpu=False)
mk = engine_llama.read_marker()
ok(inst['ok'] and inst['how'] == 'llama' and inst['py'] == sys.executable and inst['llama']['kind'] == 'cpu' and mk['bin'].startswith(TMP + '/magi_llama/')
   and mk['env'] == TMP + '/out/.magi_env' and not os.path.exists(TMP + '/out/.magi_env'), (inst, mk))
real_fetch = engine_llama.fetch_bin                                                       # ここから先は、本物の配布元へ取りに行かせない
engine_llama.fetch_bin = lambda dst, kind, p=None, get=None, progress=None: real_fetch(dst, kind, PINNED, get=fake_get, progress=progress)
ok(kaggle_env.install(TMP + '/out/.magi_env', '/nowhere/*', online=False)['how'] == 'llama')   # 本文のひな形が呼ぶ形のまま、モデルで道が分かれる
ok(engine_llama.read_marker()['tag'] == 'b1' and len(calls) == 5, calls)                  # 同じ版・同じ種類が入っていれば、落とし直さない

st30 = TMP + '/kstore/models/hymt30'
os.makedirs(st30); open(st30 + '/' + models['hymt30']['gguf']['file'], 'wb').write(b'G' * 7000); open(st30 + '/STORED_OK', 'w').write('hymt30')
os.environ.update(MAGI_STORE=TMP + '/kstore/models/{id}', MAGI_OUT=TMP + '/out', MAGI_LLAMA_CPU='1')
os.makedirs(TMP + '/out', exist_ok=True)
t0 = time.time()
st = kaggle_batch.main(req, TMP + '/out/replies.jsonl', vram=99, wait_s=120)
rows = [json.loads(x) for x in open(TMP + '/out/replies.jsonl', encoding='utf-8') if x.strip()]
good = [x for x in rows if isinstance(x.get('text'), str)]
ok(st['left'] == 0 and not st['bad'] and st['phase'] == 'ready' and st['llama']['cpu'] is True and st['llama']['placed']['how'] == 'copy' and st['llama']['bin']['kind'] == 'cpu', st)
ok(len(good) >= 36 and any(x['text'].startswith('[Nepali] ') for x in good) and any(x['text'].startswith('[Japanese] ') for x in good), len(good))
errs = sorted(x['error'] for x in rows if x.get('error'))
ok(errs == ['bad_request', 'bad_request', 'lang', 'too_long'], errs)                       # 思わぬ入力は、その行だけ断る（ほかは訳す）
ok(os.path.exists(TMP + '/out/.magi_env/gguf/' + models['hymt30']['gguf']['file']) and st['times']['calls'] >= 1 and st['why'] == [])   # 写しは、あとで消される置き場の下
del os.environ['MAGI_LLAMA_CPU']
st = kaggle_batch.main(req, TMP + '/out/replies2.jsonl', wait_s=60)                        # GPU の無い機械で、確かめ用の合図も無ければ、訳さずに断って終わる
ok(st['phase'] != 'ready' and st['times']['calls'] == 0 and all('text' not in json.loads(x) for x in open(TMP + '/out/replies2.jsonl', encoding='utf-8') if x.strip()), st)

# しまう段: GGUF 1 本を落とし、大きさと中身を確かめてから印を書く
spec30 = models['hymt30']['gguf']
def fetch_ok(repo, dst_dir, size=7):
    os.makedirs(dst_dir, exist_ok=True); open(os.path.join(dst_dir, spec30['file']), 'wb').write(b'G' * size); os.makedirs(dst_dir + '/.cache', exist_ok=True)
seen_repo = []
r1 = kaggle_store.store_model('hymt30', TMP + '/s1', fetch=lambda repo, d: (seen_repo.append(repo), fetch_ok(repo, d))[1], sha=lambda p: spec30['sha256'])
ok(r1 == {'ok': False, 'why': 'size', 'bytes': 7, 'seconds': r1['seconds']} and not os.path.exists(TMP + '/s1/hymt30/STORED_OK') and seen_repo == [spec30['repo']], r1)
real_size = os.path.getsize
os.path.getsize = lambda p: spec30['bytes'] if p.endswith(spec30['file']) else real_size(p)   # 大きさだけ本物に見せる（19.5 GB は作らない）
try:
    r2 = kaggle_store.store_model('hymt30', TMP + '/s2', fetch=fetch_ok, sha=lambda p: 'f' * 64)
    ok(r2['ok'] is False and r2['why'] == 'sha256' and not os.path.exists(TMP + '/s2/hymt30/STORED_OK'), r2)
    r3 = kaggle_store.store_model('hymt30', TMP + '/s3', fetch=fetch_ok, sha=lambda p: spec30['sha256'])
    ok(r3['ok'] and r3['files'] == 2 and os.path.exists(TMP + '/s3/hymt30/STORED_OK') and not os.path.exists(TMP + '/s3/hymt30/.cache'), r3)
finally:
    os.path.getsize = real_size
os.environ['MAGI_STORE'] = TMP + '/s3/{id}'
ok(engine_vllm.stored('hymt30') == TMP + '/s3/hymt30')
ok(kaggle_store.sha256_of(src_tar) == sha_a)

# ---- 6. 指示文（Hy-MT3 の配布元の形） ----
ok(engine_vllm.hymt_prompt('ne', ' はい。 ') == 'Translate the following text into Nepali. Note that you should only output the translated result '
                                              'without any additional explanation:\n\nはい。')
pr = engine_vllm.hymt_prompt('ja', 'Anh ăn cơm chưa?', rules=('no_add', 'no_you'))
ok(pr.startswith('[Source Text]\nAnh ăn cơm chưa?\n\n[Translation Tasks]\n1. Do not add') and pr.endswith('\n3. Translate the [Source Text] into Japanese.'))
pr = engine_vllm.hymt_prompt('vi', 'はい', history=H[1:], rules=('no_you',))            # no_you は日本語への訳だけの決まり: ほかの言語では足さない
ok(pr.count('\n') == 8 and 'Japanese: 先生は？\nNepali: डाक्टर?\n\nPlease translate the following text into Vietnamese, taking' in pr and pr.endswith('[Source Text]\nはい'), pr)
print('llama: %d 件 OK（%.1f 秒）' % (n, time.time() - t0))
