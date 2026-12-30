"""本物の Kaggle での確かめ（kaggle_run.py）と、呼び方の手本（kaggle_api.py）の机上検証。python3 bigtr/test_kaggle_run.py
手元に偽の Kaggle を立てる。偽の Kaggle は、置かれた本文を実際に走らせて、その出力を返す（アプリ → 置く → 動く → 受け取る、を端から端まで通す）。"""
import io, json, os, shutil, subprocess, sys, tarfile, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import kaggle_api, kaggle_job, kaggle_run

ROOT = tempfile.mkdtemp()
K = {}            # slug -> {body, version, state, out}
SEEN = {'signed_auth': set(), 'auth': set(), 'calls': []}


def start(slug, body):
    k = K.setdefault(slug, {'version': 0, 'state': '', 'out': os.path.join(ROOT, slug.replace('/', '_'))})
    k['version'] += 1; k['body'] = body
    if body.get('kernelExecutionType') == 'QUICK_SAVE':
        return k                                               # 置くだけ: 動かさない
    k['state'] = 'queued'
    def go():
        time.sleep(0.3); k['state'] = 'running'
        shutil.rmtree(k['out'], ignore_errors=True)            # 新しい版が動き出すと、前の版の出力は見えなくなる
        os.makedirs(k['out'], exist_ok=True)
        tmp = tempfile.mkdtemp()
        k['log'] = os.path.join(tmp, 'log.txt')
        with open(k['log'], 'wb') as lf:                       # 記録は、動いている途中から読める物として出す
            r = subprocess.run([sys.executable, '-c', body['text']], stdout=lf, stderr=subprocess.PIPE, timeout=300,
                               env=dict(os.environ, MAGI_LOCAL_SRC=TOP, MAGI_OUT=k['out'], MAGI_TMP=tmp))
        time.sleep(0.4)                                        # 終わってから「終わり」が見えるまでの間
        k['state'] = 'complete' if r.returncode == 0 else 'error'; k['fail'] = r.stderr.decode('utf-8', 'replace')[-200:]
    threading.Thread(target=go, daemon=True).start()
    return k


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def out(self, code, obj=None, raw=None):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        SEEN['auth'].add(self.headers.get('Authorization'))
        m = self.path.rsplit('/', 1)[1]; SEEN['calls'].append(m)
        slug = body.get('slug') or '%s/%s' % (body.get('userName'), body.get('kernelSlug'))
        if m == 'SaveKernel':
            bad = [x for x in body.get('kernelDataSources') or [] if x not in K]
            k = start(slug, body)
            return self.out(200, {'ref': '/' + slug, 'url': 'x', 'versionNumber': k['version'], 'error': '', 'invalidKernelSources': bad})
        if m == 'GetAcceleratorQuotaStatistics':
            return self.out(200, {'quotaRefreshTime': '2027-01-02T00:00:00Z', 'gpuQuota': {'timeUsed': '10s', 'totalTimeAllowed': '108000s'}})
        if slug not in K:
            return self.out(404, {'code': 404, 'message': 'no such kernel'})
        k = K[slug]
        if m == 'GetKernelSessionStatus':
            return self.out(200, {'status': k['state'], 'failureMessage': k.get('fail', '') if k['state'] == 'error' else ''})
        if m == 'ListKernelSessionOutput':
            fs = [os.path.relpath(os.path.join(d, f), k['out']) for d, _, ff in os.walk(k['out']) for f in ff]
            log = open(k['log'], encoding='utf-8', errors='replace').read() if k.get('log') and os.path.exists(k['log']) else ''
            return self.out(200, {'files': [{'url': '%s/signed/%s/%s?sig=1' % (BASE, slug.replace('/', '_'), f), 'fileName': f} for f in sorted(fs)],
                                  'log': json.dumps([{'stream_name': 'stdout', 'time': 1.0, 'data': ln + '\n'} for ln in log.split('\n') if ln])})
        if m == 'GetKernel':
            b = k['body']
            return self.out(200, {'metadata': {'machineShape': b.get('machineShape', 'None'), 'enableGpu': bool(b.get('enableGpu')), 'isPrivate': b.get('isPrivate'),
                                               'enableInternet': b.get('enableInternet'), 'kernelDataSources': b.get('kernelDataSources') or [], 'currentVersionNumber': k['version']}})
        if m == 'DeleteKernel':
            del K[slug]; return self.out(200, {})
        self.out(404, {'code': 404, 'message': 'no'})

    def do_GET(self):
        if self.path.startswith('/signed/'):
            SEEN['signed_auth'].add(self.headers.get('Authorization'))
            return self.out(200, raw=open(os.path.join(ROOT, self.path[len('/signed/'):].split('?')[0]), 'rb').read())
        self.out(404, {'code': 404, 'message': 'no'})


srv = ThreadingHTTPServer(('127.0.0.1', 0), H); BASE = 'http://127.0.0.1:%d' % srv.server_port
threading.Thread(target=srv.serve_forever, daemon=True).start()
Real = kaggle_api.Api
kaggle_run.kaggle_api.Api = lambda user, **kw: Real(user, new=BASE + '/v1/kernels.KernelsApiService/', old=BASE + '/api/v1/kernels/', **kw)
kaggle_run.WATCH.update(cpu=1.5, gpu=1.5, poll=0.3)
os.environ.update(KAGGLE_USERNAME='someone', KAGGLE_API_TOKEN='KGAT_secret'); os.environ.pop('GITHUB_SHA', None)
K['someone/' + kaggle_job.ENGINE] = {'version': 1, 'state': 'complete', 'out': ROOT, 'body': {}}       # しまったエンジンは、もうある物とする
conf = ROOT + '/conf.json'; out = ROOT + '/out.bin'
json.dump({'n': 1, 'big_n': 300, 'steps': ['echo-new', 'big', 'quota', 'quota#2', 'save-cpu', 'save-gpu', 'delete-check', 'nai']}, open(conf, 'w'))
buf = io.StringIO(); real_out = sys.stdout; sys.stdout = buf
try:
    rc = kaggle_run.main(conf, out)
finally:
    sys.stdout = real_out
pub = {r['step']: r for r in map(json.loads, buf.getvalue().strip().split('\n'))}
assert rc == 0 and pub['echo-new']['ok'] and pub['echo-new']['replies_ok'] and pub['echo-new']['job_ok'], pub['echo-new']
assert [s for _, s in pub['echo-new']['seen']][-1] == 'complete' and 'job.json' in pub['echo-new']['names'] and 'start_after_push_s' in pub['echo-new']
assert pub['big']['ok'] and pub['big']['text_kb'] > 30, pub['big']                                    # 300 文の用件も、同じ道で通る
assert pub['quota']['ok'] and 'gpuQuota' in pub['quota']['keys'] and pub['quota#2']['ok'] and pub['quota#2']['step'] == 'quota#2'   # 印を付けた段は、同じ段のくり返し
c = pub['save-cpu']
assert c['ok'] and c['ran'] is False and c['output_changed'] is False and c['had_output'] is True and c['version'] == 3, c   # 置くだけ = 版は増えるが、動かない
g = pub['save-gpu']
assert g['ok'] and g['ran'] is False and g['meta']['machineShape'] == 'NvidiaTeslaT4' and g['meta']['enableGpu'] is True and g['meta_sources'] == 1 and g['invalid_sources'] == 0, g
assert g['delete_http'] == 200 and 'someone/' + kaggle_run.GPU_SLUG not in K and pub['delete-check']['ok'] and 'someone/' + kaggle_run.SLUG not in K   # 試しの物は消してある
assert pub['nai']['ok'] is False
text = buf.getvalue()
assert 'someone' not in text and 'KGAT' not in text and 'http://' not in text and '明日の朝' not in text and 'sig=' not in text   # 公開の記録に、利用者名・鍵・URL・文は出ない
assert SEEN['auth'] == {'Bearer KGAT_secret'} and SEEN['signed_auth'] == {None}                        # 署名つきの URL には鍵を送らない
assert open(out, 'rb').read()[:1] != b'{' and len(open(out, 'rb').read()) > 500                        # くわしい結果は暗号化した物だけ
# 失敗で終わった回の出力、モデルをしまう段、GPU の確かめ（偽のエンジンと偽のモデルで、本番と同じ本文を端から端まで通す）
import kaggle_env
site = ROOT + '/site'; os.makedirs(site + '/vllm'); os.makedirs(site + '/torch/lib')
open(site + '/vllm/__init__.py', 'w', encoding='utf-8').write('''
import types
__version__ = "0.0-fake"
print("INFO 12-30 07:00:01 [gpu_worker.py:10] Model loading took 9.1 GiB and 12.5 seconds")
print("INFO 12-30 07:00:09 [core.py:20] init engine (profile, create kv cache, warmup model) took 7.25 seconds")
class _Tok:
    def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True, enable_thinking=True): return "CHAT:" + msg[0]["content"]
    def encode(self, text): return list(text)[::4]
class LLM:
    def __init__(self, **kw): self.kw = kw
    def get_tokenizer(self): return _Tok()
    def generate(self, prompts, sp, use_tqdm=False):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="[fake %d]" % len(p))]) for p in prompts]
def SamplingParams(**kw): return kw
''')
open(site + '/torch/__init__.py', 'w').write('__version__ = "0.0-fake"\nclass cuda:\n    @staticmethod\n    def empty_cache(): pass\n')
open(site + '/torch/lib/libbig.so', 'wb').write(b'L' * (9 << 20))
store = ROOT + '/in/a/engine'; pk = kaggle_env.pack(site, store, shards=2)
json.dump({'python': kaggle_env.PYV, 'form': 'tar', 'shards': pk['shards'], 'zst': False, 'files': pk['files'], 'pkgs': []}, open(store + '/ENGINE_OK', 'w'))
md = ROOT + '/in/b/models/qwen32'; os.makedirs(md); open(md + '/config.json', 'w').write('{}'); open(md + '/STORED_OK', 'w').write('x'); open(md + '/w.safetensors', 'wb').write(b'w' * 70000)
os.environ.update(MAGI_ENGINE_STORE=ROOT + '/in/*/engine', MAGI_STORE=ROOT + '/in/*/models/{id}', MAGI_VRAM_GB='30', MAGI_ENV_GB='0.001')
K['someone/' + kaggle_job.model_slug('qwen32')] = {'version': 1, 'state': 'complete', 'out': ROOT, 'body': {}}
before = len([c for c in SEEN['calls'] if c == 'SaveKernel'])
json.dump({'steps': ['gpu-qwen32']}, open(conf, 'w'))                                                  # steps に書いただけでは GPU を使わない
buf = io.StringIO(); sys.stdout = buf
try:
    kaggle_run.main(conf, out)
finally:
    sys.stdout = real_out
assert json.loads(buf.getvalue())['why'] == 'gpu not allowed' and len([c for c in SEEN['calls'] if c == 'SaveKernel']) == before
json.dump({'gpu_ok': ['qwen32'], 'gpu_n': 9, 'steps': ['fail-out', 'model-nai', 'cpu-batch', 'gpu-qwen32', 'watch-qwen32', 'delete-probe']}, open(conf, 'w'))
buf = io.StringIO(); sys.stdout = buf
try:
    kaggle_run.main(conf, out)
finally:
    sys.stdout = real_out
pub = {r['step']: r for r in map(json.loads, buf.getvalue().strip().split('\n'))}
f = pub['fail-out']; assert f['ok'] and f['ended'] == ['error'] and f['kept'] is True and f['log_kept'] is True and f['why_len'] > 0, f
assert pub['model-nai']['ok'] is False and pub['model-nai']['store'].get('why') in (None, 'unknown'), pub['model-nai']
cb = pub['cpu-batch']                                                           # 本番の本文を GPU なしで: エンジンは出力の置き場の下に置かれ、終わったら残っていない
assert cb['ok'] and cb['job_ok'] and cb['stage'] == 'done' and cb['engine']['place'] == 'out' and cb['engine']['big_how'] == 'copy' and cb['extra'] == 0 and cb['tidy_s'] >= 0, cb
assert cb['names'] >= 5 and 'start_after_push_s' in cb and 'end_to_done_s' in cb and cb['batch']['left'] == 0 and cb['batch']['calls'] >= 1 and cb['invalid_sources'] == 0, cb
assert 'machineShape' not in K['someone/' + kaggle_run.SLUG]['body'] and K['someone/' + kaggle_run.SLUG]['body']['kernelDataSources'] == ['someone/' + kaggle_job.ENGINE]   # GPU もモデルも付けていない
g = pub['gpu-qwen32']
w = pub['watch-qwen32']                                                         # 前の回の続き: 置き直さずに、同じ用件の結果を受け取る
assert w['ok'] and w['stage'] == 'done' and w['job'] == g['job'] and w['push'] == {} and w['shape'] == g['shape'], w
assert [c for c in SEEN['calls']].count('SaveKernel') == before + 4, SEEN['calls']                     # fail-out、model、cpu-batch、gpu の 4 回だけ置いた
assert g['ok'] and g['stage'] == 'done' and g['again'] == 'done' and g['job_ok'] and g['invalid_sources'] == 0, g
assert g['engine'].get('place') == 'out', g['engine']
assert g['engine']['big_how'] == 'copy' and g['engine']['copied'] == [1, 0.01] and g['engine']['libs'] == 1 and g['weights']['found'] is True and g['machine']['gpus'] == 0, g
assert g['image']['gpus'] == 0 and 'python' in g['image'] and 'py_store' not in g['engine']
assert g['first']['left'] == 0 and g['second']['left'] == 0 and g['first']['times']['calls'] >= 1 and 'roots' in g['first']['caches'], g
assert g['first']['log']['took'] == [['07:00:01', 'gpu_worker.py', 12.5], ['07:00:09', 'core.py', 7.25]] and g['first']['log']['first'] == '07:00:01', g['first']['log']
assert K.get('someone/' + kaggle_run.PROBE) is None and pub['delete-probe']['ok'] and pub['delete-probe']['gone'] is True       # 受け取ったあとに消すと、置き場ごと無くなる
# 利用者のアプリが置いたまとめ訳が動いている間は、GPU の確かめを置かない（GPU の仕事は 1 度に 1 つ）
K['someone/' + kaggle_job.SLUG] = {'version': 1, 'state': 'running', 'out': ROOT, 'body': {}}
before = len([c for c in SEEN['calls'] if c == 'SaveKernel'])
r, _ = kaggle_run.gpu(Real('someone', key='k', new=BASE + '/v1/kernels.KernelsApiService/', old=BASE + '/api/v1/kernels/'), 'someone', kaggle_job.REF, 'qwen32')
assert r == {'ok': False, 'why': 'busy'} and len([c for c in SEEN['calls'] if c == 'SaveKernel']) == before, r
del K['someone/' + kaggle_job.SLUG]
assert 'someone/' + kaggle_job.SLUG not in K                                    # 利用者がアプリから使う名前には、置きも消しもしない
text = buf.getvalue()
assert 'someone' not in text and 'KGAT' not in text and 'http://' not in text and '明日の朝' not in text and 'sig=' not in text and 'fake' not in text
# モデルをしまっていない機械（本物の Kaggle で GPU なしの確かめをするときの形）: 訳せずに終わるが、エンジンはつながり、置いた物は残らない
os.environ.update(MAGI_STORE=ROOT + '/nai/{id}'); os.environ.pop('MAGI_VRAM_GB')
api = Real('someone', token='KGAT_secret', new=BASE + '/v1/kernels.KernelsApiService/')
cb, priv = kaggle_run.cpu_batch(api, 'someone', kaggle_job.REF)
assert cb['ok'] and cb['engine']['ok'] and cb['engine']['place'] == 'out' and cb['extra'] == 0 and cb['stage'] in ('done', 'failed'), cb
assert cb['batch']['calls'] == 0 and cb['batch']['phase'] == 'idle', cb             # 訳していないことが数字で分かる（GPU が無いので、モデルは断られる）
for k in ('MAGI_ENGINE_STORE', 'MAGI_STORE', 'MAGI_ENV_GB'):
    os.environ.pop(k)
# 「置くだけ」が効かない相手だった場合: GPU 付きは置かない
real_start = start
def always_run(slug, body):
    return real_start(slug, dict(body, kernelExecutionType=None))
globals()['start'] = always_run
api = Real('someone', token='KGAT_secret', new=BASE + '/v1/kernels.KernelsApiService/')
r, _ = kaggle_run.echo(api, 'new', 'someone', kaggle_job.REF); assert r['ok']
before = len([c for c in SEEN['calls'] if c == 'SaveKernel'])
r, _ = kaggle_run.save_gpu(api, 'someone', kaggle_job.REF)
assert r['ok'] is False and r['why'] == 'quick save not proven' and 'someone/' + kaggle_run.GPU_SLUG not in K, r
assert len([c for c in SEEN['calls'] if c == 'SaveKernel']) == before + 1                               # CPU の 1 回だけで、GPU 付きは送っていない
globals()['start'] = real_start
# いちばん下流の確かめ: 途中の記録と出力が読めるか、終わりが見えるまでの秒数（偽の Kaggle は途中でも読める作り）
r, priv = kaggle_run.stream(api, 'someone', files=True, n=2, nap=1, poll=0.1)
assert r['ok'] and r['log_mid'] and [i for i, _ in r['marks']] == [0, 1] and all(0 <= d < 2 for _, d in r['marks']), r
assert r['file_mid'] is not None and 0.3 <= r['end_to_done_s'] < 3 and 'end.json' in r['names'], r
r, priv = kaggle_run.stream(api, 'someone', files=False, n=1, nap=1, poll=0.1)
assert r['ok'] and r['file_mid'] is None and r['names'] == [] and 'end_to_done_s' in r and [i for i, _ in r['marks']] == [0], r
# 手本の部品: 設定を読む、消す、無い物、つながらない
api = Real('someone', token='t', new=BASE + '/v1/kernels.KernelsApiService/')
assert api.get('nai').get('error') and api.delete('nai').get('error')
p = api.push(kaggle_job.push_body('someone', kaggle_job.sample_lines(), echo=True, slug='x-1', no_run=True)); assert p['versionNumber'] == 1
assert api.get('x-1')['currentVersionNumber'] == 1 and api.status('x-1')[0] == 'queued' and not api.delete('x-1').get('error') and api.get('x-1').get('error')
# エンジンをしまう・下見の段は、受け取った数字を公開用に絞る（中身は偽の答えで確かめる）
def fake_run(api, body, want=(), poll_s=5, max_s=0):
    job = [ln for ln in body['text'].split('\n') if 'JOB = ' in ln][0].split('"')[-2]
    data = {'store.json': {'ok': True, 'gb': 9.87, 'files': 100443, 'seconds': 368, 'install_s': 321.2, 'job': job, 'tail': '/home/someone/x', 'big': [['nvidia', 4500]]},
            'dry.json': {'ok': True, 'job': job, 't0': int(time.time()) + 7, 'at_end': 0.5, 'install': {'ok': True, 'unpack_s': 30.1},
                         'beside': {'pick': '/kaggle/huggingface', 'marks': ['/kaggle/huggingface'], 'hidden': '.magi_keep', 'env': {'HF_HOME': '/kaggle/huggingface/naisho'},
                                    'dirs': {'/kaggle/nbdev': {'n': 2, 'names': ['naisho.py', 'b'], 'same_dev': True}, '/kaggle/x': {'err': 'OSError'}}}}}
    return {'ok': True, 'stage': 'done', 'seen': [[1.0, 'complete']], 'push_s': 1.0, 'push': {'_http': 200}, 't_pushed': int(time.time()), 'done_s': 9.0,
            'names': ['engine/ENGINE_OK', 'engine/engine0.tar', 'store.json'], 'files': {w: json.dumps(data[w]).encode() for w in want}}
kaggle_run.kaggle_api.run = fake_run
r, priv = kaggle_run.engine(api, 'someone', kaggle_job.REF)
assert r['ok'] and r['store']['gb'] == 9.87 and 'tail' not in r['store'] and r['store']['big'] == [['nvidia', 4500]], r
r, priv = kaggle_run.dry(api, 'someone', kaggle_job.REF, 'install')
assert r['ok'] and r['dry']['install']['unpack_s'] == 30.1 and 5 <= r['start_after_push_s'] <= 9 and -1 <= r['end_to_done_s'] <= 4, r
bs = r['dry']['beside']                                  # 元からある置き場の中身の名前と設定の値は、公開の記録に出ない。暗号の中には残る
assert 'naisho' not in json.dumps(r) and bs['env'] == ['HF_HOME'] and bs['dirs'] == {'/kaggle/nbdev': {'n': 2, 'same_dev': True}, '/kaggle/x': {'err': 'OSError'}} and bs['pick'], r
assert priv['dry']['beside']['env']['HF_HOME'].endswith('naisho') and priv['dry']['beside']['dirs']['/kaggle/nbdev']['names'][0] == 'naisho.py'
# llama.cpp のモデルを GPU なしで訳させる段: 本番の本文に、確かめ用の合図（環境変数）だけを足す。公開の記録に、訳や起動の記録の行は出ない
seen = {}
def fake_cpu(api, body, want=(), poll_s=5, max_s=0):
    seen['body'] = body
    seen['job'] = [ln for ln in body['text'].split('\n') if ln.startswith('ECHO, REF, MAX_MIN, JOB')][0].split('"')[3]
    return {'ok': True, 'stage': 'done', 'push': {'_http': 200}, 't_pushed': int(time.time()), 'done_s': 9.0, 'files': {}}
def fake_named(api, slug, names):
    lines = kaggle_job.probe_lines('plamo8', edges=False)[1:4]
    rep = '\n'.join(json.dumps({'id': json.loads(x)['body']['id'], 'text': 'नमस्ते ひみつの訳'}, ensure_ascii=False) for x in lines)
    tm = {'bad': 0, 'left': 0, 'seconds': 80, 'phase': 'ready', 'error': None, 'times': {'load_s': 9.0, 'calls': 1}, 'why': ['E naisho /kaggle/input/x'],
          'llama': {'cpu': True, 'slots': 2, 'ctx': 2048, 'lean': False, 'placed': {'how': 'copy', 'gb': 5.3, 'seconds': 12.0, 'mb_s': 440, 'to': '/naisho'}, 'bin': {'tag': 'b1', 'kind': 'cpu', 'bin': '/naisho'}}}
    got = {'job.json': json.dumps({'job': seen['job'], 'stage': 'done', 'at': 99.0, 't0': int(time.time()) + 6}), 'times.json': json.dumps(tm),
           'engine.json': json.dumps({'ok': True, 'how': 'llama', 'seconds': 3.0, 'llama': {'tag': 'b1', 'kind': 'cpu', 'bin': '/naisho'}}), 'replies.jsonl': rep}
    return got, ['job.json', 'times.json', 'replies.jsonl'], {'log': 'x'}
kaggle_run.kaggle_api.run, real_named, kaggle_run.fetch_named = fake_cpu, kaggle_run.fetch_named, fake_named
r, priv = kaggle_run.cpubatch(api, 'someone', kaggle_job.REF, 'plamo8', n=3, max_min=20)
b = seen['body']
assert b['kernelDataSources'] == ['someone/magi-bigtr-engine', 'someone/magi-bigtr-model-plamo8'] and 'enableGpu' not in b and b['slug'].endswith('/' + kaggle_run.SLUG), b.keys()
assert '\nos.environ.update({"MAGI_LLAMA_CPU": "1"})\n' in b['text'] and compile(b['text'], 'x', 'exec')
assert r['ok'] and r['lines'] == 3 and r['shape']['taken'] == 3 and r['batch']['why_n'] == 1 and r['batch']['llama']['placed'] == {'how': 'copy', 'gb': 5.3, 'seconds': 12.0, 'mb_s': 440}, r
assert 'naisho' not in json.dumps(r, ensure_ascii=False) and 'ひみつ' not in json.dumps(r, ensure_ascii=False) and 'ひみつ' in priv['files']['replies.jsonl']
kaggle_run.fetch_named = real_named
srv.shutdown()
print('kaggle_run: 62 件 OK')
