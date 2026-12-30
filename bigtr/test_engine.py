"""訳す係（engine_vllm.py）の机上検証。vLLM の代わりに偽のサーバーを差し込む。python3 bigtr/test_engine.py"""
import sys, os, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_vllm import VllmEngine, clean, plamo_prompt
from middle import Middle

SPECS = {'plamo31': {'repo': 'x/y', 'size_gb': 0.001, 'prompt': 'plamo', 'vllm': {'trust_remote_code': True, 'dtype': 'bfloat16'}},
         'qwen32': {'repo': 'x/z', 'size_gb': 0.001, 'prompt': 'chat'}}


class Proc:
    def __init__(self, code=None): self.code = code; self.ended = False
    def poll(self): return self.code
    def terminate(self): self.ended = True; self.code = 0
    def wait(self, t): return 0
    def kill(self): pass


sent, procs = [], []
def post(path, body):
    sent.append((path, body))
    if path == '/v1/completions':
        return {'choices': [{'text': ' १२ ok<|plamo:tag|>'}]}
    return {'choices': [{'message': {'content': '<think>x</think>「はい」'}}]}

def mk(start=None, **kw):
    w = tempfile.mkdtemp()
    def st(model, path):
        p = Proc(); procs.append((model, p)); return p
    return VllmEngine(SPECS, work=w, start=start or st, post=post, fetch=lambda repo, pr: '/models/' + repo, **kw)

# 1) 落とす → 読み込む → 訳す（PFML3 の形、止める印、ネパール語の数字、印より後ろは捨てる）
e = mk(); pr = []
e.download('plamo31', lambda ph, pc: pr.append((ph, pc)))
e.load('plamo31', lambda ph, pc: None, alive=lambda: True)
out = e.translate_batch([('ja', 'ne', '十二', {}), ('ja', 'vi', 'はい', {})])
assert out == ['12 ok', '१२ ok'], out
p = sent[0][1]
assert sent[0][0] == '/v1/completions' and p['temperature'] == 0 and p['stop'] == ['<|plamo:tag|>', '<|plamo:bos|>'] and p['add_special_tokens'] is True
assert {b['prompt'] for _, b in sent[:2]} == {plamo_prompt('ne', '十二'), plamo_prompt('vi', 'はい')}

# 2) モデルを替えると、前のプロセスを先に降ろす。会話の形のモデルは考えの文と引用符を落とす
e.download('qwen32', lambda *a: None)
e.load('qwen32', lambda *a: None, alive=lambda: True)
assert procs[0][1].ended and e.model == 'qwen32'
assert e.translate_batch([('ja', 'vi', 'はい', {})]) == ['はい']
assert sent[-1][1]['chat_template_kwargs'] == {'enable_thinking': False}

# 3) 起動に失敗: この回の記録に out of memory があれば MemoryError、無ければ別のエラー
def boot_log(text):
    def start(m, p):
        open(e.work + '/vllm.log', 'ab').write(text); return Proc(code=1)
    return start
for text, exc in ((b'CUDA out of memory', MemoryError), (b'other', RuntimeError)):
    e = mk(start=boot_log(text)); e.download('plamo31', lambda *a: None)
    try:
        e.load('plamo31', lambda *a: None, alive=lambda: False); raise SystemExit('エラーにならない')
    except exc:
        pass

# 3b) 記録は足し書き: 前に別のモデルで記憶不足になった文が残っていても、今回の失敗の理由と取り違えない。文の長さの分が入らない失敗も記憶不足
for text, exc in ((b'bad argument', RuntimeError), (b'which is larger than the available KV cache memory (0.7 GiB)', MemoryError), (b'No available memory for the cache blocks.', MemoryError)):
    e = mk(start=boot_log(text)); e.download('plamo31', lambda *a: None)
    open(e.work + '/vllm.log', 'wb').write(b'CUDA out of memory (an earlier model)\n')
    try:
        e.load('plamo31', lambda *a: None, alive=lambda: False); raise SystemExit('エラーにならない')
    except exc:
        pass

# 3c) 失敗の手がかり: 記録の末尾が呼び出し元の積み重ねだけでも、この回の起動で出た例外の行を拾う（前の回の行は拾わない、同じ行は 1 度だけ）
e = mk(start=boot_log(b'(EngineCore pid=7) ERROR [core.py:1] RuntimeError: `a` must be float16 or bfloat16\n' + b'  File "x.py", line 1\n' * 200
                      + b'RuntimeError: Engine core initialization failed. See root cause above.\n' * 2)); e.download('plamo31', lambda *a: None)
open(e.work + '/vllm.log', 'wb').write(b'ValueError: from an earlier start\n')
try:
    e.load('plamo31', lambda *a: None, alive=lambda: False); raise SystemExit('エラーにならない')
except RuntimeError:
    pass
d = e.diag(300)
assert 'must be float16' not in d['vllm.log'] and len(d['why']) == 2 and d['why'][0].endswith('RuntimeError: `a` must be float16 or bfloat16'), d
assert 'earlier start' not in ' '.join(d['why']) and d['why'][1].startswith('RuntimeError: Engine core')

# 3d) 読み込みのどこで時間がかかったか: 起動を頼んでからの秒で、3 秒以上あいた所の前後の行だけ（最初の行までの秒 = 部品を読み込んでいた時間）
e = mk(); e.load_at = time.time() - 100
def at(off):
    t = time.localtime(e.load_at + off); return '%02d-%02d %02d:%02d:%02d' % (t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec)
open(e.work + '/vllm.log', 'w').write('\n'.join(['no stamp', 'INFO %s [a.py:1] first' % at(21), 'INFO %s [a.py:2] quick' % at(22), 'INFO %s [b.py:3] weights' % at(23),
                                                '(EngineCore pid=9) INFO %s [b.py:4] took 40 s' % at(63), 'INFO %s [c.py:5] next' % at(64), 'INFO %s [d.py:6] ready' % at(65)]))
assert e.marks() == [[21, '[a.py:1] first'], [23, '[b.py:3] weights'], [63, '[b.py:4] took 40 s'], [65, '[d.py:6] ready']], e.marks()
os.remove(e.work + '/vllm.log'); assert e.marks() == []

# 3e) 訳す道具を別の置き場へ: uv があれば uv、無ければ venv + pip。入れ終わった印があれば入れ直さない。失敗は場所と番号を返し、印を書かない
from engine_vllm import make_env
ran = []
class R:
    def __init__(self, rc): self.returncode = rc
def runner(rc_at=None):
    def run(c, **kw):
        ran.append(c); return R(1 if rc_at is not None and len(ran) - 1 == rc_at else 0)
    return run
w = tempfile.mkdtemp(); os.makedirs(w + '/venv')
r = make_env(w, 'vllm==9', run=runner(), which=lambda n: '/bin/uv')
assert r['ok'] and r['how'] == 'uv' and r['py'] == w + '/venv/bin/python' and ran[0][:2] == ['uv', 'venv'] and ran[1][:3] == ['uv', 'pip', 'install'] and ran[1][-1] == 'vllm==9'
del ran[:]; r = make_env(w, 'vllm==9', run=runner(), which=lambda n: '/bin/uv')
assert r['ok'] and r['how'] == 'kept' and ran == []                       # 同じ物が入っている: 何も動かさない
r = make_env(w, 'vllm==10', run=runner(rc_at=1), which=lambda n: None)    # 別の版を頼むと入れ直す。uv が無ければ venv + pip。2 つ目で失敗
assert not r['ok'] and r['how'] == 'pip' and r['rc'] == 1 and ran[0][1:3] == ['-m', 'venv'] and open(w + '/venv/.magi_ok').read() == 'vllm==9'

# 4) 起動のコマンド: 外から届かない 127.0.0.1、要求を記録しない、モデルごとの設定
import engine_vllm, subprocess
seen = []
envs = []
class P2:
    def __init__(self, cmd, **kw): seen.append(cmd); envs.append(kw.get('env') or {})
    def poll(self): return None
    def terminate(self): pass
    def wait(self, t): return 0
real = subprocess.Popen; engine_vllm.subprocess.Popen = P2
e = VllmEngine(SPECS, work=tempfile.mkdtemp(), post=post, fetch=lambda r, p: '/m'); e.download('plamo31', lambda *a: None)
e.load('plamo31', lambda *a: None, alive=lambda: True); engine_vllm.subprocess.Popen = real
c = seen[0]
assert c[c.index('--host') + 1] == '127.0.0.1' and '--enable-log-requests' not in c and '--disable-log-requests' not in c and '--trust-remote-code' in c
assert c[c.index('--dtype') + 1] == 'bfloat16', c
assert envs[0].get('VLLM_NO_USAGE_STATS') == '1' and envs[0].get('PATH') == os.environ.get('PATH')   # 統計を外へ送らない。ほかの環境はそのまま

# 4b) 一覧（models.json）のどのモデルの設定も、vLLM が読める引数になる: 表は JSON（Python の書き方のままだと、起動の前に引数の誤りで止まる）、真偽は --名前 / --no-名前
import json
from engine_vllm import flag
assert flag('limit_mm_per_prompt', {'image': 0}) == ['--limit-mm-per-prompt', '{"image": 0}']
assert flag('enforce_eager', True) == ['--enforce-eager'] and flag('enforce_eager', False) == ['--no-enforce-eager']
assert flag('dtype', 'half') == ['--dtype', 'half'] and flag('gpu_memory_utilization', 0.9) == ['--gpu-memory-utilization', '0.9'] and flag('x', None) == []
REAL = {m['id']: m for m in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models.json'), encoding='utf-8'))['models']}
engine_vllm.subprocess.Popen = P2
for mid_ in REAL:
    del seen[:]
    e = VllmEngine(REAL, work=tempfile.mkdtemp(), post=post, fetch=lambda r, p: '/m'); e.download(mid_, lambda *a: None)
    e.load(mid_, lambda *a: None, alive=lambda: True)
    c = seen[0]
    for i, x in enumerate(c):
        if x.startswith('{') or x.startswith('['):
            json.loads(x)                                           # 表・並びは JSON として読める
        assert "{'" not in x and x not in ('True', 'False'), (mid_, c)   # Python の書き方のまま渡していない
    assert c[c.index('--served-model-name') + 1] == mid_
    if REAL[mid_].get('vllm', {}).get('limit_mm_per_prompt') is not None:
        assert c[c.index('--limit-mm-per-prompt') + 1] == '{"image": 0}', c
engine_vllm.subprocess.Popen = real

# 5) 仲立ちとつないで、準備から訳まで（受け口はすぐ返る）
e = mk(); real_load = e.load
e.load = lambda m, pr: real_load(m, pr, alive=lambda: True)
m = Middle([{'id': 'plamo31', 'size_gb': 17.2, 'caps': []}], e, 'b1', own=[('ja', 'ne', 'a')])
r = m.handle('/cmd', {'v': 1, 'req': 'r1', 'cmd': 'prepare', 'args': {'model': 'plamo31'}, 'by': 'user'})
assert r['state'] == 'accepted'
t = time.time()
while m.handle('/health', {'v': 1}).get('ready') is not True and time.time() - t < 10: time.sleep(0.05)
r = m.handle('/translate', {'v': 1, 'id': 't1', 'src': 'ja', 'tgt': 'ne', 'text': '十二'})
assert r.get('text') == '12 ok', (r, m.hub.phase, m.hub.error)
m.close()
assert clean('ja', '“a”') == 'a'
print('engine: 7 場面 OK')
