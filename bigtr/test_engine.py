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

# 4) 起動のコマンド: 外から届かない 127.0.0.1、要求を記録しない、モデルごとの設定
import engine_vllm, subprocess
seen = []
class P2:
    def __init__(self, cmd, **kw): seen.append(cmd)
    def poll(self): return None
    def terminate(self): pass
    def wait(self, t): return 0
real = subprocess.Popen; engine_vllm.subprocess.Popen = P2
e = VllmEngine(SPECS, work=tempfile.mkdtemp(), post=post, fetch=lambda r, p: '/m'); e.download('plamo31', lambda *a: None)
e.load('plamo31', lambda *a: None, alive=lambda: True); engine_vllm.subprocess.Popen = real
c = seen[0]
assert c[c.index('--host') + 1] == '127.0.0.1' and '--enable-log-requests' not in c and '--disable-log-requests' not in c and '--trust-remote-code' in c
assert c[c.index('--dtype') + 1] == 'bfloat16', c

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
print('engine: 6 場面 OK')
