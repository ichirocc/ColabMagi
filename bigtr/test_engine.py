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
assert {b['prompt'] for _, b in sent[:2]} == {plamo_prompt('ne', '十二', 'ja'), plamo_prompt('vi', 'はい', 'ja')}
assert all('input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>' in b['prompt'] for _, b in sent[:2])           # 元の言語をいつも書く（書かないと、短いネパール語をヒンディー語として読む）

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

# 8) Colab の係（ColabEngine）: 道具の入れ方。標準はこれまでどおり（準備を頼まれてから、機械の Python へ入れ、そのあと落とす）
import engine_vllm
from engine_vllm import ColabEngine
def ce(fast, env=None, has=False, start=None, fetch_s=0.1):
    w = tempfile.mkdtemp(); pips, envs = [], []
    def st(model, path):
        p = Proc(); procs.append((model, p)); return p
    def env_(work, spec):
        envs.append(spec); return env(work, spec)
    e = ColabEngine({'m': {'repo': 'r', 'size_gb': 0}, 'm2': {'repo': 'r2', 'size_gb': 0}}, work=w, fast=fast, env=env_, pip=lambda: pips.append(1),
                    has=lambda: has, start=start or st, post=post, fetch=lambda r, pr: (time.sleep(fetch_s), '/m/' + r)[1])
    return e, pips, envs
e, pips, envs = ce(False, env=lambda w, s: 1 / 0); steps = []
assert e.warm() is None                                           # 合図が無ければ、先には入れない
e.download('m', lambda step, pct: steps.append(step))
assert pips == [1] and not envs and e.how == 'system' and getattr(e, 'py', None) is None and e.path['m'] == '/m/r' and steps[0] == 'install'
# 9) 速い道: ▶ の直後に入れ始め（1 回だけ）、入れている間にモデルを落とす。落とし終わったあとの残りだけ install と知らせる
e, pips, envs = ce(True, env=lambda w, s: (time.sleep(2.6), {'ok': True, 'py': '/v/bin/python'})[1]); steps = []
t0 = time.time(); t1 = e.warm(); assert e.warm() is t1 and time.time() - t0 < 0.2   # warm はすぐ返る。2 度呼んでも 1 つ
e.download('m', lambda step, pct: steps.append(step)); took = time.time() - t0
assert e.py == '/v/bin/python' and e.how == 'venv' and e.path['m'] == '/m/r' and not pips and len(envs) == 1, (e.how, pips, envs)
assert 'install' in steps and took < 3.6, (took, steps)           # 並べて進む（落とす側の見張りが止まるまでの 2 秒 + 2.6 秒ではない）
e.download('m2', lambda step, pct: steps.append(step)); assert len(envs) == 1 and not pips and e.path['m2'] == '/m/r2'   # 2 つ目のモデルでは入れ直さない
# 10) 別の置き場へ入れられなかった: これまでの入れ方へ。入れ直しは何度も試さない
e, pips, envs = ce(True, env=lambda w, s: {'ok': False, 'rc': 1})
e.warm(); time.sleep(0.2); e.download('m', lambda *a: None)
assert pips == [1] and len(envs) == 1 and e.how == 'system' and getattr(e, 'py', None) is None and e.path['m'] == '/m/r'
# 11) 機械に初めから vLLM がある: 何も入れない
e, pips, envs = ce(True, env=lambda w, s: 1 / 0, has=True)
assert e.warm() is None; e.download('m', lambda *a: None); assert not pips and not envs and e.how == 'given'
# 12) 別の置き場の道具が部品の食い違いで起きなかった: 機械の Python へ入れ直して 1 回だけやり直す。ほかの失敗ではやり直さない
def broken(text):
    seen = []
    def start(m, path):
        seen.append(getattr(e, 'py', None))
        if len(seen) == 1:
            open(e.work + '/vllm.log', 'ab').write(text); return Proc(code=1)
        return Proc()
    return start, seen
st, seen = broken(b"Traceback\nImportError: libcudart.so.13: cannot open shared object file\n")
e, pips, envs = ce(True, env=lambda w, s: {'ok': True, 'py': '/v/bin/python'}, start=st)
e.warm(); e.download('m', lambda *a: None); steps = []
e.load('m', lambda step, pct: steps.append(step), alive=lambda: len(seen) == 2)
assert seen == ['/v/bin/python', None] and pips == [1] and e.how == 'system' and e.model == 'm' and steps[0] == 'install', (seen, pips, steps)
st, seen = broken(b"RuntimeError: Engine core initialization failed\n")
e, pips, envs = ce(True, env=lambda w, s: {'ok': True, 'py': '/v/bin/python'}, start=st)
e.warm(); e.download('m', lambda *a: None)
try:
    e.load('m', lambda *a: None, alive=lambda: False); raise SystemExit('エラーにならない')
except RuntimeError:
    assert not pips and seen == ['/v/bin/python'] and e.how == 'venv'
# 13) 係に付けた起動の設定（下ごしらえの軽い形）と環境変数は、vLLM の起動の引数と環境に入る。「何秒かかった」の行を拾う
calls = []
real_popen = engine_vllm.subprocess.Popen
engine_vllm.subprocess.Popen = lambda cmd, **kw: calls.append((cmd, kw)) or Proc()
try:
    e = VllmEngine(SPECS, work=tempfile.mkdtemp(), post=post, fetch=lambda repo, pr: '/models/' + repo)
    e.opts = {'enforce_eager': True, 'compilation_config': {'mode': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY'}}; e.env = {'VLLM_ENABLE_STARTUP_PLAN': '1'}
    e.download('plamo31', lambda *a: None); e.load('plamo31', lambda *a: None, alive=lambda: True)
finally:
    engine_vllm.subprocess.Popen = real_popen
cmd, kw = calls[0]
assert '--enforce-eager' in cmd and cmd[cmd.index('--compilation-config') + 1] == '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}', cmd
assert '--trust-remote-code' in cmd and cmd[cmd.index('--dtype') + 1] == 'bfloat16'      # モデルごとの設定も残る
assert kw['env']['VLLM_ENABLE_STARTUP_PLAN'] == '1' and kw['env']['VLLM_NO_USAGE_STATS'] == '1'
lt = time.localtime(e.load_at); hh = '%02d:%02d:' % (lt.tm_hour, lt.tm_min)
def line(sec, text): return ('(EngineCore pid=7) INFO 12-30 %s%02d [core.py:441] %s\n' % (hh, (lt.tm_sec + sec) % 60, text)).encode()
open(e.work + '/vllm.log', 'ab').write(line(1, 'Loading weights took 41.20 seconds') + line(2, 'こんにちは took 3 s') + line(3, 'plain line')
                                       + line(5, 'init engine (profile, create kv cache, warmup model) took 110.23 s') + b'no stamp took 1 s\n')
tk = e.took()
assert [x[1] for x in tk] == ['Loading weights took 41.20 seconds', 'init engine (profile, create kv cache, warmup model) took 110.23 s'], tk
assert tk[1][0] - tk[0][0] == 4 or lt.tm_sec + 5 >= 60, tk          # 起動を頼んでからの秒（分をまたぐ見本は差を見ない）

# 14) 前の文（参考）と足す決まり: どちらも無ければ指示文はこれまでと同じ。あれば、頼みの文（最後の文）の前に置く。長すぎれば古い方から外す
import urllib.error
from engine_vllm import chat_prompt, history_block, rules_of, need_tokens, RULES
BASE = ('You are a professional Japanese (ja) to Nepali (ne) translator. Your goal is to accurately convey the meaning and '
        'nuances of the original Japanese text while adhering to Nepali grammar, vocabulary, and cultural sensitivities.\n'
        'Produce only the Nepali translation, without any additional explanations or commentary. '
        'Please translate the following Japanese text into Nepali:\n\n\nはい')
assert chat_prompt('ja', 'ne', ' はい ') == BASE and chat_prompt('ja', 'ne', 'はい', [], ()) == BASE
H = [{'src': 'ja', 'text': 'お茶を\nどうぞ', 'tgt': 'ne', 'out': 'चिया लिनुहोस्'}, {'src': 'ne', 'text': 'धन्यवाद', 'tgt': 'ja', 'out': 'ありがとう'}]
full = chat_prompt('ja', 'ne', 'はい', H, ('no_add', 'unknown'))
assert full.endswith('Please translate the following Japanese text into Nepali:\n\n\nはい') and full.startswith(BASE.split('\n')[0] + '\n' + RULES['no_add'] + '\nEarlier lines')
assert 'Japanese: お茶を どうぞ\nNepali: चिया लिनुहोस्\nNepali: धन्यवाद\nJapanese: ありがとう\nProduce only' in full   # 1 行ずつ、古い順、元の文と訳を続けて
assert full.count('はい') == 1 and history_block([]) == '' and history_block(None) == ''
assert rules_of({'rules': ['no_add']}, {}) == ('no_add',) and rules_of({}, {}) == () and rules_of({'rules': ['no_add']}, {'options': {'rules': []}}) == ()
assert rules_of({}, {'options': {'rules': ['no_add', 'x']}}) == ('no_add',) and rules_of({'rules': ['x']}, {'options': 'bad'}) == ()
assert RULES['no_you']['ja'] in chat_prompt('ne', 'ja', 'x', (), ('no_you',)) and chat_prompt('ja', 'ne', 'はい', (), ('no_you',)) == BASE   # 訳す言語が決まっている決まりは、その言語のときだけ足す
assert need_tokens('ja', 'あ' * 10, 400) == 56 and need_tokens('ne', 'क' * 10, 400) == 36 and need_tokens('ja', 'あ' * 500, 400) == 400

def server(counts, cut=(), bad=()):
    """偽のサーバー: /tokenize は指示の長さ（前の文の行数で決まる）を答え、訳の頼みは cut 回目なら途中で切れ、bad 回目なら 400 を返す。"""
    log = []
    def post(path, body):
        msg = body['messages'][0]['content']
        n = msg.count('\nJapanese: ') + msg.count('\nNepali: ')
        log.append((path, n))
        if path == '/tokenize':
            assert body.get('chat_template_kwargs') == {'enable_thinking': False}
            return {'count': counts[n], 'max_model_len': 1024}
        k = sum(1 for p_, _ in log if p_ != '/tokenize')
        if k in bad:
            raise urllib.error.HTTPError('http://x', 400, 'Bad Request', {}, None)
        return {'choices': [{'message': {'content': 'ठीक'}, 'finish_reason': 'length' if k in cut else 'stop'}]}
    return post, log

def chat(post, spec=None):
    e = VllmEngine({'qwen32': dict({'repo': 'x/z', 'size_gb': 0.001, 'prompt': 'chat'}, **(spec or {}))}, work=tempfile.mkdtemp(), post=post)
    e.model = 'qwen32'
    return e
H3 = H + [{'src': 'ja', 'text': 'はい', 'tgt': 'ne', 'out': 'हो'}]
post_, log = server({6: 300, 4: 200, 2: 100, 0: 50})
assert chat(post_).translate_batch([('ja', 'ne', 'いいえ', {'history': H3})]) == ['ठीक'] and log == [('/tokenize', 6), ('/v1/chat/completions', 6)]   # 入るなら全部付ける
post_, log = server({6: 1010, 4: 1000, 2: 900, 0: 50})                       # 残りが訳の分（4 字 × 3 + 16 = 28）に足りない間は、古い方から外す
assert chat(post_).translate_batch([('ja', 'ne', 'いいえ', {'history': H3})]) == ['ठीक'] and [n for _, n in log] == [6, 4, 2, 2]
post_, log = server({6: 1020, 4: 1020, 2: 1020, 0: 50})                      # 全部外しても、文そのものは訳す（数え直さない）
assert chat(post_).translate_batch([('ja', 'ne', 'いいえ', {'history': H3})]) == ['ठीक'] and log[-1] == ('/v1/chat/completions', 0) and len(log) == 4
post_, log = server({6: 300}, cut=(1,))                                      # 見積もりより長い訳で切れた: 参考を外してもう 1 回だけ
assert chat(post_).translate_batch([('ja', 'ne', 'いいえ', {'history': H3})]) == ['ठीक'] and [n for p_, n in log if p_ != '/tokenize'] == [6, 0]
post_, log = server({}, cut=(1,))                                            # 参考なしで切れた訳は渡さない = 長すぎる文（None）
assert chat(post_).translate_batch([('ja', 'ne', 'いいえ', {})]) == [None] and log == [('/v1/chat/completions', 0)]
post_, log = server({}, bad=(1,))                                            # 指示だけで枠を超えた（400）も同じ
assert chat(post_).translate_batch([('ja', 'ne', 'いいえ', {}), ('ja', 'ne', 'はい', None)])[0] is None
def down(path, body):
    raise urllib.error.HTTPError('http://x', 500, 'Server Error', {}, None)
try:
    chat(down).translate_batch([('ja', 'ne', 'いいえ', {})]); raise SystemExit('サーバーの失敗が、長すぎる文と見分けられていない')
except urllib.error.HTTPError:
    pass
def no_count(path, body):                                                    # 数えられないサーバーでも訳す（前の文は付けたまま頼む）
    if path == '/tokenize':
        raise OSError('no such path')
    return {'choices': [{'message': {'content': 'ठीक'}, 'finish_reason': 'stop'}]}
assert chat(no_count).translate_batch([('ja', 'ne', 'いいえ', {'history': H})]) == ['ठीक']
seen = []
def keep_body(path, body):
    seen.append(body); return {'choices': [{'message': {'content': 'ठीक'}, 'finish_reason': 'stop'}]}
chat(keep_body, {'rules': ['no_add']}).translate_batch([('ja', 'ne', 'いいえ', {}), ('ja', 'ne', 'いいえ', {'options': {'rules': []}})])
got = sorted(RULES['no_add'] in b_['messages'][0]['content'] for b_ in seen)
assert got == [False, True], got                                             # 一覧の決まりが既定、要求の options.rules でその文だけ外せる
# 翻訳専用の形（PLaMo・TranslateGemma）には、前の文も決まりも足さない。切れた訳は渡さない
def plain(path, body):
    seen.append((path, body))
    return {'choices': [{'text': ' ok', 'message': {'content': 'ok'}, 'finish_reason': 'length' if 'ながい' in str(body) else 'stop'}]}
e = VllmEngine({'p': {'prompt': 'plamo'}, 't': {'prompt': 'tgemma'}}, work=tempfile.mkdtemp(), post=plain)
for m_ in ('p', 't'):
    e.model = m_; del seen[:]
    assert e.translate_batch([('ja', 'vi', 'はい', {'history': H, 'options': {'rules': ['no_add']}}), ('ja', 'vi', 'ながい', {})]) == ['ok', None]
    assert all('Earlier lines' not in str(b_) and RULES['no_add'] not in str(b_) and p_ != '/tokenize' for p_, b_ in seen)

# 場面の説明は、元の言語ごとに決められる。要求にあれば、そちらが先（空の文字で外せる）
e = VllmEngine({'p': {'prompt': 'plamo', 'context': {'ja': 'ここは台所です。'}}}, work=tempfile.mkdtemp(), post=plain)
e.model = 'p'; del seen[:]
e.translate_batch([('ja', 'vi', 'はい', {}), ('vi', 'ja', 'vâng', {}), ('ja', 'vi', 'いいえ', {'options': {'context': ''}})])
got = {k: 'ここは台所です。' in b_['prompt'] for p_, b_ in seen for k in ('はい', 'vâng', 'いいえ') if k in b_['prompt']}
assert got == {'はい': True, 'vâng': False, 'いいえ': False}, got

print('engine: 15 場面 OK')
