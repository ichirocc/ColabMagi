"""しまったモデルの下見（kaggle_look.py、kaggle_dry.look_model）の机上検証。偽の部品で、段ごとの結果の形を確かめる。python3 bigtr/test_look.py"""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_dry, kaggle_job, kaggle_run

n = 0
def ok(cond, what):
    global n
    n += 1
    assert cond, what

tmp = tempfile.mkdtemp()
d = tmp + '/in/x/models/qwen32'
os.makedirs(d)
for name, size in (('config.json', 2), ('STORED_OK', 0), ('model-00001-of-00002.safetensors', 3 << 20), ('model-00002-of-00002.safetensors', 1 << 20), ('tokenizer.json', 2)):
    open(os.path.join(d, name), 'wb').write(b'{}' if size == 2 else b'\0' * size)

mods = tmp + '/mods'
os.makedirs(mods + '/vllm/engine')
open(mods + '/torch.py', 'w').write("__version__ = '2.14.0+cu130'\nclass cuda:\n    @staticmethod\n    def is_available(): return False\n")
open(mods + '/transformers.py', 'w').write('''__version__ = '5.0.0'
class _Tok:
    def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return '<|im_start|>user\\n' + msg[0]['content'] + '<|im_end|>\\n<|im_start|>assistant\\n' + ('' if enable_thinking else '<think>\\n\\n</think>\\n\\n')
    def encode(self, text): return list(range(len(text) // 3))
class AutoTokenizer:
    @staticmethod
    def from_pretrained(d): return _Tok()
''')
open(mods + '/vllm/engine/__init__.py', 'w').write('')
open(mods + '/vllm/engine/arg_utils.py', 'w').write('''import dataclasses, os
@dataclasses.dataclass
class EngineArgs:
    model: str = ''
    tensor_parallel_size: int = 1
    dtype: str = 'auto'
    seed: int = 0
    max_model_len: int = 0
    gpu_memory_utilization: float = 0.92
    enforce_eager: bool = False
    disable_log_stats: bool = False
    disable_custom_all_reduce: bool = False
    trust_remote_code: bool = False
    safetensors_load_strategy: str = None
    safetensors_prefetch_num_threads: int = 8
    def create_load_config(self):
        return type('L', (), {'safetensors_load_strategy': self.safetensors_load_strategy, 'load_format': 'auto'})()
    def create_model_config(self):
        if os.environ.get('FAKE_NO_CONFIG'):
            raise RuntimeError('Failed to infer device type')
        return type('M', (), {'dtype': 'torch.float16', 'max_model_len': self.max_model_len, 'architecture': 'Qwen3ForCausalLM'})()
''')
open(mods + '/vllm/__init__.py', 'w').write('''import os
from vllm.engine.arg_utils import EngineArgs
__version__ = '0.36.0'
class LLM:
    def __init__(self, model, *, tensor_parallel_size=1, dtype='auto', seed=0, gpu_memory_utilization=None, enforce_eager=False,
                 disable_custom_all_reduce=False, trust_remote_code=False, **kwargs):
        EngineArgs(model=model, tensor_parallel_size=tensor_parallel_size, dtype=dtype, seed=seed, gpu_memory_utilization=gpu_memory_utilization,
                   enforce_eager=enforce_eager, disable_custom_all_reduce=disable_custom_all_reduce, trust_remote_code=trust_remote_code, **kwargs)
        if os.environ.get('FAKE_HANG'):
            import time; time.sleep(60)
        raise RuntimeError('Failed to infer device type')
''')

os.environ['MAGI_FAKE_MODS'] = mods
store = tmp + '/in/*/models/{id}'
# 1. ふつうの回: 見つかる、読める、ひな形が作れる、設定は受け付けられ、機械が無いので立ち上げは止まる
r = kaggle_dry.look_model('qwen32', sys.executable, store=store, side=tmp + '/look1.json', limit_s=60)
L = r['look']
ok(r['found'] and r['files'] == 5 and r['weights'] == 2 and r['gb'] == 0.0 and r['read']['seconds'] >= 0 and r['look_rc'] == 0, r)
ok(L['parts']['ok'] and L['parts']['vllm'] == '0.36.0' and L['parts']['cuda'] is False, L['parts'])
ok(L['tok']['ok'] and L['tok']['how'] == 'think_off' and len(L['tok']['lens']) == 4 and all(a and b for a, b in L['tok']['think']) and min(L['tok']['room']) > 400, L['tok'])
ok(L['args']['ok'] and L['args']['unknown'] == [] and 'disable_custom_all_reduce' in L['args']['keys'] and 'safetensors_load_strategy' in L['args']['keys'], L['args'])
ok(L['config']['ok'] and L['config']['steps']['create_load_config']['safetensors_load_strategy'] == 'prefetch'
   and L['config']['steps']['create_model_config']['max_model_len'] == '1024', L['config'])
ok(L['llm']['ok'] is False and L['llm']['kind'] == 'RuntimeError' and L['llm']['bad_args'] is False, L['llm'])
ok(r['ok'] is True, '全体')
# 2. エンジンが知らない設定を渡していたら、はっきり「だめ」と出る
import engine_offline
keep = dict(engine_offline.LOADERS['prefetch'])
src = open(os.path.join(HERE, 'engine_offline.py'), encoding='utf-8').read()
bad = tmp + '/bad'
os.makedirs(bad)
for f in os.listdir(HERE):
    if f.endswith('.py') or f.endswith('.json'):
        open(os.path.join(bad, f), 'w', encoding='utf-8').write(open(os.path.join(HERE, f), encoding='utf-8').read())
open(bad + '/engine_offline.py', 'w', encoding='utf-8').write(src.replace("disable_custom_all_reduce=True)", "disable_custom_all_reduce=True, no_such_setting=1)"))
import subprocess
p = subprocess.run([sys.executable, bad + '/kaggle_look.py', d, 'qwen32', tmp + '/look2.json'], capture_output=True, text=True, timeout=60)
L2 = json.load(open(tmp + '/look2.json'))
ok(L2['args']['ok'] is False and L2['args']['unknown'] == ['no_such_setting'] and L2['llm']['bad_args'] is True and L2['llm']['kind'] == 'TypeError', L2)
# 3. モデルの形が読めない機械（GPU なしで断られる）でも、その段だけが「だめ」になり、ほかは進む
os.environ['FAKE_NO_CONFIG'] = '1'
r3 = kaggle_dry.look_model('qwen32', sys.executable, store=store, side=tmp + '/look3.json', limit_s=60)
del os.environ['FAKE_NO_CONFIG']
ok(r3['look']['config']['ok'] is False and r3['look']['config']['steps']['create_model_config']['kind'] == 'RuntimeError'
   and r3['look']['config']['steps']['create_load_config']['ok'] and r3['ok'] is True, r3['look']['config'])
# 4. 立ち上げが返ってこないとき: 外の時間切れで止め、済んだ段は残る（全体は「確かめきれていない」= だめ）
os.environ['FAKE_HANG'] = '1'
r4 = kaggle_dry.look_model('qwen32', sys.executable, store=store, side=tmp + '/look4.json', limit_s=4)
del os.environ['FAKE_HANG']
ok(r4['look_rc'] == 'timeout' and r4['look']['args']['ok'] and 'llm' not in r4['look'] and r4['ok'] is False, r4)
# 5. しまっていないモデル、部品が読めない python
ok(kaggle_dry.look_model('nai', sys.executable, store=store) == {'ok': False, 'found': False}, 'not stored')
del os.environ['MAGI_FAKE_MODS']
r5 = kaggle_dry.look_model('qwen32', sys.executable, store=store, side=tmp + '/look5.json', limit_s=60)
ok(r5['look']['parts']['ok'] is False and r5['look']['parts']['kind'] in ('ModuleNotFoundError', 'ImportError') and r5['ok'] is False, r5['look'])
# 6. 置く本文: モデルの下見は、エンジンとモデルの両方をつなぐ。GPU は付けない
calls = []
class Api:
    form = 'new'
    def push(self, body): calls.append(body); return {'error': 'stop here', '_http': 400}
kaggle_run.dry(Api(), 'someone', 'a' * 40, 'model-qwen32')
b = calls[0]
ok(b['kernelDataSources'] == ['someone/magi-bigtr-engine', 'someone/magi-bigtr-model-qwen32'] and 'enableGpu' not in b and 'MODE, REF, JOB = "model-qwen32"' in b['text'], b.get('kernelDataSources'))
calls.clear()
kaggle_run.dry(Api(), 'someone', 'a' * 40, 'install')
ok(calls[0]['kernelDataSources'] == ['someone/magi-bigtr-engine'], 'ほかの下見は今までどおり')
print('look: %d 件 OK' % n)
