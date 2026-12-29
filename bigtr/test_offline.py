"""まとめ訳（kaggle_batch.py + engine_offline.py）の机上検証。偽の vLLM を差し込む。本物の GPU も vLLM も使っていない。python3 bigtr/test_offline.py"""
import json, os, sys, tempfile, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
seen = {}
class Tok:
    def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        seen['think'] = enable_thinking; return 'CHAT:' + msg[0]['content']
class LLM:
    def __init__(self, **kw): seen['kw'] = kw
    def get_tokenizer(self): return Tok()
    def generate(self, prompts, sp, use_tqdm=False):
        seen['n'] = seen.get('n', 0) + len(prompts)
        o = lambda p: types.SimpleNamespace(outputs=[types.SimpleNamespace(text='नमस्ते १२' if 'Nepali' in p else 'Xin chào')])
        return [o(p) for p in prompts]
sys.modules['vllm'] = types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw)
import engine_offline, kaggle_batch
d = tempfile.mkdtemp(); m = d + '/models/qwen32'; os.makedirs(m)
open(m + '/config.json', 'w').write('{}')
os.environ['MAGI_STORE'] = d + '/models/{id}'
req = d + '/in.jsonl'; out = d + '/out.jsonl'
rows = [{'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': 'qwen32'}, 'by': 'user'}}] + \
       [{'path': '/translate', 'body': {'id': 't%d' % i, 'src': 'ja', 'tgt': 'ne' if i % 2 else 'vi', 'text': 'こんにちは %d' % i}} for i in range(30)]
open(req, 'w', encoding='utf-8').write('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows))
st = kaggle_batch.main(req, out, vram=28, wait_s=20)                      # 印（STORED_OK）が無い置き場は使わない
got = [json.loads(x) for x in open(out, encoding='utf-8')]
assert not [r for r in got if r.get('text')], got[:2]
open(m + '/STORED_OK', 'w').write('x')
st = kaggle_batch.main(req, out, vram=28, wait_s=20)
got = {r['id']: r for r in map(json.loads, open(out, encoding='utf-8')) if r.get('id', '').startswith('t')}
assert st['bad'] == 0 and st['left'] == 0 and len(got) == 30, st
assert got['t1']['text'] == 'नमस्ते 12' and got['t0']['text'] == 'Xin chào'   # ネパール語の数字は ASCII に
k = seen['kw']
assert k.get('load_format') == 'runai_streamer' and k['model_loader_extra_config']['memory_limit'] == 4 << 30
tm = json.load(open(d + '/times.json'))['times']                                # 段ごとの秒数が返事の隣に出る
assert tm['t_end'] >= tm['t_start'] and tm['load_s'] is not None and tm['translate_s'] is not None, tm
deep = d + '/deep/a/b/models/qwen32'; os.makedirs(deep); open(deep + '/config.json', 'w').write('{}'); open(deep + '/STORED_OK', 'w').write('x')
import engine_vllm
assert engine_vllm.stored('qwen32', d + '/deep/*/models/{id}') == deep           # つなぐ場所が 1 段深くても見つかる
assert k['tensor_parallel_size'] >= 1 and k['dtype'] == 'half' and k['enforce_eager'] is True and k['gpu_memory_utilization'] == 0.90 and k['model'] == m
assert seen['think'] is False
n = [0]
def tight(path, spec, gpus, step, fast=False):
    n[0] += 1
    if step['max_model_len'] > 512: raise RuntimeError('CUDA out of memory')
    return LLM(**step)
e = engine_offline.OfflineEngine({'qwen32': {}}, make=tight); e.download('qwen32', None); e.load('qwen32', None)
assert n[0] == 3 and e.step == 2 and e.fast                                               # 記憶が足りなければ 3 段目で載る
def never(path, spec, gpus, step, fast=False): raise RuntimeError('CUDA out of memory')
e = engine_offline.OfflineEngine({'qwen32': {}}, make=never); e.download('qwen32', None)
try: e.load('qwen32', None); raise AssertionError
except MemoryError: pass
def broken(path, spec, gpus, step, fast=False): n.append(1); raise RuntimeError('no kernel image for this GPU')
e = engine_offline.OfflineEngine({'qwen32': {}}, make=broken); e.download('qwen32', None)
try: e.load('qwen32', None); raise AssertionError
except RuntimeError: assert len(n) == 3 and not e.fast                                       # 記憶以外の失敗はやり直さない
w = d + '/w'; os.makedirs(w); open(w + '/a.safetensors', 'wb').write(b'x' * 300000); open(w + '/b.safetensors', 'wb').write(b'y' * 100001); open(w + '/c.txt', 'w').write('no')
info = {}; ts = engine_offline.warm(w, threads=4, chunk=65536, info=info)
for t in ts: t.join(10)
assert info['gb'] == round(400001 / 1e9, 2) and 'seconds' in info and engine_offline.warm(d + '/nai') == []   # 並べて先読みし、読んだ量と秒数を控える
print('offline: 17 件 OK')
