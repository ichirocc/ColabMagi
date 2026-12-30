"""まとめ訳（kaggle_batch.py + engine_offline.py）の机上検証。偽の vLLM を差し込む。本物の GPU も vLLM も使っていない。python3 bigtr/test_offline.py"""
import json, os, sys, tempfile, time, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
seen = {'sizes': [], 'max': []}
class Tok:
    def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        seen['think'] = enable_thinking; return 'CHAT:' + msg[0]['content']
    def encode(self, text): return list(text)                    # 偽の数え方: 1 字 = 1 トークン
class LLM:
    def __init__(self, **kw): seen['kw'] = kw
    def get_tokenizer(self): return Tok()
    def generate(self, prompts, sp, use_tqdm=False):
        seen['n'] = seen.get('n', 0) + len(prompts); seen['sizes'].append(len(prompts))
        assert isinstance(sp, list) and len(sp) == len(prompts)   # 文ごとに、訳の長さの上限を渡す
        seen['max'] += [x['max_tokens'] for x in sp]
        if any('こわれる' in p for p in prompts) and len(prompts) > 1: raise RuntimeError('batch failed')
        if any('だめな文' in p for p in prompts): raise RuntimeError('this one fails')
        o = lambda p: types.SimpleNamespace(outputs=[types.SimpleNamespace(text='नमस्ते १२' if 'Nepali' in p else 'Xin chào')])
        return [o(p) for p in prompts]
sys.modules['vllm'] = types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw)
import engine_offline, kaggle_batch
d = tempfile.mkdtemp(); m = d + '/models/qwen32'; os.makedirs(m)
open(m + '/config.json', 'w').write('{}')
os.environ['MAGI_STORE'] = d + '/models/{id}'; os.environ['MAGI_JOB'] = 'job-7'
req = d + '/in.jsonl'; out = d + '/out.jsonl'
def rows_of(texts):
    return [{'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': 'qwen32'}, 'by': 'user'}}] + \
           [{'path': '/translate', 'body': {'id': 't%d' % i, 'src': 'ja', 'tgt': 'ne' if i % 2 else 'vi', 'text': x}} for i, x in enumerate(texts)]
def put(texts): open(req, 'w', encoding='utf-8').write('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows_of(texts)))
def read(): return {r['id']: r for r in map(json.loads, open(out, encoding='utf-8')) if str(r.get('id', '')).startswith('t')}
put(['こんにちは %d' % i for i in range(100)])
st = kaggle_batch.main(req, out, vram=28, wait_s=20)                      # 印（STORED_OK）が無い置き場は使わない
assert not [r for r in read().values() if r.get('text')] and st['phase'] == 'error' and st['seconds'] < 5, st
open(m + '/STORED_OK', 'w').write('x')
seen['sizes'] = []
st = kaggle_batch.main(req, out, vram=28, wait_s=20)
got = read()
assert st['bad'] == 0 and st['left'] == 0 and len(got) == 100 and st['job'] == 'job-7', st
assert got['t1']['text'] == 'नमस्ते 12' and got['t0']['text'] == 'Xin chào'   # ネパール語の数字は ASCII に
assert max(seen['sizes']) > 8, seen['sizes']                                  # 会話用の 4 文ずつではなく、まとめて渡している
assert sum(seen['sizes']) == 101 and len(seen['sizes']) <= 6, seen['sizes']   # 100 文 + 自己試験の 1 文を、数回で
k = seen['kw']
assert k.get('safetensors_load_strategy') == 'prefetch' and 'load_format' not in k and st['loader'] == 'prefetch'   # 既定の読み方 = 先読み
tm = json.load(open(d + '/times.json'))                                         # 段ごとの秒数が返事の隣に出る
assert tm['times']['t_end'] >= tm['times']['t_start'] and tm['times']['load_s'] is not None and tm['times']['calls'] >= 2 and tm['job'] == 'job-7', tm
dg = json.load(open(d + '/diag.json'))                                          # 機械のようすも隣に出る（会話の文は入らない）
assert dg['job'] == 'job-7' and 'python' in dg and 'こんにちは' not in json.dumps(dg, ensure_ascii=False)
deep = d + '/deep/a/b/models/qwen32'; os.makedirs(deep); open(deep + '/config.json', 'w').write('{}'); open(deep + '/STORED_OK', 'w').write('x')
import engine_vllm
assert engine_vllm.stored('qwen32', d + '/deep/*/models/{id}') == deep           # つなぐ場所が 1 段深くても見つかる
assert k['tensor_parallel_size'] >= 1 and k['dtype'] == 'half' and k['enforce_eager'] is True and k['gpu_memory_utilization'] == 0.90 and k['model'] == m
assert k['disable_custom_all_reduce'] is True              # 2 枚の間のやり取りは標準の道（T4 の 2 枚で止まらないように）
assert seen['think'] is False and engine_offline.model_of(req) == 'qwen32' and engine_offline.model_of(d + '/nai') is None
# 長い文: 訳の長さの上限は文ごとに決まる。入らない長さの文だけ断り、ほかは訳す
seen['max'] = []
put(['短い文', 'あ' * 300, 'い' * 1200])
st = kaggle_batch.main(req, out, vram=28, wait_s=20); got = read()
assert got['t0'].get('text') and got['t1'].get('text') and got['t2'].get('error') == 'too_long', got
assert 400 in seen['max'] and [x for x in seen['max'] if 64 <= x < 400], seen['max']
# 1 文だけ失敗する: その文だけ断り、ほかは訳す。上限の時間まで待たない
put(['こんにちは', 'これは だめな文 です', 'こわれる まとめ', 'さようなら'])
t0 = time.time(); st = kaggle_batch.main(req, out, vram=28, wait_s=60); got = read()
assert got['t1'].get('error') == 'internal' and got['t0'].get('text') and got['t2'].get('text') and got['t3'].get('text'), got
assert time.time() - t0 < 10 and st['left'] == 0, st
# 訳す係が動かなくなった: 3 回続けて失敗したら「使えません」にして、残りを全部断って、すぐ終わる
class Dead(engine_offline.OfflineEngine):
    def translate_batch(self, items):
        if any('こんにちは' == i[2] for i in items): return ['नमस्ते']      # 自己試験は通る
        raise RuntimeError('engine dead')
put(['文 %d' % i for i in range(300)])
t0 = time.time(); st = kaggle_batch.main(req, out, engine=Dead({'qwen32': {}}), vram=28, wait_s=120, batch=16); got = read()
assert time.time() - t0 < 20 and st['phase'] == 'error' and st['left'] == 0, (st, time.time() - t0)
assert len(got) == 300 and not [r for r in got.values() if r.get('text')] and {r['error'] for r in got.values()} <= {'internal', 'not_ready'}, len(got)
# 載せ方
n = [0]
def tight(path, spec, gpus, step, loader='plain'):
    n[0] += 1
    if step['max_model_len'] > 512: raise RuntimeError('CUDA out of memory')
    return LLM(**step)
e = engine_offline.OfflineEngine({'qwen32': {}}, make=tight); e.download('qwen32', None); e.load('qwen32', None)
assert n[0] == 3 and e.step == 2 and e.fast and e.max_len == 512                          # 記憶が足りなければ 3 段目で載る
def never(path, spec, gpus, step, loader='plain'): raise RuntimeError('CUDA out of memory')
e = engine_offline.OfflineEngine({'qwen32': {}}, make=never); e.download('qwen32', None)
try: e.load('qwen32', None); raise AssertionError
except MemoryError: pass
def broken(path, spec, gpus, step, loader='plain'): n.append(loader); raise RuntimeError('no kernel image for this GPU')
e = engine_offline.OfflineEngine({'qwen32': {}}, make=broken); e.download('qwen32', None)
try: e.load('qwen32', None); raise AssertionError
except RuntimeError: assert n[-2:] == ['prefetch', 'plain'] and not e.fast                 # 選んだ読み方がだめなら、何も足さない読み方で 1 回だけやり直す
# 本物の vLLM 0.36 は、記憶不足でも「立ち上げに失敗」としか返さない（原因は別のプロセスが記録に書く）。記録の、その回に増えた分から見分ける
lg = d + '/batch_log.txt'; open(lg, 'wb').write(b'INFO start\n'); os.environ['MAGI_LOG'] = lg; n[0] = 0
def real_oom(path, spec, gpus, step, loader='plain'):
    n[0] += 1
    if step['max_model_len'] > 768:
        open(lg, 'ab').write(b'ValueError: ... (1.2 GiB KV cache is needed, which is larger than the available KV cache memory (0.7 GiB). ...\n')
        raise RuntimeError("Engine core initialization failed. See root cause above. Failed core proc(s): {'EngineCore_0': 1}")
    return LLM(**step)
e = engine_offline.OfflineEngine({'qwen32': {}}, make=real_oom); e.download('qwen32', None); e.load('qwen32', None)
assert n[0] == 2 and e.step == 1 and e.fast and e.max_len == 768, (n, e.step, e.loader)       # 段を下げて載る。読み方は替えない（記憶不足は読み方のせいではない）
loaders = []
def other(path, spec, gpus, step, loader='plain'):
    loaders.append((step['max_model_len'], loader)); raise RuntimeError("Engine core initialization failed. See root cause above. Failed core proc(s): {'EngineCore_0': 1}")
e = engine_offline.OfflineEngine({'qwen32': {}}, make=other); e.download('qwen32', None)   # 記録には前の回の記憶不足の文が残っているが、今回の分には無い
try: e.load('qwen32', None); raise AssertionError
except RuntimeError: assert loaders == [(1024, 'prefetch'), (1024, 'plain')], loaders          # 記憶不足でない失敗は、段を下げて何度も載せ直さない（GPU の時間を使わない）
assert engine_offline.memory_in_log(lg) and not engine_offline.memory_in_log(lg, os.path.getsize(lg)) and not engine_offline.memory_in_log(d + '/nai') and not engine_offline.memory_in_log(None)
open(lg, 'ab').write(b'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB\n'); assert engine_offline.memory_in_log(lg, os.path.getsize(lg) - 80)
del os.environ['MAGI_LOG']
os.environ['MAGI_LOADER'] = 'streamer'; e = engine_offline.OfflineEngine({'qwen32': {}}); e.download('qwen32', None); e.load('qwen32', None)
assert seen['kw']['load_format'] == 'runai_streamer' and seen['kw']['model_loader_extra_config']['memory_limit'] == 4 << 30
os.environ['MAGI_LOADER'] = 'nai'; assert engine_offline.OfflineEngine({'qwen32': {}}).loader == 'plain'; del os.environ['MAGI_LOADER']
w = d + '/w'; os.makedirs(w); open(w + '/a.safetensors', 'wb').write(b'x' * 300000); open(w + '/b.safetensors', 'wb').write(b'y' * 100001); open(w + '/c.txt', 'w').write('no')
info = {}; ts = engine_offline.warm(w, threads=4, chunk=65536, info=info)
for t in ts: t.join(10)
assert info['gb'] == round(400001 / 1e9, 2) and 'seconds' in info and engine_offline.warm(d + '/nai') == []   # 並べて先読みし、読んだ量と秒数を控える
import subprocess
r = subprocess.run([sys.executable, os.path.dirname(os.path.abspath(__file__)) + '/engine_offline.py', 'warm', req], capture_output=True, text=True, timeout=30)
assert r.returncode == 0, r.stderr                                                             # 別のプロセスでの先読みも動く
# 前の文（参考）と足す決まり（Colab の側と同じ形）: 訳の分が残るだけ新しい方から付ける。切れた訳は渡さない
from engine_vllm import RULES
class Cut(LLM):
    def generate(self, prompts, sp, use_tqdm=False):
        seen['prompts'] = list(prompts); seen['max'] = [x['max_tokens'] for x in sp]
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text='ठीक', finish_reason='length' if 'きれる' in p_ else 'stop')]) for p_ in prompts]
e = engine_offline.OfflineEngine({'qwen32': {'rules': ['no_add']}}, make=lambda *a: Cut()); e.download('qwen32', None); e.load('qwen32', None)
H = [{'src': 'ja', 'text': 'あ' * 150, 'tgt': 'ne', 'out': 'क' * 150}, {'src': 'ne', 'text': 'ख' * 20, 'tgt': 'ja', 'out': 'い' * 20}]
e.max_len = 4096
assert e.translate_batch([('ja', 'ne', 'はい', {'history': H}), ('ja', 'ne', 'きれる文', {}), ('ja', 'ne', 'いいえ', {'options': {'rules': []}})]) == ['ठीक', None, 'ठीक']
p0, p1, p2 = seen['prompts']
assert 'あ' * 150 in p0 and 'ख' * 20 in p0 and RULES['no_add'] in p0 and RULES['no_add'] in p1 and RULES['no_add'] not in p2 and 'Earlier lines' not in p1
e.max_len = len(p0) - 300 + 8 + 64                         # 前の文を全部付けると訳の分が残らないが、古い方（300 字）を外せば残る長さ
assert e.translate_batch([('ja', 'ne', 'はい', {'history': H})]) == ['ठीक']
assert 'あ' * 150 not in seen['prompts'][0] and 'ख' * 20 in seen['prompts'][0] and seen['max'][0] >= 64   # 古い方だけ外れ、新しい方は残る
print('offline: 38 件 OK')
