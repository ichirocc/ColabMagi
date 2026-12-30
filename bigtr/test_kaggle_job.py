"""アプリ → Kaggle の形（kaggle_job.py と kaggle_scripts/ のひな形）の机上検証。python3 bigtr/test_kaggle_job.py
作った本文を、手元で実際に走らせる: 試し（訳さない）と、偽のエンジン・偽のモデルをしまった置き場を使う本番の道（GPU も本物の vLLM も使っていない）。"""
import base64, json, os, re, shutil, subprocess, sys, tempfile, time
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import io
import kaggle_job, kaggle_env, kaggle_store, kaggle_dry

# 1) 送る本文の形
b = kaggle_job.push_body('someone', kaggle_job.sample_lines(), echo=True, job='a1')
assert b['isPrivate'] is True and b['kernelType'] == 'script' and 'machineShape' not in b and 'kernelDataSources' not in b and 'enableGpu' not in b   # 試しは GPU なし
g = kaggle_job.batch_body('someone', kaggle_job.sample_lines('qwen32'), 'qwen32', job='a2')
assert g['machineShape'] == 'NvidiaTeslaT4' and g['enableGpu'] is True and g['isPrivate'] is True
assert g['kernelDataSources'] == ['someone/magi-bigtr-engine', 'someone/magi-bigtr-model-qwen32'] and g['sessionTimeoutSeconds'] == 25 * 60
e, m, d = kaggle_job.engine_body('someone'), kaggle_job.model_body('someone', 'qwen32'), kaggle_job.dry_body('someone', 'read')
assert all('machineShape' not in x and 'enableGpu' not in x and x['isPrivate'] for x in (e, m, d))                 # 準備と下見は CPU だけ
assert e['slug'] == 'someone/magi-bigtr-engine' and m['slug'] == 'someone/magi-bigtr-model-qwen32' and d['kernelDataSources'] == ['someone/magi-bigtr-engine']
assert kaggle_job.push_body('someone', [], echo=True, no_run=True)['kernelExecutionType'] == 'QUICK_SAVE'
for x in (b, g, e, m, d):
    compile(x['text'], 'job', 'exec')
    rest = '\n'.join(ln for ln in x['text'].split('\n') if not ln.startswith('REQ_B64 = ')).lower()        # 用件の所を除いた本文に、鍵にあたる物が無い
    assert '@@' not in x['text'] and 'key' not in rest and 'token' not in rest and 'kgat' not in rest
for bad in (dict(job='a b'), dict(job='x' * 65), dict(ref='a;rm -rf /'), dict(ref='$(x)')):                            # 埋める値は決めた字だけ
    try: kaggle_job.script([], **bad); raise SystemExit('埋める値の確かめが抜けた')
    except AssertionError: pass
try: kaggle_job.model_body('someone', 'q"; import os'); raise SystemExit('モデルの id の確かめが抜けた')
except AssertionError: pass
assert kaggle_job.max_min_for(100) == 10 and kaggle_job.max_min_for(2000) == 58 and kaggle_job.max_min_for(10 ** 6) == 60
# 2) アプリ側の作り方（ひな形の @@…@@ を文字の置き換えで埋めるだけ）と同じ本文になる
tricky = ["'''\\ \"\"\" %s %d @@JOB@@", 'नेपाली 🙂', '{"path": "/translate"}']                # 引用符や絵文字が入っても本文がこわれない
tmpl = open(TOP + '/bigtr/kaggle_scripts/batch.py.tmpl', encoding='utf-8').read()
mine = tmpl
for k, v in (('REQ_B64', base64.b64encode('\n'.join(tricky).encode('utf-8')).decode()), ('ECHO', 'True'), ('REF', 'v1'), ('MAX_MIN', '12'), ('JOB', 'j-9'), ('ONLINE', 'False')):
    mine = mine.replace('@@%s@@' % k, v)
assert mine == kaggle_job.script(tricky, True, 'v1', 12, 'j-9')
ns = {}; exec(mine.split('LOCAL =')[0], ns); assert base64.b64decode(ns['REQ_B64']).decode('utf-8').split('\n') == tricky and ns['JOB'] == 'j-9'


def run(text, tmp, **env):
    out = tmp + '/out'; os.makedirs(out, exist_ok=True)
    r = subprocess.run([sys.executable, '-c', text], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, MAGI_LOCAL_SRC=TOP, MAGI_OUT=out, MAGI_TMP=tmp, **env))
    j = lambda n: json.load(open(out + '/' + n)) if os.path.exists(out + '/' + n) else None
    return r, out, j


# 3) 試し（訳さない）を手元で走らせる
tmp = tempfile.mkdtemp()
r, out, j = run(b['text'], tmp)
assert r.returncode == 0, r.stderr
st = json.loads(r.stdout.strip().split('\n')[-1]); assert st['bad'] == 0 and st['left'] == 0 and st['job'] == 'a1', r.stdout
got = {x['id']: x for x in map(json.loads, open(out + '/replies.jsonl', encoding='utf-8')) if x.get('id', '').startswith('s')}
assert len(got) == 4 and got['s0']['text'].startswith('試し（ja→ne）: 明日'), got
assert j('job.json')['stage'] == 'done' and j('job.json')['job'] == 'a1' and j('times.json')['job'] == 'a1' and j('diag.json')['echo'] is True
# 4) 本番の道: しまったエンジンが無ければ、入れ直さずにすぐ終わる（GPU の時間を準備に使わない）
tmp = tempfile.mkdtemp(); t0 = time.time()
r, out, j = run(g['text'], tmp, MAGI_ENGINE_STORE=tmp + '/nai/*/engine', MAGI_STORE=tmp + '/nai/{id}')
assert r.returncode == 0 and j('job.json')['stage'] == 'failed' and j('job.json')['why'] == 'engine' and j('engine.json')['why'] == 'no_store', (r.stdout, r.stderr)   # 普通に終える = 出力（失敗の理由）が必ず読める
assert not os.path.exists(out + '/replies.jsonl') and time.time() - t0 < 60 and j('diag0.json')['job'] == 'a2' and 'python' in j('diag0.json')   # 機械のようすは、エンジンより先に書いてある
os.makedirs(tmp + '/old/a/engine'); json.dump({'python': '2.7', 'form': 'tar', 'shards': 1}, open(tmp + '/old/a/engine/ENGINE_OK', 'w'))
r, out, j = run(g['text'], tmp, MAGI_ENGINE_STORE=tmp + '/old/*/engine', MAGI_STORE=tmp + '/nai/{id}')
assert j('engine.json')['why'] == 'python' and j('engine.json')['py_store'] == ['2.7'] and j('engine.json')['py_here'] == kaggle_env.PYV, j('engine.json')   # Python の版が違う置き場は、理由を分けて知らせる
# 5) 本番の道を、偽のエンジンと偽のモデルで最後まで通す（展開 → その置き場の Python で訳す → 返事 → 残ったプロセスを止める）
tmp = tempfile.mkdtemp(); site = tmp + '/site'; os.makedirs(site + '/vllm'); os.makedirs(site + '/torch')
open(site + '/vllm/__init__.py', 'w', encoding='utf-8').write('''
import types
__version__ = "0.0-fake"
class _Tok:
    def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True, enable_thinking=True): return "CHAT:" + msg[0]["content"]
    def encode(self, text): return list(text)[::4]
class LLM:
    def __init__(self, **kw): self.kw = kw
    def get_tokenizer(self): return _Tok()
    def generate(self, prompts, sp, use_tqdm=False):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="[fake %d] " % len(p) + ("ne" if "Nepali" in p else "x"))]) for p in prompts]
def SamplingParams(**kw): return kw
''')
open(site + '/torch/__init__.py', 'w').write('__version__ = "0.0-fake"\nclass cuda:\n    @staticmethod\n    def empty_cache(): pass\n')
os.makedirs(site + '/torch/lib'); open(site + '/torch/lib/libbig.so', 'wb').write(b'L' * (9 << 20))     # 大きな共有ライブラリ（保管場所に置いたまま使う分）
store = tmp + '/in/a/engine'
p = kaggle_env.pack(site, store, shards=2); assert p['ok'] and p['shards'] >= 1 and p['libs'] == 1, p
json.dump({'python': kaggle_env.PYV, 'form': 'tar', 'shards': p['shards'], 'zst': False, 'files': p['files'], 'pkgs': []}, open(store + '/ENGINE_OK', 'w'))
md = tmp + '/in/b/models/qwen32'; os.makedirs(md); open(md + '/config.json', 'w').write('{}'); open(md + '/STORED_OK', 'w').write('x'); open(md + '/w.safetensors', 'wb').write(b'w' * 70000)
lines = kaggle_job.sample_lines('qwen32', n=150)
r, out, j = run(kaggle_job.batch_body('someone', lines, 'qwen32', job='real-1', max_min=3)['text'], tmp,
                MAGI_ENGINE_STORE=tmp + '/in/*/engine', MAGI_STORE=tmp + '/in/*/models/{id}', MAGI_VRAM_GB='30', MAGI_ENV_GB='0.001')
assert r.returncode == 0, (r.stdout[-600:], r.stderr[-600:], open(out + '/batch_log.txt').read()[-900:] if os.path.exists(out + '/batch_log.txt') else '')
got = {x['id']: x for x in map(json.loads, open(out + '/replies.jsonl', encoding='utf-8')) if x.get('id', '').startswith('s')}
assert len(got) == 150 and all(v.get('text', '').startswith('[fake') for v in got.values()), len(got)
tm, eg, wm = j('times.json'), j('engine.json'), j('warm.json')
assert j('job.json') == dict(j('job.json'), stage='done', job='real-1') and tm['job'] == 'real-1' and tm['left'] == 0 and tm['times']['calls'] <= 6, tm
assert eg['ok'] and eg['how'] == 'stored' and wm['found'] is True and wm['gb'] == 0.0 and j('diag.json')['parts'].get('vllm') is None
assert eg['big_how'] == 'copy' and eg['libs'] == 1 and eg['copied'] == [1, 0.01] and eg['warm'] is None, eg      # 大きな部品は、並べて置き場へ写してある
assert eg['place'] == 'out' and j('job.json')['tidy_s'] >= 0 and not os.path.exists(out + '/.magi_env') and not os.path.exists(tmp + '/magi_env'), (eg, os.listdir(out))   # エンジンは出力の置き場の下に置き、終わったら消してある
assert sorted(os.listdir(out)) == sorted(x for x in os.listdir(out) if not x.startswith('.')), os.listdir(out)             # 出力に隠しフォルダが残らない
assert '明日の朝' not in open(out + '/batch_log.txt', encoding='utf-8', errors='replace').read()            # 記録に会話の文は出ない
assert '明日の朝' not in r.stdout and '明日の朝' not in json.dumps([tm, eg, wm, j('diag.json'), j('job.json')], ensure_ascii=False)
import kaggle_batch
SM = """7f00-7f10 r-xp 00000000 00:2f 12   /kaggle/input/x/engine/big/0003-libcublas.so.13
Size:               2048 kB
Rss:                1024 kB
7f10-7f20 r--p 00100000 00:2f 12   /kaggle/input/x/engine/big/0003-libcublas.so.13
Rss:                 512 kB
7f20-7f30 r-xp 00000000 00:2f 13   /tmp/magi_env/lib/python3.13/site-packages/vllm/small.so
Rss:                 100 kB
7f30-7f40 r-xp 00000000 00:2f 14   /kaggle/input/x/engine/big/0000-libtorch_cuda.so
Rss:                4096 kB
7f40-7f50 rw-p 00000000 00:00 0
Rss:                 900 kB
7f50-7f60 r-xp 00000000 00:2f 15   /kaggle/working/.magi_env/lib/python3.13/site-packages/torch/lib/libtorch_cpu.so
Rss:                2048 kB
"""
big_or_not = lambda path: 1000 if 'small' in path else 9 << 20
assert kaggle_batch.libs_used(SM, size_of=big_or_not) == {'libcublas.so.13': 1.5, 'libtorch_cpu.so': 2.0, 'libtorch_cuda.so': 4.0}   # 使われた大きな部品だけを名前で数える（写した物も、つないだままの物も。通し番号は外す）
assert kaggle_batch.libs_used('') == {} and kaggle_batch.libs_used(SM) == {}                          # 手元に無いファイルは数えない
assert 'libbig.so' not in tm['libs_used'] and all(isinstance(v, float) for v in tm['libs_used'].values()), tm['libs_used']   # 偽のエンジンは大きな部品を読み込まない
tc = tempfile.mkdtemp(); os.makedirs(tc + '/c/k1'); open(tc + '/c/k1/a.so', 'wb').write(b'x' * 3000); os.makedirs(tc + '/v/startup_plan'); open(tc + '/v/startup_plan/p.json', 'w').write('{}')
keep = {k: os.environ.get(k) for k in ('TRITON_CACHE_DIR', 'VLLM_CACHE_ROOT')}; os.environ.update(TRITON_CACHE_DIR=tc + '/c', VLLM_CACHE_ROOT=tc + '/v')
c = kaggle_batch.caches(tc); assert c['roots']['triton'] == [1, 0.0] and c['roots']['vllm'] == [1, 0.0] and c['saved'] and c['top']['triton'] == [['k1/a.so', 3]], c   # 作り置きは置き場ごとに数えて、出力へ写す
import tarfile
assert sorted(m.name for m in tarfile.open(tc + '/caches.tar') if m.isfile()) == ['triton/k1/a.so', 'vllm/startup_plan/p.json']
assert 'saved' not in kaggle_batch.caches(tc, limit_mb=0.001); os.environ.update(TRITON_CACHE_DIR=tc + '/nai', VLLM_CACHE_ROOT=tc + '/nai')
assert kaggle_batch.caches(tc)['roots']['triton'] == [0, 0.0]
for k, v in keep.items():
    os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
assert 'roots' in tm['caches'] and j('times.json')['caches'] == tm['caches']
# 5b) 確かめ用の 2 度目（again）: 同じ機械でもう 1 度立ち上げて訳し、again/ に残す。アプリの埋め方（@@…@@ だけ）では付かない
ta = kaggle_job.batch_body('someone', lines[:9], 'qwen32', job='real-2', max_min=6, again=True)['text']
assert ta.count('\nAGAIN = 1 ') == 1 and '\nAGAIN = 0 ' in kaggle_job.batch_body('someone', lines[:9], 'qwen32', job='real-2', max_min=6)['text']
r2, out2, j2 = run(ta, tmp, MAGI_ENGINE_STORE=tmp + '/in/*/engine', MAGI_STORE=tmp + '/in/*/models/{id}', MAGI_VRAM_GB='30', MAGI_ENV_GB='0.001')
assert r2.returncode == 0 and j2('job.json')['stage'] == 'done' and j2('job.json')['again'] == 'done', (r2.stdout[-600:], r2.stderr[-600:])
assert j2('engine.json')['place'] == 'out' and not os.path.exists(out2 + '/.magi_env')                               # 2 度目が終わるまで置いておき、そのあと消す
assert j2('again/times.json')['job'] == 'real-2' and j2('again/times.json')['left'] == 0 and os.path.getsize(out2 + '/again/replies.jsonl') > 0
r3, out3, j3 = run(kaggle_job.batch_body('someone', lines[:9], 'qwen32', job='real-3', max_min=3, again=True)['text'], tempfile.mkdtemp(),
                   MAGI_ENGINE_STORE=tmp + '/in/*/engine', MAGI_STORE=tmp + '/in/*/models/{id}', MAGI_VRAM_GB='30')
assert j3('job.json')['stage'] == 'done' and 'again' not in j3('job.json') and not os.path.exists(out3 + '/again')        # 残り時間が少なければ 2 度目はしない
# 5c) 出力の置き場の空きが足りなければ /tmp の側に置く。途中で失敗しても、止められても、出力の置き場に置いた物は残さない
t4 = tempfile.mkdtemp()
r4, out4, j4 = run(kaggle_job.batch_body('someone', lines[:9], 'qwen32', job='real-4', max_min=3)['text'], t4,
                   MAGI_ENGINE_STORE=tmp + '/in/*/engine', MAGI_STORE=tmp + '/in/*/models/{id}', MAGI_VRAM_GB='30', MAGI_ENV_GB='99999999')
assert j4('job.json')['stage'] == 'done' and j4('engine.json')['place'] == 'tmp' and os.path.isdir(t4 + '/magi_env') and not os.path.exists(out4 + '/.magi_env'), j4('engine.json')
t5 = tempfile.mkdtemp()
r5, out5, j5 = run(kaggle_job.batch_body('someone', lines[:9], 'qwen32', job='real-5', max_min=3)['text'], t5,
                   MAGI_ENGINE_STORE=tmp + '/in/*/engine', MAGI_STORE=t5 + '/nai/{id}', MAGI_VRAM_GB='30', MAGI_ENV_GB='0.001')
assert r5.returncode == 0 and j5('job.json')['stage'] in ('done', 'failed') and j5('engine.json')['place'] == 'out' and not os.path.exists(out5 + '/.magi_env'), (j5('job.json'), r5.stderr[-300:])   # モデルが無くて訳せない回でも消える
t6 = tempfile.mkdtemp(); os.makedirs(t6 + '/out')
slow = kaggle_job.batch_body('someone', lines[:9], 'qwen32', job='real-6', max_min=3)['text'].replace('\nmark("batch")\n', '\nmark("batch")\nprint("READY", flush=True)\ntime.sleep(60)\n')
assert 'time.sleep(60)' in slow
pp = subprocess.Popen([sys.executable, '-c', slow], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                      env=dict(os.environ, MAGI_LOCAL_SRC=TOP, MAGI_OUT=t6 + '/out', MAGI_TMP=t6, MAGI_ENGINE_STORE=tmp + '/in/*/engine', MAGI_STORE=tmp + '/in/*/models/{id}', MAGI_ENV_GB='0.001'))
while True:
    ln = pp.stdout.readline()
    if not ln or 'READY' in ln:
        break
assert os.path.isdir(t6 + '/out/.magi_env')                                                           # 動いている間は置いてある
pp.terminate(); pp.wait(timeout=60)
assert not os.path.exists(t6 + '/out/.magi_env') and json.load(open(t6 + '/out/job.json'))['stage'] == 'batch', os.listdir(t6 + '/out')   # 止められたときも消してから終わる
# 6) 下見（読む速さ、つなぐ時間、最初の読み込み）も、偽の置き場で通る
dr = kaggle_dry.main(tmp + '/dry.json', mode='read', job='d1', pattern=tmp + '/in/*/engine')
assert dr['ok'] and dr['found'] and len(dr['shards']) >= 1 and dr['read1']['threads'] == 1 and 'mb_s' in dr['read_rest'], dr
site2 = tmp + '/env2/lib/python' + kaggle_env.PYV + '/site-packages'
dr = kaggle_dry.main(tmp + '/dry2.json', mode='install', job='d2', pattern=tmp + '/in/*/engine', env=tmp + '/env2')
assert dr['ok'] and dr['install']['how'] == 'stored' and dr['install']['big_how'] == 'copy' and dr['install']['copied'] == [1, 0.01], dr   # 本番と同じ道 = 大きな部品は並べて写す
assert dr['import1']['rc'] == 0 and dr['import1']['v'][0] == '0.0-fake' and 'names' in dr['import1'] and dr['import1']['exit_s'] >= 0 and 'names' not in dr['import2'], dr
assert not os.path.islink(site2 + '/torch/lib/libbig.so') and 'touched1' not in dr and 'Cached' in dr['mem_installed'] and dr['libs'] == [1, 0.01], dr
ln = kaggle_dry.main(tmp + '/dry2a.json', mode='install-link', job='d2a', pattern=tmp + '/in/*/engine', env=tmp + '/env2')
assert ln['ok'] and ln['install']['big_how'] == 'link' and ln['install']['warm']['full'] and (ln['touched1'] is None or ln['touched1']['of_gb'] == 0.01), ln
lz = kaggle_dry.main(tmp + '/dry2b.json', mode='install-lazy', job='d2b', pattern=tmp + '/in/*/engine', env=tmp + '/env2')
assert lz['ok'] and lz['install']['warm'] is None and lz['install']['big_how'] == 'link' and os.path.islink(site2 + '/torch/lib/libbig.so'), lz
keep = kaggle_dry.LAZY; kaggle_dry.LAZY = 'libbig'                                                    # 立ち上げで使わない物は写さない（リンクだけ）
nd = kaggle_dry.main(tmp + '/dry2c.json', mode='install-need', job='d2c', pattern=tmp + '/in/*/engine', env=tmp + '/env2'); kaggle_dry.LAZY = keep
assert nd['ok'] and nd['install']['big_how'] == 'copy' and nd['install']['lazy'] == 1 and nd['install']['copied'] == [0, 0.0] and os.path.islink(site2 + '/torch/lib/libbig.so'), nd
wk = kaggle_dry.main(tmp + '/dry2w.json', mode='install-work', job='d2w', pattern=tmp + '/in/*/engine', env=tmp + '/env2', work=tmp + '/out/.magi_env')
assert wk['ok'] and wk['cleaned'] and not os.path.exists(tmp + '/out/.magi_env') and json.load(open(tmp + '/dry2w.json'))['cleaned'], wk   # 出力の置き場の下に置いた物は、終わったら残さない
rx = kaggle_dry.main(tmp + '/dry2d.json', mode='readx-4', job='d2d', pattern=tmp + '/in/*/engine')
assert rx['ok'] and rx['readx']['threads'] == 4 and rx['readx']['gb'] == 0.01 and 0 <= rx['readx']['cpu'] <= 100, rx     # tar と大きな部品の両方を読む
assert kaggle_dry.resident(store + '/big/0000-libbig.so') in (None, 9 << 20) and kaggle_dry.resident(tmp + '/nai') is None
sy = kaggle_dry.main(tmp + '/dry2e.json', mode='sys', job='d2e', tune={'mb': 32, 'places': (tmp, tmp + '/in'), 'step': 16})
assert sy['ok'] and sy['sys']['write'][0]['ok'] and len(sy['sys']['write'][0]['marks']) == 2 and len(sy['sys']['write_both']['mb_s']) == 2 and 'cap_eff' in sy['sys'], sy
assert not os.path.exists(tmp + '/magi_w.bin') and 'someone' not in json.dumps(sy) and kaggle_dry.can_exec(tmp) is True and kaggle_dry.can_exec(tmp + '/nai') is False
dk = kaggle_dry.main(tmp + '/dry2f.json', mode='disk', job='d2f', tune={'mb': 32, 'step': 16, 'places': (tmp, tmp + '/nai'), 'settle_s': 0})
assert dk['ok'] and dk['disk']['write'][tmp]['ok'] and dk['disk']['write'][tmp]['mb'] == 32 and 'fs' in dk['disk']['place'][tmp] and tmp + '/nai' not in dk['disk']['place'], dk
assert kaggle_dry.write_speed(tmp, 64, 16, limit_s=1e-9)['mb'] == 16 and 'gb' in kaggle_dry.place(tmp) and kaggle_dry.place('/proc')['fs'] == 'proc'      # 時間の上限で止まる
pl = kaggle_dry.main(tmp + '/dry2h.json', mode='places', job='d2h', tune={'mb': 32, 'step': 16, 'limit_s': 5, 'settle_s': 0, 'need_gb': 0.001, 'most': 1,
                                                                        'extra': (tmp, tmp + '/nai'), 'known': ()})
rows = {x['at']: x for x in pl['places']['rows']}
assert pl['ok'] and rows[tmp]['w'] is True and rows[tmp]['x'] is True and tmp + '/nai' not in rows and '/' in rows and len(pl['places']['write']) == 1, pl   # 書ける置き場を全部ならべ、まだ測っていない装置だけ書く速さを測る
assert all(x['at'].count('/') <= 2 or x['at'] == tmp for x in pl['places']['rows']) and not os.path.exists(tmp + '/magi_w.bin') and not os.path.exists(tmp + '/.magi_exec')   # 深い所の名前（保管場所の名前）は出さない
os.makedirs(tmp + '/side'); os.makedirs(tmp + '/out6')                                                # 出力の置き場と同じ装置の上の、別の置き場
bs = kaggle_dry.main(tmp + '/dry2i.json', mode='beside', job='d2i', tune={'out': tmp + '/out6', 'cands': (tmp + '/nai', tmp + '/side')})['beside']
assert bs['pick'] == tmp + '/side' and bs['marks'] == [tmp + '/side'] and os.path.exists(tmp + '/side/magi_mark.txt') and os.path.exists(tmp + '/out6/.magi_keep/magi_mark.txt'), bs
assert bs['dirs'][tmp + '/nai'] == {'err': 'FileNotFoundError'} and bs['dirs'][tmp + '/side']['same_dev'] is True and not [k for k in bs['env'] if 'KEY' in k or 'TOKEN' in k], bs
ib = kaggle_dry.main(tmp + '/dry2j.json', mode='install-beside', job='d2j', pattern=tmp + '/in/*/engine', work=tmp + '/out6/.magi_env', tune={'cands': (tmp + '/side',)})
assert ib['ok'] and ib['beside'] == tmp + '/side' and os.path.isdir(tmp + '/side/.magi_env') and 'cleaned' not in ib and not os.path.exists(tmp + '/out6/.magi_env'), ib   # 別の置き場に置き、消さずに終わる
assert ib['beside_had'] is False and ib['free_gb'] > 0, ib
ib2 = kaggle_dry.main(tmp + '/dry2l.json', mode='install-beside', job='d2l', pattern=tmp + '/in/*/engine', work=tmp + '/out6/.magi_env', tune={'cands': (tmp + '/side',)})
assert ib2['ok'] and ib2['beside_had'] is True, ib2                                                    # 前の回の物が残っていれば、そう書く（入れ直す）
nb = kaggle_dry.main(tmp + '/dry2k.json', mode='install-beside', job='d2k', pattern=tmp + '/in/*/engine', work=tmp + '/out6/.magi_env', tune={'cands': (tmp + '/nai',)})
assert nb['ok'] is False and nb['beside'] is None and 'install' not in nb                              # 別の置き場が無ければ、何も置かない
r6, out6, j6 = run(kaggle_job.dry_body('someone', 'image', job='d9')['text'], tempfile.mkdtemp())
assert r6.returncode == 0 and j6('dry.json')['job'] == 'd9' and j6('dry.json')['at_end'] >= j6('dry.json')['at_start'] >= 0, (r6.stderr[-300:], j6('dry.json'))   # 下見の本文は、終わりの時刻も書く
ch = kaggle_dry.main(tmp + '/dry2g.json', mode='cache', job='d2g', pattern=tmp + '/in/*/engine', tune={'span': 2.0, 'ticks': (0.2, 1.0), 'n': 4, 'lo': 1})
cs = ch['cache']['subjects']
assert ch['ok'] and list(cs) == ['cdll'] and cs['cdll']['name'] == 'libbig.so' and 'err' in cs['cdll']['kid'] and 'res_end' in cs['cdll'] and ch['cache']['mem'], ch   # 偽の部品は読み込めない、と正しく残る
pr = json.loads(subprocess.run([sys.executable, '-c', kaggle_dry.PROBE, store + '/big/0000-libbig.so', 'dl', str(time.time()), '0,0.1', '3'], capture_output=True, text=True).stdout)
assert pr['how'] == 'dl' and len(pr['ticks']) == 2 and pr['ticks'][0][1] >= 0 and 'open_ms' in pr, pr                 # 映してさわる道具は、手元のファイルで通る
assert kaggle_dry.main(tmp + '/dry3.json', pattern=tmp + '/nai/*/engine')['found'] is False
# 下見（元からある部品の一覧、通信の速さ）: 数字と設定だけを返す。通信は偽の相手で確かめる
im = kaggle_dry.main(tmp + '/dry4.json', mode='image', job='d4')
assert im['ok'] and 'pkgs' in im['image'] and 'tools' in im['image'] and 'df' in im['image'] and json.load(open(tmp + '/dry4.json'))['job'] == 'd4'


class FakeRes:
    def __init__(self, b):
        self.b = io.BytesIO(b)

    def read(self, n=-1):
        return self.b.read(n)


def fake_open(url, headers):
    if '/api/models/' in url:
        return FakeRes(json.dumps([{'path': 'config.json', 'size': 9}, {'path': 'model-1.safetensors', 'lfs': {'size': 5 << 20}}]).encode())
    assert url.endswith('/resolve/main/model-1.safetensors') and 'Qwen' in url, url
    a, b = [int(x) for x in headers['Range'][6:].split('-')]
    return FakeRes(b'x' * (b - a + 1))


nt = kaggle_dry.net('qwen32', conns=(2, 3), each=1 << 20, opener=fake_open)
assert nt['ok'] and [x['conns'] for x in nt['runs']] == [2, 3] and all(x['full'] for x in nt['runs']), nt
assert kaggle_dry.net('nai-model')['why'] == 'unknown'
bo = kaggle_dry.main(tmp + '/dry6.json', mode='both-qwen32', job='d6', pattern=tmp + '/in/*/engine', opener=fake_open, tune={'each': 1 << 18})
assert bo['ok'] and bo['readx']['gb'] == 0.01 and [x['conns'] for x in bo['net']['runs']] == [16, 16] and 0 <= bo['cpu'] <= 100, bo
bz = kaggle_dry.main(tmp + '/dry7.json', mode='install-busy-qwen32', job='d7', pattern=tmp + '/in/*/engine', env=tmp + '/env2', opener=fake_open, tune={'each': 1 << 18})
assert bz['ok'] and bz['import1']['rc'] == 0 and len(bz['net']['runs']) == 3 and bz['install']['big_how'] == 'copy', bz
nd = kaggle_dry.main(tmp + '/dry5.json', mode='net-qwen32', job='d5', opener=lambda u, h: (_ for _ in ()).throw(OSError('down')))
assert nd['ok'] is False and nd['net']['why'] == 'OSError'                      # つながらなくても、落ちずに結果を書く
# 7) モデルをしまう段（偽の取り込み）
calls = []
def fake(repo, dst):
    calls.append(repo); os.makedirs(dst, exist_ok=True); open(dst + '/config.json', 'w').write('{}'); os.makedirs(dst + '/.cache'); open(dst + '/a.safetensors', 'wb').write(b'x' * 1000)
s = kaggle_store.store_model('qwen32', tmp + '/models', fetch=fake)
assert s['ok'] and s['files'] == 3 and os.path.exists(tmp + '/models/qwen32/STORED_OK') and not os.path.exists(tmp + '/models/qwen32/.cache') and len(calls) == 1
assert kaggle_store.store_model('nai', tmp + '/models', fetch=fake)['why'] == 'unknown' and len(calls) == 1       # 一覧に無い id は落とさない
def full(repo, dst): raise OSError(28, 'No space left on device')
s = kaggle_store.store_model('plamo31', tmp + '/models', fetch=full, nap=0)
assert s['why'] == 'fetch' and not os.path.exists(tmp + '/models/plamo31/STORED_OK')                                 # 途中で切れたら印を付けない
n = [0]
def flaky(repo, dst):
    n[0] += 1
    if n[0] < 3: raise OSError('切れた')
    fake(repo, dst)
assert kaggle_store.store_model('qwen14', tmp + '/models', fetch=flaky, nap=0)['ok'] and n[0] == 3                   # 2 回切れても 3 回目でしまう
r, out, j = run(kaggle_job.model_body('someone', 'nai-model')['text'], tempfile.mkdtemp())
assert r.returncode != 0 and j('store.json')['why'] == 'unknown'
# アプリの試験用の見本は、いまのひな形から作った物と同じ（ひな形だけ変えて見本を作り直し忘れたら、ここで落ちる）
fx = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kaggle_fixtures.json'), encoding='utf-8'))
assert fx == json.loads(json.dumps(kaggle_job.fixtures(), ensure_ascii=False)), 'python3 bigtr/kaggle_job.py fixtures > bigtr/kaggle_fixtures.json'
by = {c['name']: c for c in fx['cases']}
assert sorted(by) == ['batch', 'echo', 'engine', 'model'] and not [c for c in fx['cases'] if '@@' in c['body']['text']]
assert by['batch']['body']['kernelDataSources'] == ['someone/magi-bigtr-engine', 'someone/magi-bigtr-model-demo-model-1'] and by['batch']['body']['enableGpu'] is True
assert 'enableGpu' not in by['echo']['body'] and 'kernelDataSources' not in by['echo']['body'] and by['engine']['body']['sessionTimeoutSeconds'] == 2700
# 前後を比べる用件: 番号は重ならず、同じ文の「そのまま」と「決まり付き・前の文付き」がそろい、前の文は仲立ちが削らずに通す形と量
import proto
from engine_vllm import RULES as engine_vllm_rules
ab = [json.loads(x) for x in kaggle_job.ab_lines('qwen32')]
tr = [x['body'] for x in ab[1:]]
ids = [b['id'] for b in tr]
assert ab[0]['body']['cmd'] == 'prepare' and len(ids) == len(set(ids)) == 87 and all(x['path'] == '/translate' for x in ab[1:])
for b in tr:
    base = [x for x in tr if x['id'] == b['id'].split('-')[0] + '-b'][0]
    assert (b['src'], b['tgt'], b['text']) == (base['src'], base['tgt'], base['text']) and 'history' not in base and 'options' not in base, b['id']
    assert ('history' in b) == b['id'].endswith(('-h', '-ha')) and (b.get('options') or {}).get('rules', []) == {'a': ['no_add'], 'y': ['no_you'], 'ha': ['no_add']}.get(b['id'].split('-')[1], []), b['id']
    assert proto.clean_history(b.get('history')) == (b.get('history') or []) and len(b['text']) <= 60, b['id']
assert max(len(b.get('history') or []) for b in tr) == 3 and all(set(r) <= set(engine_vllm_rules) for b in tr for r in [(b.get('options') or {}).get('rules', [])])
# PLaMo の添え物の前後を比べる用件: 番号は重ならず、同じ文の「そのまま」がそろい、番号の末尾と添え物が合う。添え物は毎回はっきり書く（一覧の値に左右されない）
op = [json.loads(x) for x in kaggle_job.option_lines('plamo8')]
tr = [x['body'] for x in op[1:]]
ids = [b['id'] for b in tr]
assert op[0]['body']['args'] == {'model': 'plamo8'} and len(ids) == len(set(ids)) == 291
for b in tr:
    form, o = b['id'].split('-')[1], b['options']
    base = [x for x in tr if x['id'] == b['id'].split('-')[0] + '-b'][0]
    assert (b['src'], b['tgt'], b['text']) == (base['src'], base['tgt'], base['text']) and 'history' not in base, b['id']
    assert set(o) == {'context', 'style'} and bool(o['context']) == ('c' in form) and bool(o['style']) == ('p' in form) and ('history' in b) == ('h' in form), b['id']
    assert not o['style'] or b['tgt'] == 'ja'
import engine_vllm
# 言葉の手がかりの前後を比べる用件: 同じ文が「無し」「つき」の順に並び、番号はふつうの確かめと重ならない。手がかりはサーバーが受け取る形と数に収まる
hint = [json.loads(x)['body'] for x in kaggle_job.hint_lines()]
probe = {json.loads(x)['body'].get('id') for x in kaggle_job.probe_lines('plamo8')}
assert len(hint) == 96 and len({b['id'] for b in hint}) == 96 and not probe & {b['id'] for b in hint}
for b, g in zip(hint[::2], hint[1::2]):
    assert b['id'][:-2] == g['id'][:-2] and b['id'][-2:] + g['id'][-2:] == '-b-g' and 'glossary' not in b and dict(b, id=0) == {k: v for k, v in dict(g, id=0).items() if k != 'glossary'}, b
    assert engine_vllm.pairs(g['glossary']) == [tuple(x) for x in g['glossary']] and 1 <= len(g['glossary']) <= 50, g
# 短いふだんの文: 番号はほかの用件と重ならない。手がかりはサーバーが受け取る形
lang = [json.loads(x)['body'] for x in kaggle_job.lang_lines()]
assert len(lang) == len({b['id'] for b in lang}) == 13 and not (probe | {b['id'] for b in hint}) & {b['id'] for b in lang}
for b in lang:
    assert b['src'] != b['tgt'] and b['text'] and engine_vllm.pairs(b.get('glossary') or []) == [tuple(x) for x in b.get('glossary') or []], b
# アプリが使ってよい版の表（app_refs.json）: 一覧にあるモデルだけ。版はコミットの 40 文字。つなぐ保管物は、本番の本文が付ける物と同じ
refs = json.load(open(TOP + '/bigtr/app_refs.json', encoding='utf-8'))
listed = {m['id'] for m in json.load(open(TOP + '/bigtr/models.json', encoding='utf-8'))['models']}
assert refs['v'] == 1 and refs['models'] and set(refs['models']) <= listed, refs
for i, x in refs['models'].items():
    assert re.fullmatch(r'[0-9a-f]{40}', x['ref']) and x['checked'] and x['note'], i
    b = kaggle_job.batch_body('someone', kaggle_job.sample_lines(), i, ref=x['ref'])
    assert b['kernelDataSources'] == ['someone/' + s for s in x['stores']] and x['ref'] in b['text'], i
print('kaggle_job: 161 件 OK')
