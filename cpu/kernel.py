"""Kaggle の CPU のノートブック（非公開・時間の枠なし）で、ほかの担当の仕事を回す。GPU の枠は使わない。

cpu/RUN.json の jobs の 1 つを、ノートブックのフォルダにする:
  python cpu/kernel.py build <名前> <出力フォルダ> [<入力のフォルダ>]
  python cpu/kernel.py names        … 動かす仕事の名前（GitHub の matrix 用）
  python cpu/kernel.py need <名前>  … 入力ファイルが要る仕事なら 1

仕事の形（kind）:
  translate … 自作の文を、アプリと同じ形（Q4_K_M・本番の追加学習・アプリのプロンプト）で訳す（tools/phone_gap_cpu.py gen の draw）
              sha = phone_gap_cpu.py のあるコミット、input = draw_sources.jsonl の形のファイル名、part = 使う part
  cmd       … sha のコードの中で cmd を動かす（pip = 先に入れる物、出力は $OUT へ）

公開リポジトリなので、入力の文は置かない: Actions が実行ごとに作る鍵で暗号化して渡し（cpu/in/<実行ID>.<名前>.bin）、
ノートブック（非公開）の中に埋め込む。出力は受け取る担当の公開鍵（key = cpu/keys/ の PEM）で暗号化し、
status.json（終了コード・分・ファイル名と大きさ）だけを平文で出す。暗号の形式は tools/drop_decrypt.py と同じ。
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = 'https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/resolve/7de4409f84a9d70e3a5e87b81e84883d49f77b58/plamo-3-translate-0.8b-Q4_K_M.gguf'
ZERO = 'flores=0 care_ref=0 field_reg=0 weak=0 glossary=0 fresh=0 blind=0'

TRANSLATE = r'''
pip install -q numpy
CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON" pip install -q --no-binary llama-cpp-python "llama-cpp-python==0.3.38"
curl -fsSL --retry 5 -o /tmp/q4km.gguf "__GGUF__"
P=$(find /kaggle/input -name store.pack | head -1)
mkdir -p /tmp/w /tmp/work
tar -xf "$P" -C /tmp/w --exclude='pending_promotion/*' --wildcards '*personal_lora.gguf'
L=$(find /tmp/w -name personal_lora.gguf | head -1)
sha256sum "$L" | cut -c1-16 > "$OUT/lora_sha256.txt"
cp pipeline/reboot_v2_rules.json /tmp/work/
cp "$IN/__INPUT__" /tmp/work/draw_sources.jsonl
python tools/phone_gap_cpu.py gen /tmp/work /tmp/q4km.gguf "$L" app /tmp/pred.jsonl __ZERO__ draw=10000000 part=__PART__
python - <<'PY'
import json, os, sys
sys.path.insert(0, 'pipeline')
import reboot_v2_pipeline as P
ps = P._app_preprocess_fn((P._load_rules_cfg('/tmp/work').get('stat_eval') or {}).get('blind_promotion_gate') or {})
rows = [r for r in map(json.loads, open('/tmp/work/draw_sources.jsonl', encoding='utf-8')) if r.get('part') == '__PART__']
pred = {json.loads(l)['id']: json.loads(l)['pred'] for l in open('/tmp/pred.jsonl', encoding='utf-8')}
with open(os.environ['OUT'] + '/translated.jsonl', 'w', encoding='utf-8') as f:
    for i, r in enumerate(rows):
        f.write(json.dumps({'pair': r.get('pair'), 'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'],
                            'model_input': ps(r['src_lang'], r['source']), 'gloss': r.get('gloss'), 'pred': pred.get(f'draw:{i}')}, ensure_ascii=False) + '\n')
PY
'''

ENTRY = r'''
import base64, gzip, io, json, os, subprocess, tarfile, time
SPEC = __SPEC__
FILES = __FILES__
t0 = time.time()
for d in ('/tmp/in', '/tmp/out'):
    os.makedirs(d, exist_ok=True)
for n, b in FILES.items():
    open('/tmp/in/' + n, 'wb').write(gzip.decompress(base64.b64decode(b)))
st = {'name': SPEC['name'], 'stamp': SPEC.get('stamp', ''), 'exit': -1}
try:
    subprocess.run('git init -q /tmp/code && cd /tmp/code && git fetch -q --depth 1 https://github.com/ichirocc/ColabMagi %s && git checkout -q FETCH_HEAD' % SPEC['sha'], shell=True, check=True)
    with open('/tmp/job.log', 'w') as lg:
        st['exit'] = subprocess.run(['timeout', str(int(SPEC['max_min'] * 60)), 'bash', '-eo', 'pipefail', '-c', SPEC['script']], cwd='/tmp/code',
                                    stdout=lg, stderr=subprocess.STDOUT, env={**os.environ, 'IN': '/tmp/in', 'OUT': '/tmp/out'}).returncode
except Exception as e:
    st['error'] = type(e).__name__
st['minutes'] = round((time.time() - t0) / 60, 1)
st['files'] = {os.path.relpath(os.path.join(a, f), '/tmp/out'): os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk('/tmp/out') for f in fs}
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w:gz') as t:
    t.add('/tmp/out', arcname='out')
    if os.path.exists('/tmp/job.log'):
        t.add('/tmp/job.log', arcname='job.log')
try:
    from cryptography.hazmat.primitives import hashes, serialization
except ImportError:
    subprocess.run('pip install -q cryptography', shell=True, check=True)
    from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
pub = serialization.load_pem_public_key(SPEC['pub'].encode())
key, nonce = AESGCM.generate_key(256), os.urandom(12)
wrapped = pub.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
open('/kaggle/working/out.bin', 'wb').write(len(wrapped).to_bytes(2, 'big') + wrapped + nonce + AESGCM(key).encrypt(nonce, buf.getvalue(), b'magi-drop'))
json.dump(st, open('/kaggle/working/status.json', 'w'))
print(json.dumps(st))
'''


def run_doc() -> dict:
    return json.load(open(os.path.join(HERE, 'RUN.json'), encoding='utf-8'))


def jobs() -> list:
    r = run_doc()
    return [j for j in r['jobs'] if not r.get('only') or j['name'] in r['only']]


def script(j: dict) -> str:
    if j['kind'] == 'translate':
        return TRANSLATE.replace('__GGUF__', GGUF).replace('__INPUT__', j['input']).replace('__ZERO__', ZERO).replace('__PART__', j['part'])
    assert j['kind'] == 'cmd', j['kind']
    return (f"pip install -q {j['pip']}\n" if j.get('pip') else '') + j['cmd'] + '\n'


def limit_s(j: dict) -> int:
    """Kaggle 側に渡す打ち切りの秒数。仕事の上限に、コードを取る・出力を包む分の 40 分を足す（Kaggle の上限 12 時間の内側）。"""
    return int(min(j.get('max_min', 660) + 40, 715) * 60)


def slug(name: str) -> str:
    return 'magi-cpu-' + name


def build(name: str, kdir: str, indir: str | None) -> None:
    j = next(x for x in jobs() if x['name'] == name)
    files = {}
    if j.get('input'):
        assert indir, '入力のフォルダが要ります'
        files[j['input']] = base64.b64encode(gzip.compress(open(os.path.join(indir, j['input']), 'rb').read())).decode()
    spec = {'name': name, 'stamp': os.environ.get('CPU_STAMP', ''), 'sha': j['sha'], 'script': script(j), 'max_min': j.get('max_min', 660),
            'pub': open(os.path.join(HERE, 'keys', j['key']), encoding='utf-8').read()}
    code = ENTRY.replace('__SPEC__', repr(spec)).replace('__FILES__', repr(files))
    compile(code, 'entry.py', 'exec')
    u = os.environ['KAGGLE_USERNAME']
    os.makedirs(kdir, exist_ok=True)
    open(os.path.join(kdir, 'entry.py'), 'w', encoding='utf-8').write(code)
    json.dump({'id': f'{u}/{slug(name)}', 'title': slug(name), 'code_file': 'entry.py', 'language': 'python', 'kernel_type': 'script',
               'is_private': True, 'enable_gpu': False, 'enable_internet': True,
               'dataset_sources': [f'{u}/magi-store'] if j['kind'] == 'translate' else list(j.get('datasets', [])), 'competition_sources': [], 'kernel_sources': [],
               'model_sources': []}, open(os.path.join(kdir, 'kernel-metadata.json'), 'w'))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'names':
        print(json.dumps({'include': [{'name': j['name']} for j in jobs()]}))
    elif c == 'need':
        print(int(bool(next(x for x in jobs() if x['name'] == sys.argv[2]).get('input'))))
    elif c == 'limit':
        print(limit_s(next(x for x in jobs() if x['name'] == sys.argv[2])))
    elif c == 'action':
        print(run_doc().get('action', 'run'))
    else:
        build(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
