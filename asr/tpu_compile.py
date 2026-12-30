"""PLaMo（TPU 向けに書き直した形）を Pixel 10 の TPU（Tensor G5）向けに前もってコンパイルする（Colab の CPU 機）。

  python asr/tpu_compile.py run --max-hours 1     # asr/colab_cell.py が条件の program を見て呼ぶ

コンパイラ（Google Tensor SDK ベータ、非公開）は、ご本人の非公開の置き場 magi-private-drop の tensor-sdk から取る（runner/private_drop.py）。
コンパイルするモデル（本人用の学習を混ぜた重み、非公開）は、非公開のデータセット SRC_SLUG から取る。
できたもの（G5 向けの .tflite と報告）は、非公開のデータセット OUT_SLUG へ置く。記録（ログ）には、層の数・TPU に載った割合・時間・大きさだけを書き、
重みもコンパイラの中身も書かない。
"""
from __future__ import annotations

import argparse
import filecmp
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC_SLUG = os.environ.get('TPU_SRC_SLUG', 'magi-tpu-src')
OUT_SLUG = os.environ.get('TPU_OUT_SLUG', 'magi-tpu-compiled')
WORK = '/content/tpu_io'
LITERT = '2.4.1'      # Google の手順書（SDK v2.3、2026-12-03）と同じ版
MODELS = os.environ.get('TPU_MODELS', 'tiny2/model_quantized.tflite,w8/model_quantized.tflite,url/encoder_speedtest_random.tflite').split(',')
FLAGS = json.loads(os.environ.get('TPU_FLAGS', '{"google_tensor_enable_large_model_support": "true"}'))
FLAGS_BY = json.loads(os.environ.get('TPU_FLAGS_BY', '{}'))   # e.g. {"cut/": {}}: other flags for the models whose name starts so (small pieces crash with the large-model flag)
# The compiler's flags (ai-edge-litert 2.4.1, apply_plugin_main --helpfull): google_tensor_sharding_intensity = minimal | moderate | extensive | maximum,
# google_tensor_truncation_type = auto | bfloat16 | half | no_truncation, google_tensor_int64_to_int32, google_tensor_enable_large_model_support,
# google_tensor_op_filters_proto = OpFilters as proto text, e.g. filter_behavior: MATCHES_NOT_RUN_ON_TPU filters { op_name_pattern: ".*name.*" }
# (a regular expression on the name of an operator's output tensor; given here as text, written to a file for the compiler)
DROP = tuple(filter(None, os.environ.get('TPU_DROP_OUT', '').split(',')))   # e.g. cut/
NEEDS = json.loads(os.environ.get('TPU_NEEDS', '{}'))     # {"big": "small"}: big is compiled only when small (earlier in the list) compiled
UNLESS = json.loads(os.environ.get('TPU_UNLESS', '{}'))   # {"other form": ["first form"]}: not compiled when one of the listed ones compiled
BISECT = os.environ.get('TPU_BISECT', '')   # <model>=lo-hi[;<model>=lo-hi]: operators [0, lo) compile and [0, hi) do not: find the shortest piece that does not (skipped by UNLESS["bisect"])


def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sh(*a: str, timeout: int = 3600) -> str:
    r = subprocess.run(a, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f'{a[0]} {a[1] if len(a) > 1 else ""}: {(r.stdout + r.stderr)[-400:]}')
    return r.stdout


def user() -> str:
    u = os.environ.get('KAGGLE_USERNAME')
    if not u:
        raise SystemExit('KAGGLE_USERNAME がありません')
    return u


def fetch_models(dst: str) -> None:
    """非公開のデータセットから、分けて置いた model を元に戻して sha256 を確かめる。"""
    import zipfile
    try:
        sh('kaggle', 'datasets', 'download', f'{user()}/{SRC_SLUG}', '-p', dst, '--unzip', '-o', '-q', timeout=3600)
    except RuntimeError as e:   # a fresh big dataset answers 404 for the whole set for a long time; its files come one by one at once
        log('まとめては取れない（', str(e)[-60:].replace('\n', ' '), '）。1 件ずつ取る')
        listed = sh('kaggle', 'datasets', 'files', f'{user()}/{SRC_SLUG}', '--page-size', '200', '--csv', timeout=600)
        one = f'{dst}/.one'
        for name in [n for n in (l.split(',')[0] for l in listed.splitlines()) if re.fullmatch(r'[\w./-]+', n) and n != 'name']:   # the name column; not the header or a notice
            shutil.rmtree(one, ignore_errors=True)   # each file through a place of its own: the tool keeps or drops the folder, and zips big files
            os.makedirs(one)
            sh('kaggle', 'datasets', 'download', f'{user()}/{SRC_SLUG}', '-f', name, '-p', one, '-o', '-q', timeout=3600)
            got = [p for p in glob.glob(f'{one}/**/*', recursive=True) if os.path.isfile(p)]
            if len(got) == 1 and got[0].endswith('.zip') and not name.endswith('.zip'):
                with zipfile.ZipFile(got[0]) as zf:
                    zf.extractall(one)
                os.remove(got[0])
                got = [p for p in glob.glob(f'{one}/**/*', recursive=True) if os.path.isfile(p)]
            if len(got) != 1:
                raise RuntimeError(f'{name}: {len(got)} files arrived')
            os.makedirs(os.path.dirname(f'{dst}/{name}'), exist_ok=True)
            shutil.move(got[0], f'{dst}/{name}')
        shutil.rmtree(one, ignore_errors=True)
    for z in glob.glob(f'{dst}/*.zip'):   # --dir-mode zip: w8/ and tiny2/ arrive as w8.zip and tiny2.zip
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z[:-4] if not any(n.startswith(os.path.basename(z[:-4]) + '/') for n in zf.namelist()) else dst)
        os.remove(z)
    for d in sorted({os.path.dirname(p) for p in glob.glob(f'{dst}/**/*.part*', recursive=True)}):
        for base in sorted({p.rsplit('.part', 1)[0] for p in glob.glob(f'{d}/*.part*')}):
            with open(base, 'wb') as out:
                for part in sorted(glob.glob(base + '.part*')):
                    with open(part, 'rb') as f:
                        shutil.copyfileobj(f, out)
                    os.remove(part)
    for s in glob.glob(f'{dst}/**/SHA256SUMS', recursive=True):
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=os.path.dirname(s), check=True)
    log('モデル:', ', '.join(f'{os.path.relpath(p, dst)} {os.path.getsize(p) >> 20} MB' for p in glob.glob(f'{dst}/**/*.tflite', recursive=True)))


def install(tar: str) -> None:
    os.environ['GOOGLE_TENSOR_SDK_BETA'] = tar
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'tensorflow', 'ai-edge-litert'], check=False)
    sh(sys.executable, '-m', 'pip', 'install', '-q', '--force-reinstall', '--no-cache-dir', f'ai-edge-litert-sdk-google-tensor=={LITERT}')
    sh(sys.executable, '-m', 'pip', 'install', '-q', f'ai-edge-litert=={LITERT}')
    log('コンパイラを入れました（版', LITERT, '）')


def compile_one(src: str, out_dir: str, flags: dict) -> dict:
    code = f'''
import json, sys, time
from ai_edge_litert.aot import aot_compile as aot
from ai_edge_litert.aot.core import aot_types as t
from ai_edge_litert.aot.vendors.google_tensor import target as gt
cfg = t.CompilationConfig(gt.Target(gt.SocModel.TENSOR_G5), **json.loads(sys.argv[3]))
t0 = time.time()
r = aot.aot_compile(sys.argv[1], output_dir=sys.argv[2], config=cfg, keep_going=True)
print('REPORT_BEGIN'); print(r.compilation_report()); print('REPORT_END')
r.export(sys.argv[2], model_name=sys.argv[4])
print('SECONDS', round(time.time() - t0))
'''
    os.makedirs(out_dir, exist_ok=True)
    keep = flags.get('google_tensor_op_filters_proto', '')
    if keep and not keep.startswith('/'):   # given as text (proto text of OpFilters): the compiler takes a file
        with open(f'{out_dir}/op_filters.textproto', 'w', encoding='utf-8') as f:
            f.write(keep + '\n')
        flags = {**flags, 'google_tensor_op_filters_proto': f'{out_dir}/op_filters.textproto'}
    r = subprocess.run([sys.executable, '-c', code, src, out_dir, json.dumps(flags), os.path.basename(src)[:-len('.tflite')]], capture_output=True, text=True, timeout=3 * 3600)
    text = r.stdout + r.stderr
    with open(f'{out_dir}/compile_log.txt', 'w', encoding='utf-8') as f:
        f.write(text)
    rep = text.split('REPORT_BEGIN', 1)[-1].split('REPORT_END', 1)[0] if 'REPORT_BEGIN' in text else ''
    for e in re.findall(r'See (/tmp/\S+?\.error)', rep):   # the compiler's own reason for a failure
        try:
            rep += '\n--- ' + e + '\n' + (lambda t: '\n'.join(l for l in t.replace('\\n', '\n').splitlines() if re.search(r'error|fail|abort|check|unsupport|fatal|not support|invalid|exception|terminate|signal|\] (E|F) ', l, re.I) and not re.match(r'^\s*[0-9a-f]+-[0-9a-f]+ ', l))[:6000])(open(e, encoding='utf-8', errors='replace').read())
        except OSError:
            pass
    outs = {os.path.basename(p): os.path.getsize(p) >> 20 for p in glob.glob(f'{out_dir}/**/*.tflite', recursive=True)}
    jsons = glob.glob(f'{out_dir}/**/*.json', recursive=True)
    return {'rc': r.returncode, 'report': rep.strip()[:9000], 'outputs_mb': outs, 'json': [os.path.basename(j) for j in jsons],
            'tail': '' if r.returncode == 0 else text[-1500:]}


def compiled(s: dict | None) -> bool:
    return bool(s) and s['rc'] == 0 and bool(s['outputs_mb']) and 'COMPILATION FAILURES' not in s['report']


def bisect(spec: str, out: str, until: float) -> dict:
    """The shortest run of operators that does not compile: first the earliest end e at which [0, e) fails, then the latest
    start s at which [s, e) still fails. Every piece is cut (asr/tpu_cut.py) and compiled with no flags; only reports stay.
    lo and hi are where to begin: [0, hi) must fail; if [0, lo) fails too, the search starts from the first operator."""
    src, span = spec.split('=')
    lo, hi = (int(x) for x in span.split('-'))
    seen: dict[tuple[int, int], bool] = {}

    def fails(a: int, b: int) -> bool:
        if (a, b) not in seen:
            if time.time() > until:
                raise TimeoutError
            name = f'b{a}_{b}'
            sh(sys.executable, f'{HERE}/tpu_cut.py', f'{WORK}/src/{src}', f'{WORK}/src/cut', f'{name}:{a}-{b}', timeout=900)
            piece = f'{WORK}/src/cut/{name}.tflite'
            t0, mb = time.time(), os.path.getsize(piece) / 2 ** 20
            s = compile_one(piece, f'{out}/bisect/{name}', {})
            made = max(s['outputs_mb'].values(), default=0)
            for p in glob.glob(f'{out}/bisect/{name}/**/*.tflite', recursive=True) + [piece]:
                os.remove(p)
            seen[(a, b)] = not compiled(s)
            log(f'切り分け [{a}, {b}) {b - a} 個 {mb:.1f} MB:', f'落ちた（{time.time() - t0:.0f} 秒）' if seen[(a, b)] else f'通った（{made} MB、{time.time() - t0:.0f} 秒）')
        return seen[(a, b)]

    r: dict = {'model': src}
    try:
        if not fails(0, hi):
            r['error'] = f'[0, {hi}) compiles'
            return r
        if fails(0, lo):   # not as given: search from the first operator
            r['note'], lo = f'[0, {lo}) does not compile either', 0
        while hi - lo > 1:   # [0, lo) compiles, [0, hi) does not
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if fails(0, mid) else (mid, hi)
        r['end'] = e = hi
        a, b = 0, e - 1   # [a, e) does not compile, [b, e) does
        if fails(b, e):
            r['start'] = b   # the last operator alone does not compile
        else:
            while b - a > 1:
                mid = (a + b) // 2
                a, b = (mid, b) if fails(mid, e) else (a, mid)
            r['start'] = a
        r['ops'] = sh(sys.executable, f'{HERE}/tpu_cut.py', f'{WORK}/src/{src}', '--list', str(r['start']), str(min(r['start'] + 3, e))) \
            + '...\n' + sh(sys.executable, f'{HERE}/tpu_cut.py', f'{WORK}/src/{src}', '--list', str(max(e - 3, r['start'])), str(e))
    except TimeoutError:
        r['error'] = f'out of time: the prefix search stood at {lo}-{hi}' if 'end' not in r else f'out of time: the end is {r["end"]}, the start search stood at {a}-{b}'
    except (RuntimeError, subprocess.TimeoutExpired) as x:
        r['error'] = str(x)[-400:]
    r['tried'] = {f'{a}-{b}': 'fails' if v else 'compiles' for (a, b), v in seen.items()}
    return r


def save(out: str) -> None:
    json.dump({'title': OUT_SLUG, 'id': f'{user()}/{OUT_SLUG}', 'licenses': [{'name': 'other'}]}, open(f'{out}/dataset-metadata.json', 'w'))
    try:
        sh('kaggle', 'datasets', 'version', '-p', out, '-m', 'G5 compile', '-r', 'zip', '-q', timeout=3600)
    except RuntimeError:
        sh('kaggle', 'datasets', 'create', '-p', out, '-r', 'zip', '-q', timeout=3600)   # create は、何も付けなければ非公開
    log('できたものを非公開のデータセット', OUT_SLUG, 'に置きました')


def run(max_hours: float) -> int:
    log('▶️ G5 向けコンパイル')
    began = time.time()
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(f'{WORK}/src')
    tar = f'{WORK}/litert_plugin_compiler.tar.gz'
    for i in range(12):   # the user may still be dropping the tar: wait up to ~30 min
        if subprocess.run([sys.executable, f'{ROOT}/runner/private_drop.py', 'get', 'tensor-sdk', tar]).returncode == 0 and os.path.exists(tar):
            break
        log('tensor-sdk がまだ無い、2.5 分待つ')
        time.sleep(150)
    else:
        raise SystemExit('tensor-sdk が届かない')
    install(tar)
    if SRC_SLUG:   # empty = PLaMo not needed this time
        fetch_models(f'{WORK}/src')
    for slug in filter(None, os.environ.get('TPU_EXTRA', '').split(',')):   # other private datasets (e.g. magi-tpu-speaker), saved as <slug>/<file>
        sh('kaggle', 'datasets', 'download', f'{user()}/{slug}', '-p', f'{WORK}/src/{slug}', '--unzip', '-o', '-q', timeout=1800)
    for url in filter(None, os.environ.get('TPU_URLS', '').split(',')):   # public models (e.g. PP-OCRv5 tflite), saved as url/<name>
        os.makedirs(f'{WORK}/src/url', exist_ok=True)
        sh('curl', '-sSfL', '-o', f'{WORK}/src/url/{url.rsplit("/", 1)[-1]}', url, timeout=900)
    for spec in filter(None, os.environ.get('TPU_PATCHES', '').split(';')):   # <model>=name:way+way,name:way: the model written another way, saved as patch/<name>.tflite (asr/tpu_patch.py)
        src, patches = spec.split('=')
        os.makedirs(f'{WORK}/src/patch', exist_ok=True)
        for one in patches.split(','):
            name, ways = one.split(':')
            log(name, sh(sys.executable, f'{HERE}/tpu_patch.py', f'{WORK}/src/{src}', f'{WORK}/src/patch/{name}.tflite', *ways.split('+'), timeout=900).split())
    for spec in filter(None, os.environ.get('TPU_CUTS', '').split(';')):   # <model>=name:a-b,name:a-b: pieces of a model that fails, saved as cut/<name>.tflite (asr/tpu_cut.py)
        src, cuts = spec.split('=')
        log(sh(sys.executable, f'{HERE}/tpu_cut.py', f'{WORK}/src/{src}', f'{WORK}/src/cut', *cuts.split(','), timeout=900).strip())
    if any(m.startswith('repo/') for m in MODELS):   # small public models kept in this repo (e.g. asr/tpu_bisect), saved as repo/<path>
        shutil.copytree(ROOT, f'{WORK}/src/repo', ignore=shutil.ignore_patterns('.git'), dirs_exist_ok=True)
    out = f'{WORK}/out'
    summary = {}
    for m in MODELS:
        src = f'{WORK}/src/{m}'
        if not os.path.exists(src):
            log('無い:', m)
            continue
        if (m in NEEDS and not compiled(summary.get(NEEDS[m]))) or any(compiled(summary.get(x)) for x in UNLESS.get(m, [])):
            log('とばす:', m)
            continue
        log('コンパイル:', m)
        s = compile_one(src, f'{out}/{m[:-len(".tflite")]}', next((v for k, v in FLAGS_BY.items() if m.startswith(k)), FLAGS))
        made = glob.glob(f'{out}/{m[:-len(".tflite")]}/**/*.tflite', recursive=True)
        for p in made:   # pieces compiled only to learn whether they compile: the report is kept, the files are not
            twin = p[:-len('_apply_plugin.tflite')] + '.tflite'   # the compiler leaves the same bytes under two names
            if m.startswith(DROP) or (p.endswith('_apply_plugin.tflite') and twin in made and filecmp.cmp(p, twin, shallow=False)):
                os.remove(p)
        summary[m] = s
        log(json.dumps(s, ensure_ascii=False, indent=1))
    if BISECT and not any(compiled(summary.get(x)) for x in UNLESS.get('bisect', [])):
        found = []
        for spec in BISECT.split(';'):
            found.append(bisect(spec, out, began + max_hours * 3600 - 600))
            log('切り分けの結果:', json.dumps(found[-1], ensure_ascii=False, indent=1))
        json.dump(found, open(f'{out}/bisect.json', 'w'), ensure_ascii=False, indent=1)
    json.dump(summary, open(f'{out}/summary.json', 'w'), ensure_ascii=False, indent=1)
    save(out)
    open('/content/asr_saved', 'w').close() if os.path.isdir('/content') else None   # colab_cell: saved, do not run again
    return 0 if summary and all(v['rc'] == 0 for v in summary.values()) else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run'])
    p.add_argument('--max-hours', type=float, default=1.0)
    a = p.parse_args()
    sys.exit(run(a.max_hours))
