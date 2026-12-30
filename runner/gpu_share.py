"""Kaggle の GPU の 1 セッション（T4×2）に、GPU 1 枚で足りる学習を何本か同居させる（タイムシェアリング）。

  python runner/gpu_share.py build OUT --job NAME=DIR [--job NAME=DIR ...] [--slug magi-gpu-share]

DIR は各担当の今の作り方（例 python asr/vi_train.py kernel DIR、python -m asr.overlap.kernels gpu DIR）で作った kernel の
フォルダ（entry.py と kernel-metadata.json）。それらを 1 つの kernel にまとめる。中身は変えない:
  - 各学習は CUDA_VISIBLE_DEVICES で GPU を 1 枚だけ見る。空いた GPU に、並べた順で次の学習を入れる（3 本目以降は待つ）。
  - pip の入れ物は学習ごとに分ける（venv --system-site-packages。NeMo の入れる torch と k2 などがぶつからない）。
  - 出力は /kaggle/working/<NAME>/ に分ける（entry.py の '/kaggle/working' をそこへ置き換える）。記録は <NAME>/job.log。
  - 5 分未満で抜けた学習は share.json に short: true（GPU を空けたまま終わった印）。抜けた GPU には並べた次の学習が入るので、
    予備の学習は --job を 3 本目以降に並べておけばよい。
  - 片方が落ちても、もう片方は止めない。全部の終わり方は /kaggle/working/share.json。
  - データセット・kernel の入力は全部の学習の分をつなぐ。
Kaggle の週の GPU の枠はセッションの時間で減るので、1 枚ずつの学習を 2 本同居させると、同じ枠で 2 本進む。
GPU 2 枚を DDP で使う学習は載せない（台帳の決まり、12-28）。
"""
from __future__ import annotations

import argparse
import json
import os

RUNNER = r'''
import json, os, subprocess, sys, threading, time
ROOT = os.environ.get('SHARE_ROOT', '/kaggle')
JOBS = __JOBS__
GPUS = __GPUS__
STAMP = __STAMP__  # この回の印。見張りが前の回の share.json と取りちがえないように、始めに書く
os.makedirs(f'{ROOT}/working', exist_ok=True)
open(f'{ROOT}/working/share_stamp.txt', 'w').write(STAMP)
t0, res, lock = time.time(), {}, threading.Lock()
free = list(range(GPUS))
todo = list(JOBS)
spares, spare_used = list(__SPARES__), 0  # 予備: 並べた学習が 5 分未満で抜けて GPU が空いたときだけ入れる


def one(job, gpu):
    name, out = job['name'], f"{ROOT}/working/{job['name']}"
    os.makedirs(out, exist_ok=True)
    env_dir = f"{ROOT}/tmp/venv_{name}"
    began, rc, err = time.time(), None, ''
    with open(f'{out}/job.log', 'w', encoding='utf-8') as log:
        try:
            os.makedirs(f'{ROOT}/tmp', exist_ok=True)
            mk = [sys.executable, '-m', 'venv', '--system-site-packages', env_dir]
            if subprocess.run(mk, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
                # ensurepip の無い Python（Kaggle）では pip 抜きで作り、pip は venv の python -m pip へ向ける
                subprocess.run(mk[:-1] + ['--clear', '--without-pip', env_dir], check=True, stdout=log, stderr=subprocess.STDOUT)
                for exe in ('pip', 'pip3'):
                    with open(f'{env_dir}/bin/{exe}', 'w') as f:
                        f.write(f'#!/bin/sh\nexec {env_dir}/bin/python -m pip "$@"\n')
                    os.chmod(f'{env_dir}/bin/{exe}', 0o755)
            code = f'{ROOT}/tmp/entry_{name}.py'
            with open(code, 'w', encoding='utf-8') as f:
                f.write(job['code'].replace('/kaggle/working', out))
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PATH': f'{env_dir}/bin:' + os.environ.get('PATH', ''),
                   'VIRTUAL_ENV': env_dir, 'TMPDIR': f'{ROOT}/tmp/t_{name}', 'PYTHONUNBUFFERED': '1'}
            os.makedirs(env['TMPDIR'], exist_ok=True)
            p = subprocess.Popen([f'{env_dir}/bin/python', '-u', code], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            for ln in p.stdout:
                log.write(ln)
                log.flush()
                print(f'[{name}] {ln}', end='', flush=True)
            rc = p.wait()
        except Exception as e:  # noqa: BLE001  片方が落ちても、もう片方は止めない
            log.write(f'gpu_share: {type(e).__name__}: {e}\n')
            print(f'[{name}] gpu_share: {type(e).__name__}: {e}', flush=True)
            rc, err = -1, f'{type(e).__name__}: {str(e)[:300]}'
    with lock:
        res[name] = {'exit': rc, 'gpu': gpu, 'start_h': round((began - t0) / 3600, 3), 'hours': round((time.time() - began) / 3600, 3),
                     **({'short': True} if time.time() - began < 300 else {}), **({'error': err} if err else {})}
        json.dump(res, open(f'{ROOT}/working/share.json', 'w'), indent=1)
        free.append(gpu)
    print(f'===== {name} 終わり（GPU {gpu}、終了コード {rc}、{res[name]["hours"]} 時間）', flush=True)


threads = []
def spare_due():
    return spares and sum(1 for v in res.values() if v.get('short')) > spare_used


while todo or any(t.is_alive() for t in threads) or spare_due():
    with lock:
        while todo and free:
            job, gpu = todo.pop(0), free.pop(0)
            print(f'===== {job["name"]} を GPU {gpu} で始めます', flush=True)
            t = threading.Thread(target=one, args=(job, gpu), daemon=False)
            t.start()
            threads.append(t)
        while free and spare_due():
            job, gpu = spares.pop(0), free.pop(0)
            spare_used += 1
            print(f'===== 予備 {job["name"]} を GPU {gpu} で始めます', flush=True)
            t = threading.Thread(target=one, args=(job, gpu), daemon=False)
            t.start()
            threads.append(t)
    time.sleep(5)
for job in spares:
    res[job['name']] = {'exit': None, 'skipped': True}
json.dump(res, open(f'{ROOT}/working/share.json', 'w'), indent=1)
print('share', json.dumps(res, ensure_ascii=False), flush=True)
'''


def merge_meta(metas: list[dict], slug: str, user: str) -> dict:
    """全部の学習の入力をつなぐ。GPU と T4 の指定、ネットは 1 つでも要れば入れる。"""
    out = {'id': f'{user}/{slug}', 'title': slug, 'code_file': 'entry.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
           'enable_gpu': True, 'enable_internet': any(m.get('enable_internet') for m in metas), 'machine_shape': 'NvidiaTeslaT4'}
    for k in ('dataset_sources', 'kernel_sources', 'competition_sources', 'model_sources'):
        out[k] = list(dict.fromkeys(x for m in metas for x in m.get(k) or []))
    return out


def build(out: str, jobs: list[tuple[str, str]], slug: str = 'magi-gpu-share', gpus: int = 2, spares: list[tuple[str, str]] = ()) -> dict:
    names = [n for n, _ in list(jobs) + list(spares)]
    assert len(set(names)) == len(names) and all(n.replace('-', '').replace('_', '').isalnum() for n in names), '名前は英数字・-・_ で、重ならないこと'
    js, metas = [], []
    for name, d in list(jobs) + list(spares):
        meta = json.load(open(os.path.join(d, 'kernel-metadata.json'), encoding='utf-8'))
        code = open(os.path.join(d, meta.get('code_file', 'entry.py')), encoding='utf-8').read()
        if meta.get('kernel_type', 'script') != 'script':
            raise SystemExit(f'{name}: ノートブック形式の kernel はまだ載せられません（script のみ）')
        js.append({'name': name, 'code': code})
        metas.append(meta)
    user = metas[0]['id'].split('/')[0]
    m = merge_meta(metas, slug, user)
    code = RUNNER.replace('__JOBS__', repr(js[:len(jobs)])).replace('__SPARES__', repr(js[len(jobs):])).replace('__GPUS__', repr(gpus)).replace('__STAMP__', repr(os.environ.get('SHARE_STAMP', '')))
    compile(code, 'entry.py', 'exec')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'entry.py'), 'w', encoding='utf-8') as f:
        f.write(code)
    with open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(m, f, indent=1)
    return m


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('out')
    b.add_argument('--job', action='append', required=True, help='NAME=DIR（並べた順に空いた GPU へ）')
    b.add_argument('--spare', action='append', default=[], help='NAME=DIR（--job が 5 分未満で抜けて GPU が空いたときだけ入れる）')
    b.add_argument('--slug', default='magi-gpu-share')
    a = ap.parse_args(argv)
    m = build(a.out, [tuple(j.split('=', 1)) for j in a.job], a.slug, spares=[tuple(j.split('=', 1)) for j in a.spare])
    print(json.dumps(m, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
