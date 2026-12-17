"""Kaggle の無料 GPU（T4）でセル3〜5を動かす。GitHub Actions から使う。

Kaggle ノートブックにはトークンを一切渡さない（CLI から push したノートブックでは Kaggle Secrets が読めないことがあるため）。
  - 入力: private データセット magi-store をノートブックに添付（読み取り専用でマウントされる）
  - コード: public の ColabMagi を指定コミットで clone
  - 出力: result.tar / result.json を /kaggle/working に残し、Actions が回収して magi-store の新バージョンにする

  kernel  : Kaggle ノートブック（private, GPU T4, インターネットON）のフォルダを作る
  collect : Kaggle の出力を magi-store に書き戻す（ゲート合格時は承認待ちへ）

必要な環境変数: KAGGLE_API_TOKEN, KAGGLE_USERNAME
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402

KERNEL_SLUG = 'magi-reboot-v1-gpu'
REPO_URL = 'https://github.com/ichirocc/ColabMagi.git'

ENTRY = r'''# 自動生成（runner/kaggle_gpu.py）。Kaggle 上で実行される。
import glob, json, os, subprocess, sys, tarfile
STAGES = __STAGES__
SHA = __SHA__
W = '/tmp/magi'
os.makedirs(f'{W}/work', exist_ok=True)
pack = glob.glob('/kaggle/input/**/store.pack', recursive=True)
assert pack, 'store.pack が見つかりません（magi-store が添付されていない）'
with tarfile.open(pack[0]) as t:
    t.extractall(f'{W}/work')  # mtime も復元
subprocess.check_call(['git', 'clone', '-q', __REPO__, f'{W}/code'])
subprocess.check_call(['git', '-C', f'{W}/code', 'checkout', '-q', SHA])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                       'transformers>=4.56', 'peft', 'accelerate', 'datasets', 'sentencepiece', 'gguf', 'safetensors'])
sys.path.insert(0, f'{W}/code/runner')
import store
res_json = '/kaggle/working/result.json'
rc = 1
try:
    os.environ['PYTHONUNBUFFERED'] = '1'  # loss などの print をすぐログに出す（無いと数時間何も出ない）
    rc = subprocess.call([sys.executable, '-u', f'{W}/code/runner/run_stage.py', '--no-sync', '--stage', STAGES,
                          '--code-dir', f'{W}/code/pipeline', '--work-dir', f'{W}/work',
                          '--out-dir', f'{W}/out', '--extract-dir', f'{W}/data', '--result-json', res_json])
finally:
    # 途中で失敗しても、終わったステージの成果物は持ち帰る
    with tarfile.open('/kaggle/working/result.tar', 'w') as t:
        for rel, p in store._walk(f'{W}/work'):
            if store._match(rel, store.PUSH_PATTERNS + store.PROMOTION_PATTERNS):
                t.add(p, arcname=rel)
    r = json.load(open(res_json)) if os.path.exists(res_json) else {'stages': STAGES, 'done': [], 'promoted': False}
    r['returncode'] = rc
    r['sha'] = SHA
    json.dump(r, open(res_json, 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(r, ensure_ascii=False))
sys.exit(rc)
'''


def kernel(kdir: str, stages: str, sha: str) -> None:
    os.makedirs(kdir, exist_ok=True)
    with open(os.path.join(kdir, 'entry.py'), 'w', encoding='utf-8') as f:
        f.write(ENTRY.replace('__STAGES__', repr(stages)).replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)))
    user = store._dataset().split('/')[0]
    meta = {
        'id': f'{user}/{KERNEL_SLUG}', 'title': KERNEL_SLUG, 'code_file': 'entry.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': True, 'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [store._dataset()], 'competition_sources': [],
        'kernel_sources': [], 'model_sources': [],
    }
    with open(os.path.join(kdir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)


def collect(outdir: str, work: str, allow_promote: bool) -> int:
    res = json.load(open(os.path.join(outdir, 'result.json'), encoding='utf-8'))
    print('Kaggle の結果:', res)
    done = res.get('done', [])
    if not done:
        print('❌ 完了したステージがありません。magi-store は変更しません')
        return 1
    store.pull(work)
    with tarfile.open(os.path.join(outdir, 'result.tar')) as t:
        t.extractall(work)  # mtime を保持（GGUF鮮度判定に必要）
    promoted = bool(res.get('promoted'))
    store.push(work, f"kaggle {','.join(done)} @{str(res.get('sha', ''))[:7]}" + (' / gate合格' if promoted else ''),
               allow_promote=allow_promote, pending=promoted and not allow_promote)
    return 0 if res.get('returncode', 0) == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['kernel', 'collect'])
    ap.add_argument('--kdir', default='/tmp/kaggle/kernel')
    ap.add_argument('--outdir', default='/tmp/kaggle/output')
    ap.add_argument('--work', default='/tmp/magi/work')
    ap.add_argument('--stages', default='train')
    ap.add_argument('--sha', default=os.environ.get('GITHUB_SHA', 'main'))
    ap.add_argument('--allow-promote', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'kernel':
        kernel(a.kdir, a.stages, a.sha)
        return 0
    return collect(a.outdir, a.work, a.allow_promote)


if __name__ == '__main__':
    raise SystemExit(main())
