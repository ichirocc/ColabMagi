"""Kaggle の無料 GPU（T4）でセル3〜5を動かすための受け渡し。GitHub Actions から使う。

Kaggle 側にはトークンを一切渡さない（CLI から push したノートブックでは Kaggle Secrets が読めないことがあるため）。
入出力は Actions が受け渡す:

  bundle  : HF から取得 → work.tar（データ＋コード）を Kaggle の private データセットに置く準備
  kernel  : Kaggle ノートブック（private, GPU T4, インターネットON）のフォルダを作る
  collect : Kaggle の出力 result.tar を展開し HF に書き戻す（ゲート合格時は承認待ちへ）

必要な環境変数: HF_TOKEN, HF_REPO, KAGGLE_USERNAME（＋ kaggle CLI 用の KAGGLE_API_TOKEN）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hfsync  # noqa: E402

DATASET_SLUG = 'magi-work'
KERNEL_SLUG = 'magi-reboot-v1-gpu'

ENTRY = r'''# 自動生成（runner/kaggle_gpu.py）。Kaggle 上で実行される。
import glob, json, os, subprocess, sys, tarfile, traceback
STAGES = __STAGES__
W = '/tmp/magi'
src = glob.glob('/kaggle/input/**/work.tar', recursive=True)
assert src, 'work.tar が見つかりません（データセットが添付されていない）'
os.makedirs(W, exist_ok=True)
with tarfile.open(src[0]) as t:
    t.extractall(W)
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                       'transformers>=4.56', 'peft', 'accelerate', 'datasets', 'sentencepiece', 'gguf', 'safetensors', 'huggingface_hub'])
sys.path.insert(0, f'{W}/code/runner')
import hfsync
res_json = '/kaggle/working/result.json'
rc = 0
try:
    rc = subprocess.call([sys.executable, f'{W}/code/runner/run_stage.py', '--no-sync', '--stage', STAGES,
                          '--code-dir', f'{W}/code/pipeline', '--work-dir', f'{W}/work',
                          '--out-dir', f'{W}/out', '--extract-dir', f'{W}/data', '--result-json', res_json])
finally:
    # 途中で失敗しても、終わったステージの成果物は持ち帰る
    with tarfile.open('/kaggle/working/result.tar', 'w') as t:
        for rel, p in hfsync._walk(f'{W}/work'):
            if hfsync._match(rel, hfsync.PUSH_PATTERNS + hfsync.PROMOTION_PATTERNS) and not hfsync._match(rel, hfsync.IGNORE_PATTERNS):
                t.add(p, arcname=rel)
    if not os.path.exists(res_json):
        json.dump({'stages': STAGES, 'done': [], 'promoted': False}, open(res_json, 'w'))
    r = json.load(open(res_json))
    r['returncode'] = rc
    json.dump(r, open(res_json, 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(r, ensure_ascii=False))
sys.exit(rc)
'''


def _user() -> str:
    u = os.environ.get('KAGGLE_USERNAME')
    if not u:
        raise RuntimeError('KAGGLE_USERNAME（GitHub の Variable）が未設定です')
    return u


def bundle(dist: str, work: str) -> None:
    hfsync.pull(work)
    shutil.copy2(os.path.join(ROOT, 'pipeline', 'reboot_v1_rules.json'), os.path.join(work, 'reboot_v1_rules.json'))
    os.makedirs(dist, exist_ok=True)
    with tarfile.open(os.path.join(dist, 'work.tar'), 'w') as t:
        t.add(work, arcname='work', filter=lambda ti: None if '/.cache' in ti.name else ti)
        t.add(os.path.join(ROOT, 'pipeline'), arcname='code/pipeline')
        t.add(os.path.join(ROOT, 'runner'), arcname='code/runner')
    with open(os.path.join(dist, 'dataset-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({'title': DATASET_SLUG, 'id': f'{_user()}/{DATASET_SLUG}', 'licenses': [{'name': 'other'}]}, f)
    print(f"📦 {os.path.getsize(os.path.join(dist, 'work.tar')) / 1e6:.1f} MB → {dist}/work.tar")


def kernel(kdir: str, stages: str) -> None:
    os.makedirs(kdir, exist_ok=True)
    with open(os.path.join(kdir, 'entry.py'), 'w', encoding='utf-8') as f:
        f.write(ENTRY.replace('__STAGES__', repr(stages)))
    meta = {
        'id': f'{_user()}/{KERNEL_SLUG}', 'title': KERNEL_SLUG, 'code_file': 'entry.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': True, 'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [f'{_user()}/{DATASET_SLUG}'], 'competition_sources': [],
        'kernel_sources': [], 'model_sources': [],
    }
    with open(os.path.join(kdir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)


def collect(outdir: str, work: str, allow_promote: bool) -> int:
    res = json.load(open(os.path.join(outdir, 'result.json'), encoding='utf-8'))
    print('Kaggle の結果:', res)
    done = res.get('done', [])
    if not done:
        print('❌ 完了したステージがありません。HF は変更しません')
        return 1
    hfsync.pull(work)  # _mtimes.json と既存ファイルを揃えてから上書き
    with tarfile.open(os.path.join(outdir, 'result.tar')) as t:
        t.extractall(work)  # tar は mtime を保持する（GGUF鮮度判定に必要）
    promoted = bool(res.get('promoted'))
    hfsync.push(work, f"kaggle: {','.join(done)}" + (' / gate合格' if promoted else ''), allow_promote=allow_promote)
    if promoted and not allow_promote:
        hfsync.stage_pending_promotion(work, 'gate合格 (Kaggle): 本番反映は承認待ち')
    return 0 if res.get('returncode', 0) == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['bundle', 'kernel', 'collect'])
    ap.add_argument('--dist', default='/tmp/kaggle/dataset')
    ap.add_argument('--kdir', default='/tmp/kaggle/kernel')
    ap.add_argument('--outdir', default='/tmp/kaggle/output')
    ap.add_argument('--work', default='/tmp/magi/work')
    ap.add_argument('--stages', default='train')
    ap.add_argument('--allow-promote', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'bundle':
        bundle(a.dist, a.work)
    elif a.cmd == 'kernel':
        kernel(a.kdir, a.stages)
    else:
        return collect(a.outdir, a.work, a.allow_promote)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
