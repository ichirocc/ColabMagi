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
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402

KERNEL_SLUG = 'magi-reboot-v1-gpu'
REPO_URL = 'https://github.com/ichirocc/ColabMagi.git'

ENTRY = r'''# 自動生成（runner/kaggle_gpu.py）。Kaggle 上で実行される。
import glob, json, os, shutil, subprocess, sys, tarfile, time
T_START = time.time()
STAGES = __STAGES__
SHA = __SHA__
NONCE = __NONCE__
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
RESUME = f'{W}/out/_resume'
# Kaggle は1回12時間で強制終了。11時間で学習を安全に止めて保存し、次回そこから再開する
os.environ['MAGI_DEADLINE'] = str(T_START + __BUDGET_H__ * 3600)
# T4 は bf16 非対応 → fp16 混合精度で高速化（bf16 が使える GPU では無効）。
# 以前 fp16 で loss が inf/NaN になった印（magi_flags/NO_FP16）があれば fp32 のまま
os.environ['MAGI_FLAG_DIR'] = f'{W}/work/magi_flags'
os.environ['MAGI_FP16'] = '0' if os.path.exists(f'{W}/work/magi_flags/NO_FP16') else '1'
print('fp16:', os.environ['MAGI_FP16'])
if 'train' in STAGES.split(','):
    os.environ['MAGI_RESUME_DIR'] = RESUME
    if os.path.isdir(f'{W}/work/resume'):
        shutil.copytree(f'{W}/work/resume', RESUME, dirs_exist_ok=True)
        print('⏯️ 前回のチェックポイントあり:', sorted(os.listdir(RESUME)))
rc = 1
try:
    os.environ['PYTHONUNBUFFERED'] = '1'  # loss などの print をすぐログに出す（無いと数時間何も出ない）
    rc = subprocess.call([sys.executable, '-u', f'{W}/code/runner/run_stage.py', '--no-sync', '--stage', STAGES,
                          '--code-dir', f'{W}/code/pipeline', '--work-dir', f'{W}/work',
                          '--out-dir', f'{W}/out', '--extract-dir', f'{W}/data', '--result-json', res_json])
finally:
    # 途中で失敗しても、終わったステージの成果物は持ち帰る
    r = json.load(open(res_json)) if os.path.exists(res_json) else {'stages': STAGES, 'done': [], 'promoted': False}
    with tarfile.open('/kaggle/working/result.tar', 'w') as t:
        for rel, p in store._walk(f'{W}/work'):
            if store._match(rel, store.PUSH_PATTERNS + store.PROMOTION_PATTERNS) and not rel.startswith('resume/'):
                t.add(p, arcname=rel)
        if r.get('paused') and os.path.isdir(RESUME):  # 一時停止したときだけ、再開用チェックポイントを持ち帰る
            t.add(RESUME, arcname='resume')
    r['returncode'] = rc
    r['sha'] = SHA
    r['nonce'] = NONCE
    r['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(r, open(res_json, 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(r, ensure_ascii=False))
sys.exit(0 if rc == 3 else rc)  # 一時停止(3)は正常終了扱い（Kaggle 上で「エラー」と表示させない）
'''


def kernel(kdir: str, stages: str, sha: str, nonce: str = '', budget_h: float = 11.0) -> None:
    os.makedirs(kdir, exist_ok=True)
    with open(os.path.join(kdir, 'entry.py'), 'w', encoding='utf-8') as f:
        f.write(ENTRY.replace('__STAGES__', repr(stages)).replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL))
                .replace('__NONCE__', repr(nonce)).replace('__BUDGET_H__', repr(float(budget_h))))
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


def read_result(outdir: str) -> dict:
    p = os.path.join(outdir, 'result.json')
    if not os.path.isfile(p):
        return {'done': [], 'missing': True}
    return json.load(open(p, encoding='utf-8'))


def collect(outdir: str, work: str, allow_promote: bool) -> int:
    """戻り値: 0=完了 / 3=一時停止（続きあり） / 1=失敗"""
    res = read_result(outdir)
    print('Kaggle の結果:', res)
    if res.get('missing'):
        print('❌ result.json がありません（起動直後の失敗、または12時間の強制終了）。ログを確認してください')
        return 1
    done = res.get('done', [])
    paused = res.get('paused')
    if not done and not paused:
        print('❌ 完了・一時停止したステージがありません。magi-store は変更しません')
        return 1
    store.pull(work)
    nonce = str(res.get('nonce') or '')
    mark = os.path.join(work, 'magi_flags', 'last_collected')
    if nonce and os.path.isfile(mark) and open(mark).read().strip() == nonce:
        print(f'ℹ️ この実行（{nonce}）は回収済みです。magi-store は変更しません')
        return 3 if paused else (0 if res.get('returncode', 0) == 0 else 1)
    if os.path.isdir(os.path.join(work, 'resume')) and paused:
        shutil.rmtree(os.path.join(work, 'resume'))  # 古い再開データは今回のもので置き換える
    with tarfile.open(os.path.join(outdir, 'result.tar')) as t:
        t.extractall(work)  # mtime を保持（GGUF鮮度判定に必要）
    if nonce:
        os.makedirs(os.path.dirname(mark), exist_ok=True)
        with open(mark, 'w') as f:
            f.write(nonce)
    promoted = bool(res.get('promoted'))
    msg = f"kaggle {','.join(done) or '-'}" + (f' / {paused} 一時停止' if paused else '') + \
        f" @{str(res.get('sha', ''))[:7]}" + (' / gate合格' if promoted else '')
    drop = ('resume/',) if 'train' in done else ()
    if paused:
        drop = ()
    store.push(work, msg, allow_promote=allow_promote, pending=promoted and not allow_promote, drop_prefixes=drop)
    if paused:
        return 3
    return 0 if res.get('returncode', 0) == 0 else 1


CHAIN = ['train', 'loop', 'gate']


def next_stages(res: dict, rc: int) -> str:
    """自動で続ける次の実行。一時停止 → 止まったステージから / 完了 → 次のステージ / 失敗・gate 済み → なし（''）"""
    st = res.get('stages') or []
    st = [x for x in (st.split(',') if isinstance(st, str) else st) if x]
    if rc == 3 and res.get('paused') in st:
        return ','.join(st[st.index(res['paused']):])
    if rc != 0 or not st or st[-1] not in CHAIN:
        return ''
    i = CHAIN.index(st[-1])
    return CHAIN[i + 1] if i + 1 < len(CHAIN) else ''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['kernel', 'collect'])
    ap.add_argument('--kdir', default='/tmp/kaggle/kernel')
    ap.add_argument('--outdir', default='/tmp/kaggle/output')
    ap.add_argument('--work', default='/tmp/magi/work')
    ap.add_argument('--stages', default='train')
    ap.add_argument('--sha', default=os.environ.get('GITHUB_SHA', 'main'))
    ap.add_argument('--nonce', default=os.environ.get('GITHUB_RUN_ID', ''))
    ap.add_argument('--budget-h', type=float, default=11.0)
    ap.add_argument('--allow-promote', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'kernel':
        kernel(a.kdir, a.stages, a.sha, a.nonce, a.budget_h)
        return 0
    rc = collect(a.outdir, a.work, a.allow_promote)
    nxt = next_stages(read_result(a.outdir), rc)
    print('次に自動で続けるステージ:', nxt or '（なし）')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
            f.write(f'next={nxt}\n')
    return 0 if rc == 3 else rc


if __name__ == '__main__':
    raise SystemExit(main())
