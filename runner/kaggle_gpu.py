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
import time
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402

KERNEL_SLUG = 'magi-reboot-v1-gpu'
REPO_URL = 'https://github.com/ichirocc/ColabMagi.git'
# pfnet/plamo-3-translate-0.8b の固定版（2026-12-09 時点の main）。更新するときはここを書き換える
MODEL_REVISION = 'pfnet/plamo-3-translate-0.8b@81cf269eda669a128657aae7337fe6518eda772a'
USE_FP16 = False  # T4 で fp16 混合精度を使うか（既定 fp32。理由は ENTRY 内のコメント）

ENTRY = r'''# 自動生成（runner/kaggle_gpu.py）。Kaggle 上で実行される。
# 止まる・固まる前提: 学習は番犬つきの子プロセスで動かし、何があっても（例外・固まり・時間切れ）最後に
# result.json と result.tar（終わった成果物＋再開用チェックポイント）を必ず書いてから、12時間より前に自分で終わる。
import glob, json, os, shutil, subprocess, sys, tarfile, time
T_START = time.time()
STAGES = __STAGES__
SHA = __SHA__
NONCE = __NONCE__
BUDGET_H = __BUDGET_H__
W = '/tmp/magi'
res_json = '/kaggle/working/result.json'
RESUME = f'{W}/out/_resume'
r = {'stages': STAGES, 'done': [], 'promoted': False}
rc, reason = 1, 'setup'


def _retry(cmd, n=3):
    for i in range(n):
        if subprocess.call(cmd) == 0:
            return
        time.sleep(30 * (i + 1))
    raise RuntimeError(f'失敗: {cmd}')


try:
    os.makedirs(f'{W}/work', exist_ok=True)
    pack = glob.glob('/kaggle/input/**/store.pack', recursive=True)
    assert pack, 'store.pack が見つかりません（magi-store が添付されていない）'
    with tarfile.open(pack[0]) as t:
        t.extractall(f'{W}/work', filter='fully_trusted')  # 自分のデータ。mtime も復元
    _retry(['git', 'clone', '-q', __REPO__, f'{W}/code'])
    subprocess.check_call(['git', '-C', f'{W}/code', 'checkout', '-q', SHA])
    # 1回の pip でまとめて最新に揃える（分けると後の pip が huggingface-hub を古い版に戻し、transformers が
    # 起動できなくなった: 2026-12-17）。学習に使わない Kaggle 既存パッケージとの依存衝突の警告は無害
    _retry([sys.executable, '-m', 'pip', 'install', '-q', '-U',
            'transformers>=4.56', 'peft', 'accelerate', 'datasets', 'huggingface-hub', 'sentencepiece', 'gguf', 'safetensors',
            'sacrebleu'])  # sacrebleu: v2 ゲートの FLORES-200 chrF++
    # 入れたものがそろって読み込めるかを、GPU を使い始める前に確かめる（ダメならここで止まり、原因がログに出る）
    subprocess.check_call([sys.executable, '-c', 'import transformers, peft, accelerate, datasets, sacrebleu; '
                           'print("versions:", transformers.__version__, peft.__version__, accelerate.__version__, datasets.__version__)'])
    sys.path.insert(0, f'{W}/code/runner')
    import store, watchdog
    # 時間: 学習は BUDGET_H で保存して止める（Trainer）。それ以外も含めて BUDGET_H+0.6 で番犬が打ち切る（12時間より前）
    os.environ['MAGI_DEADLINE'] = str(T_START + BUDGET_H * 3600)
    wall = T_START + (BUDGET_H + 0.6) * 3600
    # T4 は bf16 非対応。既定は fp32（パイプライン本来の T4 設定）。fp16 混合精度は速いが、2026-12-17 の fp16 学習で
    # vi->ja が 100%->96.9% に劣化した（Colab bf16 では劣化なし）ため使わない。USE_FP16=True で戻せる。
    # fp16 で inf/NaN になった印（magi_flags/NO_FP16）があれば、USE_FP16 でも fp32
    os.environ['MAGI_FLAG_DIR'] = f'{W}/work/magi_flags'
    os.environ['MAGI_FP16'] = '1' if (__USE_FP16__ and not os.path.exists(f'{W}/work/magi_flags/NO_FP16')) else '0'
    os.environ['MAGI_HEARTBEAT'] = f'{W}/heartbeat'
    os.environ['PYTHONUNBUFFERED'] = '1'  # loss などの print をすぐログに出す
    # GPU は1枚だけ使う。T4x2 だと Trainer が nn.DataParallel になり、毎ステップ 0.9B のモデルを複製して遅く、
    # 実効バッチも2倍になって Colab（1枚）で調整した設定と変わるため
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    # T4x2: 大きな学習（Phase 1/2）だけは子プロセスで 2 枚とも使う（DDP。1 枚ずつモデルを持ち、勾配だけ交換するので速い）。
    # 実効バッチは 1 枚のときと同じ。失敗したら magi_flags/NO_DDP の印を残して 1 枚に戻る
    try:
        _ngpu = len([ln for ln in subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.splitlines() if ln.startswith('GPU ')])
    except OSError:
        _ngpu = 0
    if _ngpu >= 2 and not os.path.exists(f'{W}/work/magi_flags/NO_DDP'):
        os.environ['MAGI_DDP_DEVICES'] = ','.join(str(i) for i in range(_ngpu))
    print('GPU:', _ngpu, '/ DDP:', os.environ.get('MAGI_DDP_DEVICES') or 'なし')
    # ベースモデル（とその remote code）の版を固定。Hugging Face 側の更新で突然動かなくなるのを防ぐ
    os.environ['MAGI_MODEL_REVISION'] = __MODEL_REV__
    print('fp16:', os.environ['MAGI_FP16'])
    if 'train' in STAGES.split(','):
        os.environ['MAGI_RESUME_DIR'] = RESUME  # チェックポイントを保存のたびにここへ写す（異常終了でも持ち帰る）
        # 学習データ（build/）の指紋。前回のチェックポイントが別のデータのものなら使わない（取り違え防止）
        import hashlib
        h = hashlib.sha256()
        for fp in sorted(glob.glob(f'{W}/work/build/*')):
            h.update(os.path.basename(fp).encode()); h.update(str(os.path.getsize(fp)).encode())
            with open(fp, 'rb') as f:
                h.update(f.read(1 << 20))
        data_id = h.hexdigest()[:16]
        old = f'{W}/work/resume'
        old_id = open(f'{old}/DATA_ID').read().strip() if os.path.isfile(f'{old}/DATA_ID') else ''
        if os.path.isdir(old) and old_id == data_id:
            shutil.copytree(old, RESUME, dirs_exist_ok=True)
            print('⏯️ 前回のチェックポイントあり:', sorted(os.listdir(RESUME)))
        elif os.path.isdir(old):
            print('ℹ️ 前回のチェックポイントは別の学習データのものなので使いません')
        os.makedirs(RESUME, exist_ok=True)
        open(f'{RESUME}/DATA_ID', 'w').write(data_id)
    rc, reason = watchdog.run(
        [sys.executable, '-u', f'{W}/code/runner/run_stage.py', '--no-sync', '--stage', STAGES,
         '--code-dir', f'{W}/code/pipeline', '--work-dir', f'{W}/work',
         '--out-dir', f'{W}/out', '--extract-dir', f'{W}/data', '--result-json', res_json],
        wall_ts=wall, idle_s=1800, heartbeat=os.environ['MAGI_HEARTBEAT'])
except BaseException as e:  # noqa: BLE001  準備段階の失敗も結果に残す
    print('❌ 起動スクリプトで失敗:', repr(e), flush=True)
    r['error'] = repr(e)[:500]
finally:
    if os.path.exists(res_json):
        try:
            r.update(json.load(open(res_json)))
        except ValueError:
            pass
    todo = [x for x in STAGES.split(',') if x not in r.get('done', [])]
    if todo and not r.get('paused') and reason in ('wall', 'freeze'):
        r['paused'] = todo[0]  # 番犬が打ち切った → 一時停止扱い（次回、保存済みチェックポイントから続ける）
    r['reason'] = reason
    with tarfile.open('/kaggle/working/result.tar', 'w') as t:
        if 'store' in sys.modules:
            for rel, p in store._walk(f'{W}/work'):
                if store._match(rel, store.PUSH_PATTERNS + store.PROMOTION_PATTERNS) and not rel.startswith('resume/'):
                    t.add(p, arcname=rel)
        if 'train' in todo and os.path.isdir(RESUME) and len(os.listdir(RESUME)) > 1:
            t.add(RESUME, arcname='resume')  # 終わっていない学習があれば、途中のチェックポイントを必ず持ち帰る
            r['resume_saved'] = True
    r['returncode'] = rc
    r['sha'] = SHA
    r['nonce'] = NONCE
    r['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(r, open(res_json, 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(r, ensure_ascii=False), flush=True)
# 一時停止は正常終了扱い（Kaggle 上で「エラー」にしない。出力の回収を確実にするため、失敗でも 0 で終える）
sys.exit(0)
'''


def kernel(kdir: str, stages: str, sha: str, nonce: str = '', budget_h: float = 11.0) -> None:
    os.makedirs(kdir, exist_ok=True)
    with open(os.path.join(kdir, 'entry.py'), 'w', encoding='utf-8') as f:
        f.write(ENTRY.replace('__STAGES__', repr(stages)).replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL))
                .replace('__NONCE__', repr(nonce)).replace('__BUDGET_H__', repr(float(budget_h)))
                .replace('__MODEL_REV__', repr(MODEL_REVISION)).replace('__USE_FP16__', repr(USE_FP16)))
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


def _save_full_log(outdir: str, work: str, res: dict) -> None:
    """Kaggle の実行ログ全体を保管場所（非公開）の logs/ に残す。Actions のログには末尾しか出ないため、
    あとから警告・異常を見直せるようにする（kaggle-status.yml の show_log で警告だけを抜き出して表示）。"""
    import glob, json, re
    logs = sorted(glob.glob(os.path.join(outdir, '*.log')))
    if not logs:
        return
    os.makedirs(os.path.join(work, 'logs'), exist_ok=True)
    stages = res.get('stages') or []
    tag = '-'.join(stages.split(',') if isinstance(stages, str) else stages) or 'run'
    dst = os.path.join(work, 'logs', f"{time.strftime('%Y%m%d_%H%M', time.gmtime())}_{tag}_{res.get('nonce', '')}.txt")
    out = []
    raw = open(logs[0], encoding='utf-8', errors='replace').read()
    for m in re.finditer(r'"data":"((?:[^"\\]|\\.)*)"', raw):  # Kaggle のログは JSON 断片の並び → 本文だけにする
        try:
            out.append(json.loads('"' + m.group(1) + '"'))
        except ValueError:
            pass
    with open(dst, 'w', encoding='utf-8') as f:
        f.write(''.join(out) if out else raw)
    print(f'📝 実行ログ全体を保存: logs/{os.path.basename(dst)}（{os.path.getsize(dst):,} B）')


def collect(outdir: str, work: str, allow_promote: bool) -> int:
    """戻り値: 0=完了 / 3=一時停止（続きあり） / 5=異常終了・1回だけやり直す / 1=失敗 / 4=同じところで止まり続けている

    失敗しても、持ち帰った途中のチェックポイント（resume/）と終わったステージの成果物は必ず保存する。
    """
    res = read_result(outdir)
    print('Kaggle の結果:', res)
    if res.get('missing'):
        print('❌ result.json がありません（Kaggle 側の強制終了など）。ログを確認してください')
        return 1
    done = res.get('done', [])
    paused = res.get('paused')
    tar_path = os.path.join(outdir, 'result.tar')
    names = []
    if os.path.isfile(tar_path):
        with tarfile.open(tar_path) as t:
            names = t.getnames()
    has_resume = any(n == 'resume' or n.startswith('resume/') for n in names)
    if not done and not paused and not has_resume:
        print('❌ 完了・一時停止したステージも途中のチェックポイントもありません。magi-store は変更しません')
        return 1
    store.pull(work)
    flags = os.path.join(work, 'magi_flags')
    os.makedirs(flags, exist_ok=True)
    nonce = str(res.get('nonce') or '')
    mark = os.path.join(flags, 'last_collected')
    rc_ok = res.get('returncode', 0) in (0, 3)
    if nonce and os.path.isfile(mark) and open(mark).read().strip() == nonce:
        print(f'ℹ️ この実行（{nonce}）は回収済みです。magi-store は変更しません')
        return 3 if paused else (0 if rc_ok else 1)
    if has_resume and os.path.isdir(os.path.join(work, 'resume')):
        shutil.rmtree(os.path.join(work, 'resume'))  # 古い再開データは今回のもので置き換える
    if names:
        with tarfile.open(tar_path) as t:
            t.extractall(work)  # mtime を保持（GGUF鮮度判定に必要）
    if nonce:
        with open(mark, 'w') as f:
            f.write(nonce)
    _save_full_log(outdir, work, res)
    # 番犬の打ち切り（固まり・非常ブレーキ）が、新しく終わったステージなしで続いた回数。2回続いたら自動続行しない
    streak_p = os.path.join(flags, 'stall_streak')
    streak = int(open(streak_p).read() or 0) if os.path.isfile(streak_p) else 0
    crashed = not paused and not rc_ok
    # 前進したか: 新しく終わったステージがある、または再開用チェックポイントの step が前回より進んだ
    steps = [int(n.rsplit('checkpoint-', 1)[1].split('/')[0]) for n in names
             if 'checkpoint-' in n and n.rsplit('checkpoint-', 1)[1].split('/')[0].isdigit()]
    ck_p = os.path.join(flags, 'last_ckpt_step')
    ck_old = int(open(ck_p).read() or 0) if os.path.isfile(ck_p) else 0
    ck_new = max(steps) if steps else 0
    with open(ck_p, 'w') as f:
        f.write(str(ck_new))
    progressed = bool(done) or ck_new > ck_old
    stopped = (paused and res.get('reason') in ('wall', 'freeze')) or crashed
    streak = 0 if (progressed or not stopped) else streak + 1
    with open(streak_p, 'w') as f:
        f.write(str(streak))
    promoted = bool(res.get('promoted'))
    msg = f"kaggle {','.join(done) or '-'}" + (f' / {paused} 一時停止({res.get("reason", "")})' if paused else '') + \
        (' / 失敗・途中経過を保存' if not paused and not rc_ok else '') + \
        f" @{str(res.get('sha', ''))[:7]}" + (' / gate合格' if promoted else '')
    drop = ('resume/', 'round_ckpt/') if ('train' in done or 'cpo' in done) else ()  # 学習が終わったら再開データ・途中保存は消す
    drop += ('magi_flags/colab_chain.json',)  # Colab の「続き」の印は、Kaggle 側で実行が進んだら無効（古い続きから再開させない）
    store.push(work, msg, allow_promote=allow_promote, pending=promoted and not allow_promote, drop_prefixes=drop,
               replace_prefixes=('resume/',) if has_resume else ())
    if stopped and streak >= 2:
        print(f'⚠️ 同じところで{streak}回続けて打ち切られています。自動続行を止めます（原因の調査が必要）')
        return 4
    if paused:
        return 3
    if crashed and streak <= 1:
        print('🔁 異常終了。一時的な失敗（通信など）かもしれないので、保存済みの途中経過から1回だけ自動でやり直します')
        return 5
    return 0 if rc_ok else 1


CHAIN = ['train', 'loop', 'gate']


def next_stages(res: dict, rc: int) -> str:
    """自動で続ける次の実行。一時停止 → 止まったステージから / 完了 → 次のステージ / 失敗・gate 済み → なし（''）"""
    st = res.get('stages') or []
    st = [x for x in (st.split(',') if isinstance(st, str) else st) if x]
    if rc == 3 and res.get('paused') in st:
        return ','.join(st[st.index(res['paused']):])
    if rc == 5:  # 異常終了の1回だけのやり直し: まだ終わっていないステージから
        todo = [x for x in st if x not in (res.get('done') or [])]
        return ','.join(todo)
    if rc != 0 or not st or st[-1] not in CHAIN or res.get('round_stop'):
        return ''
    if st[-1] == 'gate':  # 強化ラウンド: gate→採取で自己蒸留の CPO が十分増えたら、次のラウンドを1回の実行にまとめて始める
        return 'cpo,loop,gate' if res.get('next_round') and 'gate' in (res.get('done') or []) else ''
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
    nxt = next_stages(read_result(a.outdir), rc) if rc != 4 else ''
    print('次に自動で続けるステージ:', nxt or '（なし）')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
            f.write(f'next={nxt}\n')
    return 0 if rc in (3, 5) else rc  # 4（止まり続け）・1（失敗）は失敗として通知


if __name__ == '__main__':
    raise SystemExit(main())
