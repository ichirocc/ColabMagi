"""ネパール語 ASR を Kaggle で動かす（GitHub Actions から使う）。翻訳の Kaggle 実行とは完全に別にする:
  - ノートブック: magi-asr-ne-data（CPU・データ準備）/ magi-asr-ne-gpu（T4×2・学習と評価）
  - 保管場所:     private データセット magi-asr-store（チェックポイント・採用モデル・評価履歴）
  - 翻訳の magi-reboot-v1-gpu / magi-store には書き込まない（magi-store は TTS 原稿のため読み取り専用で添付するだけ）

  data-kernel  DIR --sha SHA   データ準備ノートブックのフォルダを作る
  gpu-kernel   DIR --sha SHA   学習＋評価ノートブックのフォルダを作る（magi-asr-store があれば添付）
  collect      OUT STORE_DIR    GPU ノートブックの出力から、保管場所の新しい中身を作る（result.json の要約を表示）

Kaggle ノートブックにはトークンを渡さない（出力は Actions が回収して保管場所の新バージョンにする）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

REPO_URL = 'https://github.com/ichirocc/ColabMagi.git'
DATA_SLUG = 'magi-asr-ne-data'
GPU_SLUG = 'magi-asr-ne-gpu'
STORE_SLUG = 'magi-asr-store'
TRANSLATION_STORE = 'magi-store'  # 読み取り専用（介護文のネパール語側を TTS 原稿にする）
INDIC_NE = 'https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx/resolve/main'

COMMON = r'''
import glob, json, os, shutil, subprocess, sys, time
T_START = time.time()
SHA = __SHA__
W = '/tmp/asr'
OUT = '/kaggle/working'
res = {'sha': SHA, 'ok': False}


def sh(cmd, tries=3):
    for i in range(tries):
        if subprocess.call(cmd) == 0:
            return
        time.sleep(20 * (i + 1))
    raise RuntimeError(f'失敗: {cmd}')


def clone():
    sh(['git', 'clone', '-q', __REPO__, f'{W}/code'])
    subprocess.check_call(['git', '-C', f'{W}/code', 'checkout', '-q', SHA])
    sys.path.insert(0, f'{W}/code')


def supervise(cmd, wall_ts, hb='', hb_stale_s=2700, idle_s=3600, env=None):
    """子プロセスを見張る。12時間より前の非常ブレーキ（wall_ts）・heartbeat が hb_stale_s 秒止まる（DDP の
    相互待ちで CPU だけ回る固まり方も拾う）・出力が idle_s 秒ない、のどれかで打ち切る。"""
    import threading
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         errors='replace', start_new_session=True, env=env)
    last = {'t': time.time()}

    def pump():
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); last['t'] = time.time()
    threading.Thread(target=pump, daemon=True).start()
    reason = 'ok'
    while p.poll() is None:
        time.sleep(30)
        now = time.time()
        hb_t = os.path.getmtime(hb) if hb and os.path.exists(hb) else None
        if now > wall_ts:
            reason = 'wall'
        elif hb_t is not None and now - hb_t > hb_stale_s:
            reason = 'freeze'
        elif now - last['t'] > idle_s:
            reason = 'idle'
        else:
            continue
        print(f'🛑 [番犬] 打ち切り: {reason}', flush=True)
        import signal
        try:
            os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=120)
        except Exception:
            os.killpg(p.pid, signal.SIGKILL)
        break
    rc = p.wait()
    try:  # 子が残していった孫プロセス（DDP の相手の rank など）も片付ける（GPU メモリを握ったまま次に進まない）
        import signal
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        pass
    return rc, reason
'''

DATA_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'piper-tts>=1.3', 'sentencepiece', 'soundfile', 'scipy', 'onnx-asr', 'onnxruntime'])
    pack = glob.glob('/kaggle/input/**/store.pack', recursive=True)
    print('magi-store（読み取りのみ）:', pack[:1])
    rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/prep_data.py', '--out', OUT, '--tmp', '/tmp/asr_prep',
                         '--store-pack', pack[0] if pack else ''], wall_ts=T_START + 11.3 * 3600)
    res['prep_rc'], res['prep_reason'] = rc, why
    if rc != 0:
        raise RuntimeError(f'データ準備が失敗 rc={rc} {why}')
    res['prep'] = json.load(open(f'{OUT}/prep_report.json'))
    # 比較用: IndicConformer（ネパール語・CTC・int8 ONNX, MIT）を追加学習なしで同じ評価セットにかける（CPU）
    try:
        d = '/tmp/indic_ne'
        os.makedirs(d, exist_ok=True)
        for f in ('config.json', 'vocab.txt', 'model.int8.onnx'):
            sh(['curl', '-sSL', '--fail', '-o', f'{d}/{f}', f'__INDIC__/{f}'])
        rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/eval_asr.py', '--data', OUT, '--model', f'onnx-ctc:{d}',
                             '--out', f'{OUT}/baseline_indicconformer_ne.json'], wall_ts=T_START + 11.6 * 3600)
        res['baseline_rc'] = rc
    except Exception as e:  # 比較は付録。失敗しても準備は成功扱い
        res['baseline_error'] = repr(e)[:300]
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)
sys.exit(0)
'''

GPU_ENTRY = COMMON + r'''
BUDGET_H = __BUDGET_H__
STORE_OUT = f'{OUT}/store'          # → Actions が magi-asr-store の新バージョンにする
STATE = f'{STORE_OUT}/state'        # 再開用（last.ckpt / best.ckpt / train_state.json）
ADOPTED = f'{STORE_OUT}/adopted'    # 採用モデル（学習済み部分＋評価結果）
try:
    os.makedirs(W, exist_ok=True)
    os.makedirs(STATE, exist_ok=True)
    os.makedirs(ADOPTED, exist_ok=True)
    clone()
    # 前回の保管場所の中身を引き継ぐ（無ければ最初から）
    prev = glob.glob('/kaggle/input/**/asr_store.pack', recursive=True)
    if prev:
        import tarfile
        with tarfile.open(prev[0]) as t:
            t.extractall(STORE_OUT, filter='fully_trusted')  # 自分の保管場所（private）
        print('⏯️ 前回の保管場所:', sorted(os.listdir(STORE_OUT)), '/ state:', sorted(os.listdir(STATE)) if os.path.isdir(STATE) else '-')
    data = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/train_real.jsonl', recursive=True)]
    assert data, 'データ準備の出力（magi-asr-ne-data）が添付されていません'
    data = data[0]
    # 音声（shards/）は添付データセット（ネットワーク越しのマウント）から、ノートブックのローカルディスクへ展開して読む（§2 ローカルドライブ展開）
    need = sum(os.path.getsize(p) for p in glob.glob(f'{data}/**', recursive=True) if os.path.isfile(p))
    free = shutil.disk_usage('/tmp').free
    print(f'データ {need / 1e9:.1f}GB / ローカルディスク空き {free / 1e9:.1f}GB', flush=True)
    if free > need + 8e9:
        t0 = time.time()
        shutil.copytree(data, '/tmp/asr_data', dirs_exist_ok=True)
        data = '/tmp/asr_data'
        print(f'📦 ローカルディスクへ展開しました（{time.time() - t0:.0f} 秒）', flush=True)
    else:
        print('⚠️ ローカルディスクが足りないので、添付データセットから直接読みます', flush=True)
    rep = json.load(open(f'{data}/prep_report.json'))
    data_id = rep.get('finished', '') + '|base=' + __BASE_NAME__  # 元モデルが変わっても途中の ckpt は使わない
    old_id = open(f'{STATE}/DATA_ID').read().strip() if os.path.exists(f'{STATE}/DATA_ID') else ''
    if old_id and old_id != data_id:
        print('ℹ️ データか元モデルが変わったので、途中のチェックポイントは使いません（採用モデルは残す）', old_id, '->', data_id)
        shutil.rmtree(STATE); os.makedirs(STATE)
    open(f'{STATE}/DATA_ID', 'w').write(data_id)
    open(f'{STORE_OUT}/STORE_ID', 'w').write('magi-asr-store')
    # Kaggle の torch / torchaudio はそのまま（GPU 版。上書きすると CUDA と合わなくなる）。NeMo はそれに合わせて入れる
    import importlib.metadata as md
    pins = []
    for p in ('torch', 'torchaudio', 'torchvision'):
        try:
            pins.append(f'{p}=={md.version(p)}')
        except md.PackageNotFoundError:
            pass
    open('/tmp/constraints.txt', 'w').write('\n'.join(pins) + '\n')
    print('固定:', pins)
    check = [sys.executable, '-c', 'import nemo.collections.asr, bitsandbytes, torch, lightning; assert torch.cuda.is_available(); '
             'print("nemo", __import__("nemo").__version__, "torch", torch.__version__, "GPU", torch.cuda.device_count())']
    try:  # 1) Kaggle の torch のまま NeMo を入れる（速い）
        sh([sys.executable, '-m', 'pip', 'install', '-q', '-c', '/tmp/constraints.txt',
            'nemo_toolkit[asr]==__NEMO__', 'bitsandbytes', 'soundfile', 'scipy'], tries=2)
        subprocess.check_call(check)
    except Exception as e:  # 2) 合わなければ、手元（CPU）で NeMo __NEMO__ の動作を確かめた torch 2.9 系にそろえて入れ直す（1 回の pip で）
        print('⚠️ Kaggle の torch では NeMo が動かないので torch 2.9 系で入れ直します:', repr(e)[:200], flush=True)
        sh([sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.9.*', 'torchaudio==2.9.*', 'torchvision==0.24.*',
            'nemo_toolkit[asr]==__NEMO__', 'bitsandbytes', 'soundfile', 'scipy'], tries=2)
        subprocess.check_call(check)
    base = '/tmp/parakeet_ja.nemo'
    sh(['curl', '-sSL', '--fail', '-o', base, __BASE_URL__])
    ngpu = int(subprocess.run([sys.executable, '-c', 'import torch;print(torch.cuda.device_count())'], capture_output=True, text=True).stdout.strip() or 0)
    flags = f'{STATE}/FLAGS.json'
    fl = json.load(open(flags)) if os.path.exists(flags) else {}
    if fl.get('sha') != SHA:  # 「1 枚で続ける」「NaN の回数」は同じコードの間だけ引き継ぐ（直した後の実行は 2 枚からやり直す。
        fl = {'sha': SHA}       # 12-20: 別の不具合で落ちた実行の no_ddp が残り、直した後も 1 枚で動いた）
    devices = 1 if fl.get('no_ddp') else max(1, ngpu)
    hb = '/tmp/asr_heartbeat'
    deadline = T_START + (BUDGET_H - 0.45) * 3600  # 最後の約27分は評価ゲート用に残す
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1')
    status = 'failed'
    for attempt in range(4):
        if os.path.exists(f'{STATE}/DONE'):
            status = 'trained'; break
        cmd = [sys.executable, '-u', f'{W}/code/asr/train_asr.py', '--data', data, '--base', base, '--ckpt-dir', STATE,
               '--deadline', str(deadline), '--devices', str(devices), '--heartbeat', hb] + __TRAIN_ARGS__
        rc, why = supervise(cmd, wall_ts=deadline + 0.25 * 3600, hb=hb, env=env)
        print(f'学習プロセス終了 rc={rc} 理由={why}（{attempt + 1} 回目）', flush=True)
        if os.path.exists(f'{STATE}/DONE'):
            status = 'trained'; break
        if os.path.exists(f'{STATE}/PAUSED') or why == 'wall':
            status = 'paused'; break
        if rc == 76 or os.path.exists(f'{STATE}/OOM'):  # OOM → バッチを半分にして続きから（2 枚のまま）
            st = json.load(open(f'{STATE}/train_state.json'))
            st['batch_sec'] = max(24.0, st.get('batch_sec', 240) / 2)
            json.dump(st, open(f'{STATE}/train_state.json', 'w'))
            print('💥 OOM → 1 枚あたり', st['batch_sec'], '秒に縮めて再開', flush=True)
            continue
        if rc == 77 or os.path.exists(f'{STATE}/NAN'):  # NaN/inf で止めた → 最後の正常な last.ckpt から 1 回だけやり直す
            nan_n = fl.get('nan_restarts', 0) + 1
            fl['nan_restarts'] = nan_n; json.dump(fl, open(flags, 'w'))
            print(f'🛑 学習が NaN/inf で止まりました（{nan_n} 回目）', flush=True)
            if nan_n <= 2 and time.time() < deadline:
                continue
            status = 'failed'; break
        if (why == 'freeze' or attempt >= 1) and devices > 1:  # 2 枚の同期で固まった・原因不明で続けて落ちた → 1 枚で続ける
            fl['no_ddp'] = True; json.dump(fl, open(flags, 'w')); devices = 1
            print('🧊 2 枚の学習が固まったので 1 枚に切り替えて続きから', flush=True)
            continue
        if time.time() > deadline:
            status = 'paused'; break
        if attempt >= 1:
            break  # 2 回続けて原因不明の失敗 → 止める（ログを見て直す）
    res['train_status'] = status
    if status == 'trained' and os.path.exists(f'{STATE}/best.ckpt') and time.time() < T_START + (BUDGET_H - 0.3) * 3600:
        prev_eval = f'{ADOPTED}/eval.json'
        cand_eval = f'{STORE_OUT}/eval_candidate.json'
        rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/eval_asr.py', '--data', data, '--base', base,
                             '--model', f'nemo:{STATE}/best.ckpt', '--out', cand_eval, '--prev', prev_eval],
                            wall_ts=T_START + BUDGET_H * 3600, env=env)
        if rc == 0 and os.path.exists(cand_eval):
            ev = json.load(open(cand_eval))
            res['decision'] = ev['decision']
            res['metrics'] = {k: {kk: vv for kk, vv in v.items() if kk != 'per'} for k, v in ev.items() if k.startswith('eval_')}
            if ev['decision']['adopt']:
                shutil.copy(f'{STATE}/best.ckpt', f'{ADOPTED}/model.ckpt')
                shutil.copy(cand_eval, prev_eval)
                shutil.copytree(f'{data}/tokenizer', f'{ADOPTED}/tokenizer', dirs_exist_ok=True)
                print('✅ 採用（保管場所の adopted/ に保存。本番アプリへの反映はしない）', flush=True)
            else:
                print('↩️ 不採用（前回の採用モデルのまま）:', ev['decision']['reason'], flush=True)
            status = 'evaluated'
    # 採用モデルを MagiTranslator アプリの Parakeet と同じ形式（Parakeet_ja_v4 と同じファイル構成）に書き出す。採用が変わったときだけ。
    # 書き出し用の部品は学習の環境と混ぜない（--target の別フォルダに --no-deps で入れ、書き出しの子プロセスだけが見る）
    ad_ck = f'{ADOPTED}/model.ckpt'
    onnx_dir = f'{ADOPTED}/Parakeet_ne'
    if os.path.exists(ad_ck) and time.time() < T_START + (BUDGET_H - 0.15) * 3600:
        stamp = f'{os.path.getsize(ad_ck)}:{int(os.path.getmtime(ad_ck))}'
        stamp_f = f'{onnx_dir}/STAMP'
        if not (os.path.exists(stamp_f) and open(stamp_f).read() == stamp):
            try:
                lib = '/tmp/exportlib'
                sh([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--target', lib,
                    'onnx', 'onnxruntime', 'onnxscript', 'onnx-ir',
                    'flatbuffers', 'coloredlogs', 'humanfriendly'], tries=2)
                tmp_dir = '/tmp/onnx_ne_new'
                shutil.rmtree(tmp_dir, ignore_errors=True)
                env_x = dict(env, PYTHONPATH=lib + os.pathsep + env.get('PYTHONPATH', ''), CUDA_VISIBLE_DEVICES='')
                rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/export_onnx.py', '--base', base,
                                     '--tok', f'{ADOPTED}/tokenizer', '--ckpt', ad_ck, '--out', tmp_dir,
                                     '--source', __BASE_SOURCE__ + ' (CC BY 4.0) fine-tuned for Nepali (parakeet_ne)',
                                     '--verify-data', data, '--verify-n', '30'],
                                    wall_ts=T_START + BUDGET_H * 3600, env=env_x)
                if rc == 0 and os.path.exists(f'{tmp_dir}/encoder.int8.onnx'):
                    shutil.rmtree(onnx_dir, ignore_errors=True)
                    shutil.move(tmp_dir, onnx_dir)
                    open(stamp_f, 'w').write(stamp)
                    rep = json.load(open(f'{onnx_dir}/export_report.json'))
                    res['onnx'] = {'dir': 'adopted/Parakeet_ne', 'verify': {k: v for k, v in rep.get('verify', {}).items() if k != 'rows'}}
                    print('📦 アプリ形式の ONNX 書き出し完了（adopted/Parakeet_ne。本番アプリへの反映はしない）', res['onnx'], flush=True)
                else:
                    print(f'⚠️ ONNX 書き出し失敗 rc={rc} {why}（学習結果には影響なし。次回また試す）', flush=True)
            except Exception as e:
                print('⚠️ ONNX 書き出しで例外（学習結果には影響なし）:', repr(e)[:300], flush=True)
    res['status'] = status
    hist = f'{STORE_OUT}/history.jsonl'
    with open(hist, 'a') as f:
        f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'sha': SHA, 'status': status,
                            'decision': res.get('decision'), 'metrics': res.get('metrics')}, ensure_ascii=False) + '\n')
    res['ok'] = status in ('paused', 'trained', 'evaluated')
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    for f in ('PAUSED', 'DONE'):
        res[f.lower()] = os.path.exists(f'{STATE}/{f}')
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)
sys.exit(0)
'''

NEMO_VERSION = '3.0.0'
# 学習の元にする日本語 Parakeet（どちらも CC BY 4.0, 公開・ログイン不要）。版を固定。asr/BASE の 1 語で選ぶ
BASES = {
    # 仕様書の元モデル（2025-02-18 のコミット）
    'nvidia': ('https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja/resolve/'
               '44edb27eea9317daf89333e75eb830db4b1cc298/parakeet-tdt_ctc-0.6b-ja.nemo'),
    # MagiTranslator アプリの parakeet_ja の中身（nvidia 版を雑音と話し言葉に強く追加学習したもの）
    'dena': ('https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue/resolve/'
             '839ce2508439c6865394a18f0e0899eec925fe3d/parakeet-tdt_ctc-0.6b-ja-dialogue.nemo'),
}
BASE_SOURCES = {'nvidia': 'nvidia/parakeet-tdt_ctc-0.6b-ja', 'dena': 'dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue'}


def base_name() -> str:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'BASE')
    name = open(p).read().split()[0] if os.path.exists(p) else 'nvidia'
    if name not in BASES:
        raise SystemExit(f'asr/BASE が不明: {name}（{list(BASES)}）')
    return name


BASE_URL = BASES['nvidia']  # 互換（手元試験用）
# Stage 1 の学習設定（仕様書 §2 の表どおり。VRAM はユーザー選択で T4 の約15GBまで＝測定で自動決定）
TRAIN_ARGS = ['--epochs', '6', '--train-layers', '6', '--lr-head', '3e-4', '--lr-enc', '3e-5', '--vram-frac', '0.80',
              '--silence-frac', '0.10', '--tts-frac', '0.20', '--val-every', '600', '--save-every', '300', '--workers', '-1']


def _user() -> str:
    u = os.environ.get('KAGGLE_USERNAME', '')
    if not u:
        raise SystemExit('KAGGLE_USERNAME がありません')
    return u


def _write(kdir: str, code: str, meta: dict):
    os.makedirs(kdir, exist_ok=True)
    with open(os.path.join(kdir, 'entry.py'), 'w', encoding='utf-8') as f:
        f.write(code)
    with open(os.path.join(kdir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)


def data_kernel(kdir: str, sha: str):
    u = _user()
    code = DATA_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__INDIC__', INDIC_NE)
    _write(kdir, code, {
        'id': f'{u}/{DATA_SLUG}', 'title': DATA_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [f'{u}/{TRANSLATION_STORE}'], 'competition_sources': [], 'kernel_sources': [], 'model_sources': [],
    })


def gpu_kernel(kdir: str, sha: str, with_store: bool, budget_h: float = 10.8):
    u = _user()
    code = (GPU_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL))
            .replace('__BUDGET_H__', repr(float(budget_h))).replace('__NEMO__', NEMO_VERSION)
            .replace('__BASE_URL__', repr(_base_url())).replace('__BASE_NAME__', repr(base_name()))
            .replace('__BASE_SOURCE__', repr(BASE_SOURCES[base_name()])).replace('__TRAIN_ARGS__', repr(TRAIN_ARGS)))
    _write(kdir, code, {
        'id': f'{u}/{GPU_SLUG}', 'title': GPU_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [f'{u}/{STORE_SLUG}'] if with_store else [], 'competition_sources': [],
        'kernel_sources': [f'{u}/{DATA_SLUG}'], 'model_sources': [],
    })


def _base_url() -> str:
    return BASES[base_name()]


def collect(outdir: str, store_dir: str) -> dict:
    """GPU ノートブックの出力 → 保管場所の新しい中身。成果物が無ければ空のまま（保管場所を上書きしない）。"""
    rp = os.path.join(outdir, 'result.json')
    res = json.load(open(rp)) if os.path.exists(rp) else {'ok': False, 'missing': True}
    src = os.path.join(outdir, 'store')
    if os.path.isdir(src) and os.path.exists(os.path.join(src, 'STORE_ID')):
        import tarfile
        os.makedirs(store_dir, exist_ok=True)
        # 1 ファイルにまとめる（拡張子 .tar だと Kaggle が勝手に展開するため .pack）
        with tarfile.open(os.path.join(store_dir, 'asr_store.pack'), 'w') as t:
            t.add(src, arcname='.')
        meta = {'title': STORE_SLUG, 'id': f'{_user()}/{STORE_SLUG}', 'licenses': [{'name': 'other'}]}
        json.dump(meta, open(os.path.join(store_dir, 'dataset-metadata.json'), 'w'))
        res['store_ready'] = True
    return res


def summarize_data(outdir: str) -> None:
    for name in ('result.json', 'prep_report.json'):
        p = os.path.join(outdir, name)
        if os.path.exists(p):
            print(f'== {name}:', open(p, encoding='utf-8').read()[:3000])
    p = os.path.join(outdir, 'baseline_indicconformer_ne.json')
    if os.path.exists(p):
        d = json.load(open(p, encoding='utf-8'))
        print('比較用 IndicConformer ne（追加学習なし）:',
              json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per'} for k, v in d.items() if k.startswith('eval_')},
                         ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('data-kernel'); a1.add_argument('dir'); a1.add_argument('--sha', required=True)
    a2 = sub.add_parser('gpu-kernel'); a2.add_argument('dir'); a2.add_argument('--sha', required=True)
    a2.add_argument('--with-store', action='store_true'); a2.add_argument('--budget-h', type=float, default=10.8)
    a3 = sub.add_parser('collect'); a3.add_argument('outdir'); a3.add_argument('store_dir')
    a4 = sub.add_parser('summarize-data'); a4.add_argument('outdir')
    a = ap.parse_args()
    if a.cmd == 'data-kernel':
        data_kernel(a.dir, a.sha)
    elif a.cmd == 'summarize-data':
        summarize_data(a.outdir)
        rp = os.path.join(a.outdir, 'result.json')
        ok = os.path.exists(rp) and json.load(open(rp)).get('ok')
        gh = os.environ.get('GITHUB_OUTPUT')
        if gh:  # データ準備が成功したら、そのまま学習へ自動で進む（GPU 枠は学習側の起動前に台帳で確かめる）
            with open(gh, 'a') as f:
                f.write(f'next={"train" if ok else ""}\n')
    elif a.cmd == 'gpu-kernel':
        gpu_kernel(a.dir, a.sha, a.with_store, a.budget_h)
    else:
        res = collect(a.outdir, a.store_dir)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        nxt = ''
        if res.get('status') == 'paused' or res.get('train_status') == 'paused':
            nxt = 'train'
        elif res.get('train_status') == 'trained' and res.get('status') != 'evaluated':
            nxt = 'train'  # 学習は終わったが評価の時間が足りなかった → 次の実行で評価だけ行う（DONE があるので学習はしない）
        gh = os.environ.get('GITHUB_OUTPUT')
        if gh:
            with open(gh, 'a') as f:
                f.write(f'next={nxt}\nstore_ready={"1" if res.get("store_ready") else ""}\n')


if __name__ == '__main__':
    main()
