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
import glob
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO_URL = 'https://github.com/ichirocc/ColabMagi.git'


def progress_all(store_dir):
    """保管場所の中の学習の進み具合（state* フォルダごと）。回収側が「巻き戻していないか」を確かめるのに使う。"""
    out = {}
    for sd in sorted(glob.glob(f'{store_dir}/state*')):
        if not os.path.isdir(sd):
            continue
        # 判定が済んだ段（GATED）は、続きの保存を消してあることがある。「保存がまだ無い」とは数えない（数えると巻き戻しに見える）
        p = {'gs': -1, 'layers': 0, 'status': '', 'data_id': '', 'has_ckpt': os.path.exists(f'{sd}/last.ckpt') or os.path.exists(f'{sd}/GATED')}
        try:
            st = json.load(open(f'{sd}/train_state.json'))
            p['gs'] = int(st.get('gs', -1))
            lc = st.get('layers_changed') or {}  # 学習する層を増やした・崩れてやり直した区切り（gs は 0 から数え直す。後の区切りほど大きい数にする）
            p['layers'] = int(lc.get('to', 0)) + int(lc.get('calm', 0))
        except Exception:
            pass
        for m in ('PAUSED', 'DONE'):
            if os.path.exists(f'{sd}/{m}'):
                p['status'] = m.lower()
                try:
                    p['gs'] = max(p['gs'], int(open(f'{sd}/{m}').read().strip() or -1))
                except ValueError:
                    pass
        if os.path.exists(f'{sd}/DATA_ID'):
            p['data_id'] = open(f'{sd}/DATA_ID').read().strip()
        out[os.path.basename(sd)] = p
    return out


NEMO_VERSION = '3.0.0'
# 学習の元にするモデル（どれも公開・ログイン不要）。版を固定。asr/BASE の 1 語で選ぶ（環境変数 ASR_BASE があれば、そちら。試しのため）
BASES = {
    # 仕様書の元モデル（2025-02-18 のコミット。日本語、CC BY 4.0）
    'nvidia': ('https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja/resolve/'
               '44edb27eea9317daf89333e75eb830db4b1cc298/parakeet-tdt_ctc-0.6b-ja.nemo'),
    # MagiTranslator アプリの parakeet_ja の中身（nvidia 版を雑音と話し言葉に強く追加学習したもの。CC BY 4.0）
    'dena': ('https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue/resolve/'
             '839ce2508439c6865394a18f0e0899eec925fe3d/parakeet-tdt_ctc-0.6b-ja-dialogue.nemo'),
    # もとからネパール語のモデル（AI4Bharat、MIT）。場所と、読める形への直し方は asr/indic.py
    'indic': '',
}
BASE_SOURCES = {'nvidia': 'nvidia/parakeet-tdt_ctc-0.6b-ja (CC BY 4.0)', 'dena': 'dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue (CC BY 4.0)',
                'indic': 'ai4bharat/indicconformer_stt_ne_hybrid_rnnt_large (MIT)'}


def base_name() -> str:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'BASE')
    name = os.environ.get('ASR_BASE') or (open(p).read().split()[0] if os.path.exists(p) else 'nvidia')
    if name not in BASES:
        raise SystemExit(f'asr/BASE が不明: {name}（{list(BASES)}）')
    return name


# もとからネパール語のモデルは、進め方が違う:
#   ・短い読み上げ（OpenSLR54、151 時間）が中心の土台の学習（Stage 1）は飛ばす。もう覚えているため（学習に使っていない話者の声でも、
#     文字の誤りは 2.29%。FLEURS は 7.7%）。仕上げの段（Stage 3）から始め、全部の層を学ぶ
#   ・学習前のモデルを「今の採用モデル」として測っておく。学習した結果は、それに勝ったときだけ入れ替える
#   ・保管場所を分ける（日本語のモデルから学んだ途中の学習は、そのまま残る。戻すときは asr/BASE を書き換えるだけ）
NATIVE = base_name() == 'indic'
FULL_LAYERS = 17 if NATIVE else 24


def fetch_base(out: str) -> None:
    """asr/BASE で選んだ元モデルを、NeMo が読める 1 つのファイルとして out に置く。"""
    if NATIVE:
        subprocess.check_call([sys.executable, '-u', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'indic.py'), '--out', out])
    else:
        subprocess.check_call(['curl', '-sSL', '--fail', '--retry', '3', '-o', out, BASES[base_name()]])


DATA_SLUG = 'magi-asr-ne-data'
GPU_SLUG = 'magi-asr-ne-gpu'
CPU_SLUG = 'magi-asr-ne-cpu'  # 誤りの書き出し（CPU。GPU 枠を使わない）
RL_SLUG = 'magi-asr-ne-rl'    # Stage 3（仕上げ・強化学習）用のデータ作り（CPU）。データ準備（magi-asr-ne-data）とは別の出力
EXTRA_SLUG = 'magi-asr-ne-extra'  # 12 秒を超えて使っていなかった録音を切り分けた学習データ（CPU。long_clips.py）と、数を言う声（num_data.py）
TALK_SLUG = 'magi-asr-ne-talk'  # 本物のふだんの話し声（CPU。talk_data.py）
VOTE_SLUG = 'magi-asr-ne-vote'  # その正解文を、3 つのモデルの多数決で選び直したもの（CPU。vote_data.py）
HUMAN_SLUG = 'magi-asr-ne-human'  # それに、人が書き起こした講義と国会の声を足したもの（CPU。human_data.py）
SMALL_SLUG = 'magi-asr-ne-human-small'  # その小さな版（human_data.py の --minutes で、短い時間で作る）。小さく試す学習（s3t）のため
LEARN_SLUG = 'magi-asr-ne-learn'  # 上のどちらかに、台本を訳した文の機械の声を添えたもの（CPU。script_data.py）。学習にはこれを添付する
SCRIPT_DATA = 'magi-asr-ne-script'  # その文（非公開のデータセット。文は暗号化して届ける。.github/workflows/asr-script.yml）
VOICES_DATA = 'magi-asr-ne-voices'  # 持ち主が自分で受け取って置いた、IndicVoices の声（非公開。notebooks/ne_voices_in.ipynb）
STORE_SLUG = 'magi-asr-store-indic' if NATIVE else 'magi-asr-store'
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
    shutil.rmtree(f'{W}/code', ignore_errors=True)  # 同じ Colab で 2 回目の実行（前のコードが残っていると clone が失敗する）
    sh(['git', 'clone', '-q', __REPO__, f'{W}/code'])
    subprocess.check_call(['git', '-C', f'{W}/code', 'checkout', '-q', SHA])
    sys.path.insert(0, f'{W}/code')


__PROGRESS_ALL__


def supervise(cmd, wall_ts, hb='', hb_stale_s=2700, idle_s=3600, env=None):
    """子プロセスを見張る。12時間より前の非常ブレーキ（wall_ts）・heartbeat が hb_stale_s 秒止まる（DDP の
    相互待ちで CPU だけ回る固まり方も拾う）・出力が idle_s 秒ない、のどれかで打ち切る。"""
    import threading
    if hb and os.path.exists(hb):  # 前の子プロセスの古い印を残すと、始めた直後に「固まった」と数えて止めてしまう
        os.remove(hb)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         errors='replace', start_new_session=True, env=env)
    last = {'t': time.time()}

    def pump():
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); last['t'] = time.time()
    threading.Thread(target=pump, daemon=True).start()
    import signal
    reason = 'ok'
    try:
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
            try:
                os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=120)
            except Exception:
                os.killpg(p.pid, signal.SIGKILL)
            break
        rc = p.wait()
        if rc == -9 and reason == 'ok':
            print('⚠️ [番犬] 機械に強制終了されました（ふつうは RAM 不足）', flush=True)
    finally:  # 子が残していった孫プロセス（DDP の相手の rank など）も片付ける（GPU メモリを握ったまま次に進まない）。
        try:  # Colab で ⏹ を押したとき（KeyboardInterrupt）も、学習の子を残さない（次の実行と GPU を取り合う）
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    return rc, reason
'''

def with_args(args: list, more: dict) -> list:
    """学習の設定の並び args のうち、more にある項目を置き換える（無ければ足す）。"""
    out = list(args)
    for k, v in more.items():
        if k in out:
            out[out.index(k) + 1] = v
        else:
            out += [k, v]
    return out


COMMON = COMMON.replace('__PROGRESS_ALL__', inspect.getsource(progress_all).rstrip() + '\n\n\n' + inspect.getsource(with_args).rstrip())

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

NEMO_ON_GPU = r'''    # Kaggle の torch / torchaudio はそのまま（GPU 版。上書きすると CUDA と合わなくなる）。NeMo はそれに合わせて入れる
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
    def trial():  # GPU の上で、損失と最適化を 1 回だけ試す
        try:
            return subprocess.run([sys.executable, '-u', f'{W}/code/asr/gpu_smoke.py'], timeout=900).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    try:  # 1) 今の torch のまま NeMo を入れる（速い）
        sh([sys.executable, '-m', 'pip', 'install', '-q', '-c', '/tmp/constraints.txt',
            'nemo_toolkit[asr]==__NEMO__', 'bitsandbytes', 'soundfile', 'scipy'], tries=2)
        subprocess.check_call(check)
        if not trial():
            raise RuntimeError('GPU の試運転に失敗')
    except Exception as e:  # 2) 合わなければ、動いた実績のある組み合わせで入れ直す（1 回の pip で）。2.11 = Kaggle の GPU、2.9 = 手元の CPU
        proven = (['torch==2.9.*', 'torchaudio==2.9.*', 'torchvision==0.24.*'] if any(p.startswith('torch==2.11.') for p in pins) else
                  ['--extra-index-url', 'https://download.pytorch.org/whl/cu130', 'torch==2.11.0+cu130', 'torchaudio==2.11.0+cu130', 'torchvision==0.26.0+cu130'])
        print('⚠️ 今の torch では学習の部品が動かないので入れ直します:', proven[-3:], repr(e)[:200], flush=True)
        sh([sys.executable, '-m', 'pip', 'install', '-q', *proven,
            'nemo_toolkit[asr]==__NEMO__', 'bitsandbytes', 'soundfile', 'scipy'], tries=2)
        subprocess.check_call(check)
        if not trial():
            print('⚠️ 入れ直しても GPU の試運転に失敗しました。このまま学習を始めてみます', flush=True)
'''

GPU_ENTRY = COMMON + r'''
BUDGET_H = __BUDGET_H__
EXPECT_STORE = __EXPECT_STORE__     # True: 保管場所に前回の続きがあるはず（無ければ最初からやり直さずに止める）
NATIVE = __NATIVE__                 # 元モデルが、もとからネパール語のモデルか（進め方の違いは kaggle_asr.py の NATIVE の説明）
GATE_H = 0.4 if NATIVE else 0.75    # 仕上げの段の判定（2 モデル × 評価セット全部）に残す時間。もとからネパール語のモデルは小さく、L4 で 3 分だった（12-23）
FULL, FULL_ARGS, S3_ARGS, START_MIX = __FULL__  # 全部の層の数 / 全部の層を学ぶ段の設定 / これから学ぶ仕上げの段の設定 / その出発点の混ぜ方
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
    if EXPECT_STORE and not prev:
        # 保管場所があるのに読めないまま進むと「最初から学習 → その結果で保管場所を上書き」になり、前回までの学習が消える
        raise RuntimeError('保管場所 __STORE__ が添付されていません（前回の続きが読めないので、最初からやり直さずに止めます）')
    if prev:
        import tarfile
        with tarfile.open(prev[0]) as t:
            t.extractall(STORE_OUT, filter='fully_trusted')  # 自分の保管場所（private）
        print('⏯️ 前回の保管場所:', sorted(os.listdir(STORE_OUT)), '/ state:', sorted(os.listdir(STATE)) if os.path.isdir(STATE) else '-')
    res['prev_progress'] = progress_all(STORE_OUT)  # 始めた時点の進み具合（回収側が今の保管場所と照合する）
    gen0 = int(open(f'{STORE_OUT}/STORE_GEN').read().strip() or 0) if os.path.exists(f'{STORE_OUT}/STORE_GEN') else 0
    res['prev_gen'] = gen0
    json.dump({'gen': gen0, 'progress': res['prev_progress']}, open(f'{STORE_OUT}/PREV.json', 'w'))
    open(f'{STORE_OUT}/STORE_GEN', 'w').write(str(gen0 + 1))
    print('進み具合（開始時）:', json.dumps(res['prev_progress'], ensure_ascii=False), '/ 世代', gen0, flush=True)
    data = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/train_real.jsonl', recursive=True)]
    assert data, 'データ準備の出力（magi-asr-ne-data）が添付されていません'
    data = data[0]
    rl = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/rl_pos.jsonl', recursive=True)]
    assert rl or not NATIVE, '仕上げの学習用データ（magi-asr-ne-rl）が添付されていません（もとからネパール語のモデルは、これで学ぶ）'
    # 音声（shards/）は添付データセット（ネットワーク越しのマウント）から、ノートブックのローカルディスクへ展開して読む（§2 ローカルドライブ展開）
    need = sum(os.path.getsize(p) for p in glob.glob(f'{data}/**', recursive=True) if os.path.isfile(p))
    free = shutil.disk_usage('/tmp').free
    print(f'データ {need / 1e9:.1f}GB / ローカルディスク空き {free / 1e9:.1f}GB', flush=True)
    if os.stat(data).st_dev == os.stat('/tmp').st_dev:  # Colab: 取り込んだ時点でもうローカルディスクにある
        print('📦 データはローカルディスクにあるので、そのまま読みます', flush=True)
    elif free > need + 8e9:
        t0 = time.time()
        shutil.copytree(data, '/tmp/asr_data', dirs_exist_ok=True)
        data = '/tmp/asr_data'
        print(f'📦 ローカルディスクへ展開しました（{time.time() - t0:.0f} 秒）', flush=True)
    else:
        print('⚠️ ローカルディスクが足りないので、添付データセットから直接読みます', flush=True)
    # RAM に余裕があれば、音声を裏で一度読んでおく（OS のページキャッシュに載り、1 周目から読み込み待ちが消える。Colab の L4 は RAM 約 53GB）
    try:
        avail = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) * 1024
        if avail > need * 1.6 + 8e9:
            import threading
            def _warm(files=sorted(glob.glob(f'{data}/shards/*'))):
                t0 = time.time()
                for fp in files:
                    with open(fp, 'rb') as f:
                        while f.read(64 << 20):
                            pass
                print(f'🧠 音声 {need / 1e9:.1f}GB を RAM に先読みしました（{time.time() - t0:.0f} 秒）', flush=True)
            threading.Thread(target=_warm, daemon=True).start()
        else:
            print(f'RAM 空き {avail / 1e9:.1f}GB → 先読みはしません', flush=True)
    except Exception as e:  # noqa: BLE001
        print('先読みを見送り:', repr(e)[:120], flush=True)
    rep = json.load(open(f'{data}/prep_report.json'))
    data_id = rep.get('finished', '') + '|base=' + __BASE_NAME__  # 元モデルが変わっても途中の ckpt は使わない
    old_id = open(f'{STATE}/DATA_ID').read().strip() if os.path.exists(f'{STATE}/DATA_ID') else ''
    if old_id and old_id != data_id:
        print('ℹ️ データか元モデルが変わったので、途中のチェックポイントは使いません（採用モデルは残す）', old_id, '->', data_id)
        shutil.rmtree(STATE); os.makedirs(STATE)
    open(f'{STATE}/DATA_ID', 'w').write(data_id)
    open(f'{STORE_OUT}/STORE_ID', 'w').write('magi-asr-store')
    # トークナイザも保管場所へ（データ準備の出力が失われても、途中のチェックポイントが読めるように。CPU の評価でも使う）
    shutil.copytree(f'{data}/tokenizer', f'{STORE_OUT}/tokenizer', dirs_exist_ok=True)
''' + NEMO_ON_GPU + r'''    # 保存済みラベルの直し表（語の途中で切れた正解を戻す）。作れなくても規則だけで大半は直る
    try:
        subprocess.call([sys.executable, '-u', f'{W}/code/asr/label_fix.py', '--out', '/tmp/label_fix.json'], timeout=900)
    except Exception as e:
        print('⚠️ 直し表を作れませんでした:', repr(e)[:200], flush=True)
    os.environ['ASR_LABEL_FIX'] = '/tmp/label_fix.json'
    # もとからネパール語のモデル（0.5GB）は、作者の置き場所が止まっても続けられるように、保管場所にも残す
    base = f'{STORE_OUT}/base.nemo' if NATIVE else '/tmp/base_' + __BASE_NAME__ + '.nemo'
    if not os.path.exists(base):
        sh([sys.executable, '-u', f'{W}/code/asr/kaggle_asr.py', 'base', base + '.part'])
        os.replace(base + '.part', base)
    ngpu = int(subprocess.run([sys.executable, '-c', 'import torch;print(torch.cuda.device_count())'], capture_output=True, text=True).stdout.strip() or 0)
    flags = f'{STATE}/FLAGS.json'
    fl = json.load(open(flags)) if os.path.exists(flags) else {}
    if fl.get('sha') != SHA:  # 「1 枚で続ける」「NaN の回数」は同じコードの間だけ引き継ぐ（直した後の実行は 2 枚からやり直す。
        fl = {'sha': SHA}       # 12-20: 別の不具合で落ちた実行の no_ddp が残り、直した後も 1 枚で動いた）
    devices = 1 if fl.get('no_ddp') else max(1, ngpu)
    hb = '/tmp/asr_heartbeat'
    deadline = T_START + (BUDGET_H - 0.45) * 3600  # 最後の約27分は評価ゲート用に残す
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1')
    dv = {'n': devices}

    def train_loop(sdir, targs, dl):
        """学習を見張りながら動かす（OOM → バッチ半分、NaN → やり直し、固まり → 1 枚）。'trained' / 'paused' / 'failed' を返す。"""
        status, fails = 'failed', 0  # fails = 原因不明で続けて落ちた回数
        for attempt in range(8):
            if os.path.exists(f'{sdir}/DONE'):
                status = 'trained'; break
            for m in ('PAUSED', 'OOM', 'NAN', 'PLATEAU', 'DIVERGED'):  # 前の回の印。残すと、学習が始まる前に落ちたのに「保存して止めた」と数える
                if os.path.exists(f'{sdir}/{m}'):
                    os.remove(f'{sdir}/{m}')
            cmd = [sys.executable, '-u', f'{W}/code/asr/train_asr.py', '--data', data, '--base', base, '--ckpt-dir', sdir,
                   '--deadline', str(dl), '--devices', str(dv['n']), '--heartbeat', hb] + targs
            rc, why = supervise(cmd, wall_ts=dl + 0.25 * 3600, hb=hb, env=env)
            print(f'学習プロセス終了 rc={rc} 理由={why}（{attempt + 1} 回目）', flush=True)
            pl_f, dv_f, done_f = f'{sdir}/PLATEAU', f'{sdir}/DIVERGED', f'{sdir}/DONE'
            if os.path.exists(done_f) or os.path.exists(pl_f) or os.path.exists(dv_f):
                # 最後まで学んだ・頭打ち・悪化（ユーザー決定 12-22: 上 12 層で検証 CER 20% を切れなければ全 24 層。崩れたら最良に戻す）。
                # 大きい GPU では 1 周のステップ数が減り、頭打ちの判定（検証 8 回以上）より先に全周が終わる → 「最後まで学んだ」も同じ扱い
                layers = int(targs[targs.index('--train-layers') + 1]) if '--train-layers' in targs else 6
                try:
                    best = json.load(open(f'{sdir}/train_state.json')).get('best_val') or 1.0
                except Exception:
                    best = 1.0
                how = 'diverged' if os.path.exists(dv_f) else 'plateau' if os.path.exists(pl_f) else 'finished'
                for f in (pl_f, dv_f, done_f):
                    if os.path.exists(f):
                        os.remove(f)
                if (how == 'diverged' and layers >= FULL and (os.path.exists(f'{STATE}/best.ckpt') if sdir == STATE else not good_best(sdir))
                        and not os.path.exists(f'{sdir}/CALM')):
                    calm_down(sdir)
                    targs[:] = calmer(targs, sdir)
                    print(f'🔁 全 {FULL} 層の学習が崩れたので、{"最良（CER %.1f%%）" % (best * 100) if sdir == STATE else "採用中のモデル"}の重みから、'
                          '学習率を約 3 分の 1 にして 1 回だけやり直します', flush=True)
                    if time.time() < dl - 1800:
                        fails = 0
                        continue
                    status = 'paused'; break
                if how != 'diverged' and layers < FULL and best > 0.20 and sdir == STATE:
                    open(f'{STATE}/LAYERS', 'w').write(str(FULL))  # FLAGS はコードが変わると消すので別ファイルに残す
                    targs[:] = layer_args(targs, FULL)
                    print(f'🔁 上 {layers} 層の学習が{"頭打ち" if how == "plateau" else "最後まで終了"}（最良 CER {best * 100:.1f}% > 20%）→ 全 {FULL} 層に切り替えて続けます', flush=True)
                    if time.time() < dl - 1800:
                        fails = 0
                        continue
                    print(f'⏸️ 残り時間が少ないので、全 {FULL} 層の学習は次の実行で始めます', flush=True)
                    status = 'paused'; break
                # 全部の層まで終わった・悪化した・線を切った: 学習はここまで。最良（best.ckpt。悪化した区切りでは上書きされない）で判定へ
                print({'plateau': '⏹️ 頭打ち', 'diverged': '↩️ 悪化したので止めました', 'finished': '✅ 最後まで学習しました'}[how]
                      + f'（上 {layers} 層・最良 CER {best * 100:.1f}%）→ 最良で判定へ', flush=True)
                open(done_f, 'w').write(how)
                status = 'trained'; break
            if os.path.exists(f'{sdir}/PAUSED') or why == 'wall':
                status = 'paused'; break
            if rc == 76 or os.path.exists(f'{sdir}/OOM'):  # OOM → バッチを半分にして続きから（2 枚のまま）
                st = json.load(open(f'{sdir}/train_state.json'))
                st['batch_sec'] = max(24.0, st.get('batch_sec', 240) / 2)
                json.dump(st, open(f'{sdir}/train_state.json', 'w'))
                print('💥 OOM → 1 枚あたり', st['batch_sec'], '秒に縮めて再開', flush=True)
                continue
            if rc == 77 or os.path.exists(f'{sdir}/NAN'):  # NaN/inf で止めた → 最後の正常な last.ckpt から 1 回だけやり直す
                nan_n = fl.get('nan_restarts', 0) + 1
                fl['nan_restarts'] = nan_n; json.dump(fl, open(flags, 'w'))
                print(f'🛑 学習が NaN/inf で止まりました（{nan_n} 回目）', flush=True)
                if nan_n <= 2 and time.time() < dl:
                    continue
                status = 'failed'; break
            fails += 1
            if (why == 'freeze' or fails >= 2) and dv['n'] > 1:  # 2 枚の同期で固まった・原因不明で続けて落ちた → 1 枚で続ける
                fl['no_ddp'] = True; json.dump(fl, open(flags, 'w')); dv['n'], fails = 1, 1
                print('🧊 2 枚の学習が固まったので 1 枚に切り替えて続きから', flush=True)
                continue
            if time.time() > dl:
                status = 'paused'; break
            if fails >= 2:
                break  # 2 回続けて原因不明の失敗 → 止める（ログを見て直す）
        return status

    def calm_down(sdir):
        """崩れた続き（last.ckpt）とこの区切りの記録を捨てる。次の学習は、土台の段では best.ckpt、仕上げの段では採用モデルの重みから
        始まる（train_asr.py）。1 回だけの印を残す"""
        open(f'{sdir}/CALM', 'w').write('1')
        st = {k: v for k, v in json.load(open(f'{sdir}/train_state.json')).items() if k not in ('phase_vals', 'sched')}
        json.dump({**st, 'layers_changed': {'from': FULL, 'to': FULL, 'calm': 1}}, open(f'{sdir}/train_state.json', 'w'))
        for p in glob.glob(f'{sdir}/layers*_last.ckpt') + [f'{sdir}/last.ckpt']:
            if os.path.exists(p):
                os.remove(p)

    def good_best(sdir):
        """仕上げの段に、始まりより（誤差の幅を超えて）悪くない最良の重みがあるか。あれば、そのあと崩れても学び直さず、それで判定へ進む
        （学び直しは 1 時間ほどの GPU を使う。始めから悪くなったときだけにする）"""
        try:
            st = json.load(open(f'{sdir}/train_state.json'))
            return os.path.exists(f'{sdir}/best.ckpt') and st['best_val'] <= 1.02 * st['start_val']
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def calmer(targs, sdir):  # 一度崩れた段は、エンコーダの学習率を 3 割に
        if not os.path.exists(f'{sdir}/CALM'):
            return targs
        return with_args(targs, {'--lr-enc': f"{float(targs[targs.index('--lr-enc') + 1]) * 0.3:g}"})

    def layer_args(targs, n):
        return calmer(with_args(targs, {'--train-layers': str(n), **(FULL_ARGS if n >= FULL else {})}), STATE)

    if NATIVE and not os.path.exists(f'{ADOPTED}/model.ckpt'):
        print('📏 学習前のモデルを測って、「今の採用モデル」にします（学習した結果は、これに勝ったときだけ入れ替える）', flush=True)
        rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/eval_asr.py', '--data', data, '--base', base, '--model', 'base:',
                             '--save', f'{ADOPTED}/model.ckpt', '--out', f'{ADOPTED}/eval.json'], wall_ts=deadline, env=env)
        if rc != 0:
            raise RuntimeError(f'学習前のモデルを測れませんでした rc={rc} {why}')
        shutil.copytree(f'{data}/tokenizer', f'{ADOPTED}/tokenizer', dirs_exist_ok=True)
    if NATIVE and not os.path.exists(f'{STATE}/GATED'):  # 土台の学習は飛ばす（理由は kaggle_asr.py の NATIVE の説明）
        for f, x in (('DONE', 'skipped'), ('GATED', json.dumps({'adopt': False, 'reason': '土台の学習は飛ばす'}, ensure_ascii=False))):
            open(f'{STATE}/{f}', 'w').write(x)

    targs_s1 = list(__TRAIN_ARGS__)
    ex = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/train_extra.jsonl', recursive=True)]
    extra = []  # 12 秒を超えて使っていなかった録音を切り分けたもの（magi-asr-ne-extra）。無ければ無しで進む
    if ex:
        if os.stat(ex[0]).st_dev != os.stat('/tmp').st_dev:
            ex[0] = shutil.copytree(ex[0], '/tmp/asr_extra', dirs_exist_ok=True)
        extra = ['--extra-data', ex[0]]
        targs_s1 += extra
    count = f'{ex[0]}/count' if ex and os.path.exists(f'{ex[0]}/count/count_report.json') else ''  # 数を言う声と、数の評価セット
    if not count and any('--count-max' in more for _, more in S3_ARGS):
        raise RuntimeError('数の学習データ（magi-asr-ne-extra の count）がありません')
    count_args = ['--count-data', count] if count else []
    tk = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/train_talk.jsonl', recursive=True)]
    talk_args = []  # 本物のふだんの話し声（magi-asr-ne-talk）
    if tk:
        if os.stat(tk[0]).st_dev != os.stat('/tmp').st_dev:
            tk[0] = shutil.copytree(tk[0], '/tmp/asr_talk', dirs_exist_ok=True)
        talk_args = ['--talk-data', tk[0]]
    elif any('--count-max' in more for _, more in S3_ARGS):
        raise RuntimeError('本物の話し声（magi-asr-ne-human）がありません')
    if os.path.exists(f'{STATE}/LAYERS'):
        targs_s1 = layer_args(targs_s1, int(open(f'{STATE}/LAYERS').read().strip()))
    status = train_loop(STATE, targs_s1, deadline)
    res['train_status'] = status
    if (status == 'trained' and os.path.exists(f'{STATE}/best.ckpt') and not os.path.exists(f'{STATE}/GATED')
            and time.time() < T_START + (BUDGET_H - 0.3) * 3600):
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
            open(f'{STATE}/GATED', 'w').write(json.dumps(ev['decision'], ensure_ascii=False))  # 判定は 1 回だけ（次回以降は Stage 3 へ）
            status = 'evaluated'
    # ---- Stage 3（仕上げ）: 3a = 新しい介護の文と「何も書かない」音での追加学習 → 3b = 報酬つきの学習（§4.3）。
    # それぞれ別の保存場所（state_s3a / state_s3b）で、Stage 1 の採用モデルから出発し、合否判定（悪化なら自動で元のまま）を通す。
    # 判定では、前の採用モデルも新しい評価セット（介護文・短い語・日本語・雑音）で測り直して比べる
    res['stage3'] = {}
    if rl and os.path.exists(f'{ADOPTED}/model.ckpt') and os.path.exists(f'{STATE}/DONE'):
        rl = rl[0]
        rl_id = json.load(open(f'{rl}/rl_report.json')).get('finished', '') + '|' + data_id
        if count:
            rl_id += '|' + json.load(open(f'{count}/count_report.json'))['finished']
        if talk_args:
            rl_id += '|' + json.load(open(f'{talk_args[1]}/talk_report.json'))['finished']
        if shutil.disk_usage('/tmp').free > 12e9:
            shutil.copytree(rl, '/tmp/asr_rl', dirs_exist_ok=True)
            rl = '/tmp/asr_rl'
        # Kaggle の保存場所は 20GB まで。判定が済んだ学習の続き（全 24 層で約 3.6GB）を残したままだと、仕上げの段の保存が入らない
        old_last = f'{STATE}/last.ckpt'
        if os.path.exists(f'{STATE}/GATED') and os.path.exists(old_last) and shutil.disk_usage(STORE_OUT).free < 14e9:
            os.remove(old_last)
            print('🧹 ディスクが狭いので、判定が済んだ学習の続きの保存を消しました（最良の重みは残す）', flush=True)
        for name, more in S3_ARGS:
            S3 = f'{STORE_OUT}/state_{name}'
            os.makedirs(S3, exist_ok=True)
            old3 = open(f'{S3}/DATA_ID').read().strip() if os.path.exists(f'{S3}/DATA_ID') else ''
            if old3 and old3 != rl_id:
                shutil.rmtree(S3); os.makedirs(S3)
            open(f'{S3}/DATA_ID', 'w').write(rl_id)
            if os.path.exists(f'{S3}/GATED'):
                res['stage3'][name] = 'done'
                continue
            if time.time() > T_START + (BUDGET_H - GATE_H - 0.45) * 3600:
                res['stage3'][name] = 'no_time'; status = 'paused'
                break
            dl3 = T_START + (BUDGET_H - GATE_H) * 3600
            start = f'{ADOPTED}/model.ckpt'
            if name in START_MIX:  # 保管場所の 2 つの重みを混ぜたものから始める（名前の付け方は mix_eval.py と同じ）
                *pair, share = START_MIX[name]
                start = '/tmp/start_mix.ckpt'
                files, more_base = {k: f"{ADOPTED}/{'' if k == 'model' else 'model_'}{k}.ckpt" for k in pair}, []
                if 'kriti' in pair:  # 公開のモデル（asr/kriti.py）。学習していない入口の層まで違うので、足りない所は元のモデルから取って混ぜる
                    files['kriti'], more_base = '/tmp/kriti.ckpt', ['--base', base]
                    sh([sys.executable, '-u', f'{W}/code/asr/kriti.py', '--out', files['kriti']])
                if 'ailab' in pair:  # 公開のモデルの、声を読む側だけ
                    files['ailab'], more_base = '/tmp/ailab.ckpt', ['--base', base]
                    sh([sys.executable, '-u', f'{W}/code/asr/kriti.py', '--ailab', '--out', files['ailab']])
                sh([sys.executable, '-u', f'{W}/code/asr/mix_eval.py', 'blend', *[files[k] for k in pair], '--x', str(share), '--out', start, *more_base], tries=1)
            targs = ['--vram-frac', '0.80', '--val-every', '400', '--save-every', '200', '--workers', '-1',
                     '--rl-data', rl, '--init-from', start] + extra + count_args + talk_args + more
            st3 = train_loop(S3, calmer(targs, S3), dl3)
            print(f'Stage 3 {name}: 学習 {st3}', flush=True)
            res['stage3'][name] = st3
            if st3 != 'trained':
                status = 'paused' if st3 == 'paused' else 'failed'
                break
            if not os.path.exists(f'{S3}/best.ckpt'):
                shutil.copy(f'{S3}/last.ckpt', f'{S3}/best.ckpt')
            cand3, prev3 = f'{STORE_OUT}/eval_{name}.json', f'{STORE_OUT}/eval_{name}_prev.json'
            rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/eval_asr.py', '--data', data, '--base', base, '--rl-data', rl,
                                 '--model', f'nemo:{S3}/best.ckpt', '--out', cand3,
                                 '--prev-model', f'nemo:{ADOPTED}/model.ckpt', '--prev-out', prev3] + count_args,
                                wall_ts=T_START + BUDGET_H * 3600, env=env)
            if rc != 0 or not os.path.exists(cand3):
                print(f'⚠️ Stage 3 {name}: 判定が終わりませんでした rc={rc} {why}（次回やり直す）', flush=True)
                res['stage3'][name] = 'gate_pending'; status = 'paused'
                break
            ev3 = json.load(open(cand3))
            res['stage3'][name] = ev3['decision']
            if ev3['decision']['adopt']:
                shutil.copy(f'{ADOPTED}/model.ckpt', f'{ADOPTED}/model_before_{name}.ckpt')  # 1 つ前を残す（手で戻せるように）
                shutil.copy(f'{S3}/best.ckpt', f'{ADOPTED}/model.ckpt')
                shutil.copy(cand3, f'{ADOPTED}/eval.json')
                print(f'✅ Stage 3 {name}: 採用（本番アプリへの反映はしない）', ev3['decision']['reason'], flush=True)
            else:
                # 本物の会話の声は、この判定では測っていない。重みは残し、asr/mix_eval.py が本物の声で測って、使うかどうかを決める
                shutil.copy(f'{S3}/best.ckpt', f'{ADOPTED}/model_trained_{name}.ckpt')
                print(f'↩️ Stage 3 {name}: 不採用（前の採用モデルのまま。重みは残します）:', ev3['decision']['reason'], flush=True)
            open(f'{S3}/GATED', 'w').write(json.dumps(ev3['decision'], ensure_ascii=False))
            for f in ('last.ckpt', 'best.ckpt'):  # 判定が済んだ段の重みは保管場所から外す（1 つ約 2GB。採用ぶんは adopted/ にある）
                if os.path.exists(f'{S3}/{f}'):
                    os.remove(f'{S3}/{f}')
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
                                     '--source', __BASE_SOURCE__ + ' fine-tuned for Nepali (parakeet_ne)',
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
    try:
        res['progress'] = progress_all(STORE_OUT)
    except Exception as e:
        res['progress_error'] = repr(e)[:200]
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)
sys.exit(0)
'''

NEMO_ON_CPU = r'''    import importlib.metadata as md
    pins = []
    for p in ('torch', 'torchaudio', 'torchvision'):
        try:
            pins.append(f'{p}=={md.version(p)}')
        except md.PackageNotFoundError:
            pass
    open('/tmp/constraints.txt', 'w').write('\n'.join(pins) + '\n')
    print('固定:', pins)
    check = [sys.executable, '-c', 'import nemo.collections.asr, torch; print("nemo", __import__("nemo").__version__, "torch", torch.__version__)']
    try:
        sh([sys.executable, '-m', 'pip', 'install', '-q', '-c', '/tmp/constraints.txt',
            'nemo_toolkit[asr]==__NEMO__', 'soundfile', 'scipy', 'onnx-asr', 'onnxruntime'], tries=2)
        subprocess.check_call(check)
    except Exception as e:
        print('⚠️ Kaggle の torch では NeMo が動かないので torch 2.9 系で入れ直します:', repr(e)[:200], flush=True)
        sh([sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.9.*', 'torchaudio==2.9.*', 'torchvision==0.24.*',
            'nemo_toolkit[asr]==__NEMO__', 'soundfile', 'scipy', 'onnx-asr', 'onnxruntime'], tries=2)
        subprocess.check_call(check)
'''

CPU_ENTRY = COMMON + r'''
MINE_ARGS = __MINE_ARGS__
CKPT_NAME = __CKPT_NAME__
try:
    os.makedirs(W, exist_ok=True)
    clone()
    packs = glob.glob('/kaggle/input/**/asr_store.pack', recursive=True)
    assert packs, '保管場所 __STORE__ が添付されていません'
    import tarfile
    ST = '/tmp/asr_store'  # 読むだけ（このノートブックの出力には入れない＝保管場所を書き換えない）
    with tarfile.open(packs[0]) as t:
        t.extractall(ST, filter='fully_trusted')
    res['progress'] = progress_all(ST)
    print('保管場所:', sorted(os.listdir(ST)), json.dumps(res['progress'], ensure_ascii=False), flush=True)
    data = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/train_real.jsonl', recursive=True)]
    assert data, 'データ準備の出力（magi-asr-ne-data）が添付されていません'
    data = data[0]
''' + NEMO_ON_CPU + r'''    # 保存済みラベルの直し表（語の途中で切れた正解を戻す）。作れなくても規則だけで大半は直る
    try:
        subprocess.call([sys.executable, '-u', f'{W}/code/asr/label_fix.py', '--out', '/tmp/label_fix.json'], timeout=900)
    except Exception as e:
        print('⚠️ 直し表を作れませんでした:', repr(e)[:200], flush=True)
    os.environ['ASR_LABEL_FIX'] = '/tmp/label_fix.json'
    base = '/tmp/base.nemo'
    sh([sys.executable, '-u', f'{W}/code/asr/kaggle_asr.py', 'base', base])
    second = []
    try:  # 別系統のモデル（IndicConformer ネパール語, MIT）。学習データの抜き取りにだけかける（正解ラベルの怪しさを見る）
        d = '/tmp/indic_ne'
        os.makedirs(d, exist_ok=True)
        for f in ('config.json', 'vocab.txt', 'model.int8.onnx'):
            sh(['curl', '-sSL', '--fail', '-o', f'{d}/{f}', f'__INDIC__/{f}'])
        second = ['--second', f'onnx-ctc:{d}']
    except Exception as e:
        print('⚠️ IndicConformer を取れませんでした（無しで進めます）:', repr(e)[:200], flush=True)
    cands = {'last': f'{ST}/state/last.ckpt', 'best': f'{ST}/state/best.ckpt', 'adopted': f'{ST}/adopted/model.ckpt'}
    ck = cands.get(CKPT_NAME, '')
    assert ck and os.path.exists(ck), f'チェックポイントがありません: {CKPT_NAME} {ck}'
    res['ckpt'] = CKPT_NAME
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/mine_asr.py', '--data', data, '--base', base, '--ckpt', ck,
                         '--out', f'{OUT}/mine'] + second + MINE_ARGS, wall_ts=T_START + 10.5 * 3600, idle_s=5400, env=env)
    res['mine_rc'], res['mine_reason'] = rc, why
    if os.path.exists(f'{OUT}/mine/summary.json'):
        res['summary'] = json.load(open(f'{OUT}/mine/summary.json'))
    res['ok'] = rc == 0
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''

RL_ENTRY = COMMON + r'''
RL_ARGS = __RL_ARGS__
try:
    os.makedirs(W, exist_ok=True)
    clone()
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'piper-tts>=1.7', 'sentencepiece', 'soundfile', 'scipy', 'onnx-asr', 'onnxruntime'])
    try:  # 日本語の合成（負例）に要る。ソースからの組み立てになるので、失敗しても残りは作る
        sh([sys.executable, '-m', 'pip', 'install', '-q', 'pyopenjtalk'], tries=1)
    except Exception as e:
        print('⚠️ pyopenjtalk を入れられませんでした（日本語の合成は飛ばします）:', repr(e)[:200], flush=True)
    data = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/manifests/train_real.jsonl', recursive=True)]
    base = data[0] if data else ''
    print('Stage 1 のデータ（読むだけ）:', base or '添付なし（評価文との重なり確認とトークナイザの確認を飛ばします）', flush=True)
    rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/rl_data.py', '--out', OUT, '--tmp', '/tmp/asr_rl', '--base-data', base] + RL_ARGS,
                        wall_ts=T_START + 10.5 * 3600, idle_s=5400)
    res['rl_rc'], res['rl_reason'] = rc, why
    if rc != 0:
        raise RuntimeError(f'Stage 3 用データ作りが失敗 rc={rc} {why}')
    res['rl'] = json.load(open(f'{OUT}/rl_report.json'))
    bl = f'{OUT}/baseline_indicconformer_rl.json'
    try:  # 比較用: IndicConformer（追加学習なし）を新しい評価セットにかける（日本語や環境音にどれだけ書いてしまうかの基準）
        d = '/tmp/indic_ne'
        os.makedirs(d, exist_ok=True)
        for f in ('config.json', 'vocab.txt', 'model.int8.onnx'):
            sh(['curl', '-sSL', '--fail', '-o', f'{d}/{f}', f'__INDIC__/{f}'])
        rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/eval_asr.py', '--data', '', '--rl-data', OUT, '--detail',
                             '--sets', 'eval_care2,eval_short,eval_foreign,eval_noise', '--model', f'onnx-ctc:{d}', '--out', bl],
                            wall_ts=T_START + 11.6 * 3600)
        res['baseline_rc'] = rc
        if os.path.exists(bl):
            ev = json.load(open(bl))
            res['baseline'] = {k: {kk: vv for kk, vv in v.items() if kk != 'per'} for k, v in ev.items() if isinstance(v, dict) and 'per' in v}
    except Exception as e:  # 比較は付録。失敗してもデータ作りは成功扱い
        res['baseline_error'] = repr(e)[:300]
    subprocess.call([sys.executable, '-u', f'{W}/code/asr/rl_data.py', '--out', OUT, '--review-only', bl])
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''

EXTRA_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'soundfile', 'scipy', 'onnx-asr', 'onnxruntime', 'piper-tts>=1.7'])
    d = '/tmp/indic_ne'
    os.makedirs(d, exist_ok=True)
    for f in ('config.json', 'vocab.txt', 'model.int8.onnx'):
        sh(['curl', '-sSL', '--fail', '-o', f'{d}/{f}', f'__INDIC__/{f}'])
    said = subprocess.Popen([sys.executable, '-u', f'{W}/code/asr/num_data.py', '--out', OUT])  # 数を言う声（切り分けと並べて作る）
    rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/long_clips.py', '--out', OUT, '--model', d], wall_ts=T_START + 6 * 3600)
    if rc != 0:
        raise RuntimeError(f'切り分けが失敗 rc={rc} {why}')
    res['extra'] = json.load(open(f'{OUT}/extra_report.json'))
    if said.wait(timeout=4 * 3600) != 0:
        raise RuntimeError('数を言う声を作れませんでした')
    res['count'] = json.load(open(f'{OUT}/count/count_report.json'))
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''

TALK_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
''' + NEMO_ON_CPU + r'''
    base = '/tmp/base.nemo'
    sh([sys.executable, '-u', f'{W}/code/asr/indic.py', '--out', base])
    rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/talk_data.py', '--out', OUT, '--base', base] + __TALK_ARGS__, wall_ts=T_START + 6 * 3600)
    if rc != 0:
        raise RuntimeError(f'話し声のデータ作りが失敗 rc={rc} {why}')
    res['talk'] = json.load(open(f'{OUT}/talk_report.json'))
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''

VOTE_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
    talk = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/talk_report.json', recursive=True)]
    assert talk, '話し声のデータ（magi-asr-ne-talk）がありません'
    packs = glob.glob('/kaggle/input/**/asr_store.pack', recursive=True)
    assert packs, '保管場所 __STORE__ が添付されていません'
    import tarfile
    with tarfile.open(packs[0]) as t:  # 読むだけ（重みは、このノートブックの出力には入れない）
        m = next(m for m in t if os.path.normpath(m.name) == 'adopted/model_trained_s3n.ckpt')
        with t.extractfile(m) as r, open('/tmp/new.ckpt', 'wb') as w:
            shutil.copyfileobj(r, w, 1 << 24)
''' + NEMO_ON_CPU + r'''
    sh([sys.executable, '-u', f'{W}/code/asr/indic.py', '--out', '/tmp/base.nemo'])
    sh([sys.executable, '-u', f'{W}/code/asr/indic.py', '--out', '/tmp/big.nemo', '--big'])
    rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/vote_data.py', '--talk', talk[0], '--base', '/tmp/base.nemo', '--big', '/tmp/big.nemo',
                         '--ckpt', '/tmp/new.ckpt', '--out', OUT] + __VOTE_ARGS__, wall_ts=T_START + 11 * 3600)
    if rc != 0:
        raise RuntimeError(f'多数決が失敗 rc={rc} {why}')
    res['talk'] = json.load(open(f'{OUT}/talk_report.json'))
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''

HUMAN_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
    talk = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/talk_report.json', recursive=True)]
    assert talk, '多数決の話し声（magi-asr-ne-vote）がありません'
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'soundfile', 'scipy', 'pyarrow', 'onnx-asr', 'onnxruntime'])
    d, n, parts = '/tmp/indic_ne', os.cpu_count() or 4, []
    os.makedirs(d, exist_ok=True)
    for f in ('config.json', 'vocab.txt', 'model.int8.onnx'):
        sh(['curl', '-sSL', '--fail', '-o', f'{d}/{f}', f'__INDIC__/{f}'])
    for name in ('lecture', 'parliament'):
        now = [f'/tmp/human/{name}_{i}' for i in range(n)]
        run = [subprocess.Popen([sys.executable, '-u', '-m', 'asr.human_data', 'make', p, '--set', name, '--model', d, '--shard', f'{i}/{n}'] + __HUMAN_ARGS__, cwd=f'{W}/code')
               for i, p in enumerate(now)]
        bad = [i for i, p in enumerate(run) if p.wait(timeout=max(60, T_START + 11 * 3600 - time.time())) != 0]
        if bad:
            raise RuntimeError(f'{name} の分担 {bad} が失敗')
        parts += now
    subprocess.check_call([sys.executable, '-m', 'asr.human_data', 'join', OUT, *parts, '--talk', talk[0]], cwd=f'{W}/code')
    res['talk'] = json.load(open(f'{OUT}/talk_report.json'))
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''

# Stage 1 の学習設定（仕様書 §2 の表どおり。VRAM はユーザー選択で T4 の約15GBまで＝測定で自動決定）
# 上 12 層は 1 周だけ（全 24 層へ進む前の足ならし）。12-20〜22 の上 6 層の学習は、始めの半周で頭打ちになり、その後の 4 周では検証が
# 下がらなかった。学習データと同じ種類の声（OpenSLR54 の別の話者）でも 23% 誤る ＝ 周を重ねるより、学ぶ層を増やすほうが効く
TRAIN_ARGS = ['--epochs', '1', '--train-layers', '12', '--lr-head', '3e-4', '--lr-enc', '3e-5', '--vram-frac', '0.80',
              '--silence-frac', '0.10', '--tts-frac', '0.20', '--val-every', '600', '--save-every', '300', '--workers', '-1',
              # 合成の声 google-x_low は息を伴う音と鼻母音が出ない（12-21 の机上検証で判明）→ 学習から外す
              '--drop-voice', 'google-x_low',
              # 自然な声の文（FLEURS）は、切り分けた分を足しても 11 時間。短い読み上げ 151 時間に埋もれないよう、1 周に 3 回聞かせる
              '--fleurs-rep', '3']
# 全部の層を学ぶ段の設定。同じ型（FastConformer 0.6B・24 層）の公開の結果に合わせる: NVIDIA が 134 時間の声（アラビア語の方言）で
# 学び直したときは、全 24 層がいちばん良く、上 6〜8 層だけは劣った（2026-12）。知らない言語へ 100 時間から移した研究は、全層を学習率 1e-4 から
# 下げていく形（arXiv 2606.24169）。崩れ対策: 下の層ほど学習率を小さく（最下層 1.5e-5）、立ち上がりをゆっくり
FULL_ARGS = {'--epochs': '6', '--lr-enc': '1e-4', '--llrd': '0.9', '--warmup': '1000'}
# 仕上げの段（Stage 3）の設定: 3a = 介護の文・短い言葉・「何も書かない」音、3b = 報酬つき
S3_ARGS = (('s3a', ['--train-layers', '12', '--epochs', '2', '--lr-head', '1e-4', '--lr-enc', '1e-5', '--warmup', '200']),
           ('s3b', ['--train-layers', '12', '--epochs', '1', '--lr-head', '5e-5', '--lr-enc', '5e-6', '--warmup', '100', '--grpo']))
if NATIVE:
    # 3a が学習の本体になる。もうネパール語を話すモデルなので、動かしすぎない: 学習率は、AI Lab Nepal が同じモデルを 153 時間・6 周で
    # 学び直した設定（エンコーダ 1e-4・出力側 1e-3）の半分以下。自然な声の文（FLEURS）は 1 周に 3 回聞かせる
    S3_ARGS = (('s3a', ['--train-layers', '17', '--epochs', '4', '--lr-head', '2e-4', '--lr-enc', '5e-5', '--llrd', '0.9', '--warmup', '500',
                        '--fleurs-rep', '3', '--max-batch-sec', '480']),
               ('s3b', ['--train-layers', '17', '--epochs', '1', '--lr-head', '5e-5', '--lr-enc', '5e-6', '--warmup', '100', '--grpo']),
               # 数と話し声の学び直し（12-23）: 数を言う声と、数字のある録音を増やし、本物のふだんの話し声を足して、短く学ぶ。FLEURS は 1 回ずつ
               # （3a は同じ文を繰り返して覚えてしまい、1.3 周を過ぎると自然な声の誤りが増えた）。何も書かないことを教える音は 15% → 10% に減らす。
               # 合成の声は、数・1 語だけ・文を 3 等分にする: 小さな試し（実行 51315900757）で、数の正答は 82% → 94%、1 語だけの声は 57.0% → 56.3% とほぼ保てた
               ('s3n', ['--train-layers', '17', '--epochs', '2', '--lr-head', '1e-4', '--lr-enc', '3e-5', '--llrd', '0.9', '--warmup', '200',
                        '--max-batch-sec', '360', '--rl-neg-frac', '0.10', '--count-max', '8000']))
    # 話し声の正解文を良くして、もう一度（12-26 から、無料の Kaggle）。s3n と同じやり方で、話し声だけを替える: 声は 2 倍、短い返事も足し、正解文は 3 つの
    # モデルの多数決で選び（vote_data.py）、数の言葉は数字に直してある。Colab の T4 と同じ 240 秒ぶんずつ（Kaggle の 2 枚では、1 枚あたり 120 秒）。
    # 3 通り試し、本物の声でいちばん良いものを選ぶ（mix_eval.py）: s3v = s3n と同じ出発点から、s3w = 学び終えた s3n（第 2 版）の続きから、
    # s3x = s3w に、うしろで人が話している音を重ねる（12-24 の試しでは、うしろの声が 5 dB 小さいだけの所で、読み上げの語の誤りが 20% → 33% に増えた）
    S3_ARGS += tuple((name, with_args(dict(S3_ARGS)['s3n'], {'--max-batch-sec': '240', **more}))
                     for name, more in (('s3v', {}), ('s3w', {}), ('s3x', {'--p-behind': '0.25'})))
    # 3 回目の判定（12-26）では、s3x は会話が 0.8 点、うしろで人が話している中の読み上げが 1.0 点良くなったが、介護の用語が 1.5 点落ちて使えなかった。
    # そこで s3x の続きから、介護の文を 2 倍にして 1 周だけ学び、落ちた用語を戻す。会話で良くなった分を失わないよう、学習率は 3 分の 2 にする
    S3_ARGS += (('s3y', with_args(dict(S3_ARGS)['s3x'], {'--epochs': '1', '--care-max': '16000', '--lr-head': '6e-5', '--lr-enc': '2e-5'})),)
    # 7 回目の判定（12-27）では、人の書き起こしで学んだ公開のモデル（asr/kriti.py）を s3y に 0.3 混ぜると、会話 1.1 点・うしろで人が話している中 1.0 点・電話の会話
    # 4.3 点と、どれも確かに良くなったが、介護の用語が 2.5 点落ちた。そこで、半分ずつ混ぜたものから始め、介護の文・数・何も書かない音だけを同じ設定で学び直す。
    # 話し声は公開のモデルがもう知っているので、モデルが書いた（語の約 2 割が誤りの）正解文では学ばない
    S3_ARGS += (('s3z', with_args(dict(S3_ARGS)['s3y'], {'--talk-data': ''})),)
    # 9 回目の測定（12-27 夜）では、AI Lab の公開モデルの声を読む側を s3y に 0.15 混ぜると、学習なしで、介護の用語を落とさずに会話・電話・うしろで人が
    # 話している中がどれも少し良くなった（確かと言える差ではない）。0.3 では電話の会話が 4.1 点良くなる代わりに、短い言葉と日本語の声の扱いが少し悪い。
    # そこで 0.3 から始め、人が書き起こした声（講義と国会。human_data.py）を多数決の話し声に足し、介護の文と一緒に 1 周だけ学ぶ。設定は s3y と同じ
    S3_ARGS += (('s3h', dict(S3_ARGS)['s3y']),)
    # 先に、少しのデータで試す（持ち主 12-28 01:43）: 同じ出発点・同じ混ざり方で、量だけ 3 割ほどにする。良くなる向きなら、全部の量で s3h を学ぶ
    S3_ARGS += (('s3t', with_args(dict(S3_ARGS)['s3h'], {'--limit': '8000', '--warmup': '50', '--val-every': '150', '--save-every': '100'})),)
    # s3h と並べて、同じデータで 2 通りを Colab で学ぶ（持ち主 12-28: Colab を並べて使う）。3 本の重みを同じ mix_eval の線と選び方で 1 つに決める。
    # s3hb = 出発点をアプリの第 2 版にする / s3hc = 学習率を半分にする / s3hd = 数の材料を 2 倍にする（s3t で本物の声の数が 93.6 → 91〜93 に落ちたため）
    S3_ARGS += (('s3hb', dict(S3_ARGS)['s3h']), ('s3hc', with_args(dict(S3_ARGS)['s3h'], {'--lr-head': '3e-5', '--lr-enc': '1e-5'})),
                ('s3hd', with_args(dict(S3_ARGS)['s3h'], {'--count-max': '16000'})))
    # 10 回目は不合格（12-28）。v2 は電話番号のように 1 桁ずつ読む数の桁を落とす（12-29、IndicVoices の 252 か所で全部合うのは 81、元のモデルは 243）。
    # 持ち主 12-30 01:52「推奨で」= 短い学習で直しに行く。出発点はアプリの第 2 版、1 桁ずつ読む声（num_data.py の 桁読み）を足した数の声と介護の文だけを
    # 1 周学ぶ（話し声は入れない: 会話が悪くなるのは話し声の正解文からで、IndicVoices の会話は重なりの検証に取っておく、持ち主 12-30 01:53）
    S3_ARGS += (('s3k', with_args(dict(S3_ARGS)['s3y'], {'--talk-data': '', '--count-max': '12000', '--care-max': '10000'})),)  # 介護の文は 10000（Colab の残りの単位で 1.75 時間に収める、12-30）
    # s3k は話し声を外したため会話・電話が悪くなった（11 回目、12-30）。s3m = 話し声を戻す（IndicVoices は除く: ASR_TALK_SKIP_SETS=voices を colab_runs の env で渡す）
    S3_ARGS += (('s3m', with_args(dict(S3_ARGS)['s3y'], {'--count-max': '12000', '--care-max': '10000'})),)
# 出発点の混ぜ方: 学習する前の重み + x ×（いま採用中の重み − 学習する前の重み）。書いていない段は、いま採用中の重みから。
# 3a は、本物の会話の 5 本に 1 本に何も書かなくなっていた（asr/ne_real.py）。0.7 で混ぜると、会話の語の誤りが 43% → 35%、数の正答が 76% → 82%、
# FLEURS dev の誤りが 7.4% → 7.0% と良くなり、短い言葉の正答だけが 56% → 52% と落ちる（asr/mix_eval.py、実行 51308129985）。落ちる所は、この段で学び直す
# s3y は、いま採用中の重み（s3x）から。s3v が採用されると「いま採用中の重み」が入れ替わるが、あとの 2 つはそれを使わないので、この順なら、どの出発点も動かない
START_MIX = {**{k: ('trained_s3y', 'ailab', 0.3) for k in ('s3h', 's3t', 's3hc', 's3hd')}, **{k: ('before_s3a', 'trained_s3n', 1.0) for k in ('s3hb', 's3k', 's3m')}, 's3z': ('trained_s3y', 'kriti', 0.5), 's3n': ('before_s3a', 'model', 0.7), 's3v': ('before_s3a', 'model', 0.7), **{k: ('before_s3a', 'trained_s3n', 1.0) for k in ('s3w', 's3x')}}
S3_ALL = S3_ARGS
if NATIVE:  # 動かすのは、まだの段だけ（3a は採用、3b と s3n は判定で不採用。s3n の重みは第 2 版に使った。s3v・s3w・s3x は採用、s3y・s3z は不採用）。済んだ段を残すと、データを作り直したときに、それも最初から学び直してしまう
    STAGE = os.environ.get('ASR_STAGE', 's3h')  # Kaggle では s3h（s3t は 12-28 に済み）。Colab で並べて動かすときは、1 本ごとに段を選ぶ（asr/colab_runs/*.json の env）
    S3_ARGS = tuple(x for x in S3_ALL if x[0] == STAGE)
    if not S3_ARGS:
        raise SystemExit(f'段 {STAGE} はありません')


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


def cpu_kernel(kdir: str, sha: str, ckpt: str = 'last', mine_args: list[str] | None = None):
    """誤りの書き出し（CPU）。保管場所とデータ準備の出力を読むだけで、どちらも書き換えない。"""
    u = _user()
    code = (CPU_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__NEMO__', NEMO_VERSION)
            .replace('__INDIC__', INDIC_NE)
            .replace('__MINE_ARGS__', repr(list(mine_args or []))).replace('__CKPT_NAME__', repr(ckpt)).replace('__STORE__', STORE_SLUG))
    _write(kdir, code, {
        'id': f'{u}/{CPU_SLUG}', 'title': CPU_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [f'{u}/{STORE_SLUG}'], 'competition_sources': [],
        'kernel_sources': [f'{u}/{DATA_SLUG}'], 'model_sources': [],
    })


def rl_kernel(kdir: str, sha: str, rl_args: list[str] | None = None):
    """Stage 3 用のデータ作り（CPU）。Stage 1 のデータ（magi-asr-ne-data の出力）は読むだけ。保管場所には触れない。"""
    u = _user()
    code = (RL_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__INDIC__', INDIC_NE)
            .replace('__RL_ARGS__', repr(list(rl_args or []))))
    _write(kdir, code, {
        'id': f'{u}/{RL_SLUG}', 'title': RL_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [f'{u}/{DATA_SLUG}'], 'model_sources': [],
    })


def extra_kernel(kdir: str, sha: str):
    """長い録音の切り分け（CPU）。公開の音声だけを使い、ほかの出力や保管場所には触れない。"""
    u = _user()
    _write(kdir, EXTRA_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__INDIC__', INDIC_NE), {
        'id': f'{u}/{EXTRA_SLUG}', 'title': EXTRA_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': [],
    })


LEARN_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
    talk = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/talk_report.json', recursive=True)]
    pairs = glob.glob('/kaggle/input/**/pairs.tsv', recursive=True)
    assert talk and pairs, '話し声のデータか、台本の文がありません'
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'soundfile', 'scipy', 'pyarrow', 'onnx-asr', 'onnxruntime', 'piper-tts>=1.7,<2'])
    if glob.glob('/kaggle/input/**/train-*-of-*.parquet', recursive=True):      # 持ち主が置いた、ふだんの話と会話の声
        d, n = '/tmp/indic_ne', os.cpu_count() or 4
        os.makedirs(d, exist_ok=True)
        for f in ('config.json', 'vocab.txt', 'model.int8.onnx'):
            sh(['curl', '-sSL', '--fail', '-o', f'{d}/{f}', f'__INDIC__/{f}'])
        parts = [f'/tmp/human/voices_{i}' for i in range(n)]
        run = [subprocess.Popen([sys.executable, '-u', '-m', 'asr.human_data', 'make', p, '--set', 'voices', '--model', d, '--shard', f'{i}/{n}'], cwd=f'{W}/code')
               for i, p in enumerate(parts)]
        bad = [i for i, p in enumerate(run) if p.wait(timeout=5 * 3600) != 0]
        if bad:
            raise RuntimeError(f'voices の分担 {bad} が失敗')
        subprocess.check_call([sys.executable, '-m', 'asr.human_data', 'join', '/tmp/human/all', *parts, '--talk', talk[0]], cwd=f'{W}/code')
        talk = ['/tmp/human/all']
    subprocess.check_call([sys.executable, '-u', '-m', 'asr.script_data', OUT, '--talk', talk[0], '--pairs', pairs[0]], cwd=f'{W}/code')
    res['talk'] = json.load(open(f'{OUT}/talk_report.json'))
    res['ok'] = True
except BaseException as e:
    print('❌', repr(e), flush=True)
    res['error'] = repr(e)[:500]
finally:
    res['elapsed_h'] = round((time.time() - T_START) / 3600, 2)
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False)[:3000], flush=True)
sys.exit(0)
'''


def talk_kernel(kdir: str, sha: str, args: list[str]):
    """本物の話し声のデータ作り（CPU）。公開の音声と公開のモデルだけを使い、ほかの出力や保管場所には触れない。"""
    u = _user()
    _write(kdir, TALK_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__NEMO__', NEMO_VERSION).replace('__TALK_ARGS__', repr(args)), {
        'id': f'{u}/{TALK_SLUG}', 'title': TALK_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': [],
    })


def vote_kernel(kdir: str, sha: str, args: list[str]):
    """話し声の正解文の多数決（CPU）。話し声のデータと保管場所の重みは読むだけ。"""
    u = _user()
    _write(kdir, (VOTE_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__NEMO__', NEMO_VERSION).replace('__STORE__', STORE_SLUG)
                  .replace('__VOTE_ARGS__', repr(args))), {
        'id': f'{u}/{VOTE_SLUG}', 'title': VOTE_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [f'{u}/{STORE_SLUG}'], 'competition_sources': [], 'kernel_sources': [f'{u}/{TALK_SLUG}'], 'model_sources': [],
    })


def human_kernel(kdir: str, sha: str, args: list[str]):
    """人が書き起こした講義と国会の声を、多数決の話し声に足す（CPU）。保管場所には触れない。"""
    # --full: 時間を区切っても全部の版の名前で作る（11 時間で講義と国会を聞き終わらないため）
    full, args = '--full' in args, [a for a in args if a != '--full']
    u, slug = _user(), SMALL_SLUG if '--minutes' in args and not full else HUMAN_SLUG
    _write(kdir, (HUMAN_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__INDIC__', INDIC_NE).replace('__HUMAN_ARGS__', repr(args))), {
        'id': f'{u}/{slug}', 'title': slug, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [f'{u}/{VOTE_SLUG}'], 'model_sources': [],
    })


def learn_kernel(kdir: str, sha: str, args: list[str]):
    """話し声のデータ（args = small なら小さな版、full なら全部）に、台本の声を添える（CPU）。"""
    u, source = _user(), {'small': SMALL_SLUG, 'full': HUMAN_SLUG}[args[0]]
    _write(kdir, LEARN_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL)).replace('__INDIC__', INDIC_NE), {
        'id': f'{u}/{LEARN_SLUG}', 'title': LEARN_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': True,
        'dataset_sources': [f'{u}/{SCRIPT_DATA}', f'{u}/{VOICES_DATA}'], 'competition_sources': [], 'kernel_sources': [f'{u}/{source}'], 'model_sources': [],
    })


def gpu_kernel(kdir: str, sha: str, with_store: bool, budget_h: float = 10.8, with_rl: bool = False, root: str = '/kaggle',
               with_extra: bool = False, with_talk: bool = False):
    """root: 入力（input/）と出力（working/）の置き場。Kaggle では /kaggle。Colab では自分専用のフォルダ（colab_asr.ROOT）。"""
    u = _user()
    code = (GPU_ENTRY.replace('__SHA__', repr(sha)).replace('__REPO__', repr(REPO_URL))
            .replace('__BUDGET_H__', repr(float(budget_h))).replace('__NEMO__', NEMO_VERSION)
            .replace('__EXPECT_STORE__', repr(bool(with_store)))
            .replace('__BASE_NAME__', repr(base_name())).replace('__NATIVE__', repr(NATIVE)).replace('__FULL__', repr((FULL_LAYERS, FULL_ARGS, S3_ARGS, START_MIX)))
            .replace('__BASE_SOURCE__', repr(BASE_SOURCES[base_name()])).replace('__TRAIN_ARGS__', repr(TRAIN_ARGS)).replace('__STORE__', STORE_SLUG)
            .replace('/kaggle/', f'{root}/'))
    _write(kdir, code, {
        'id': f'{u}/{GPU_SLUG}', 'title': GPU_SLUG, 'code_file': 'entry.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [f'{u}/{STORE_SLUG}'] if with_store else [], 'competition_sources': [],
        # Stage 3 用データ（magi-asr-ne-rl の出力）、切り分けた録音（magi-asr-ne-extra）、話し声（magi-asr-ne-human）は、できていれば添付する
        'kernel_sources': [f'{u}/{DATA_SLUG}'] + [f'{u}/{x}' for x, on in ((RL_SLUG, with_rl), (EXTRA_SLUG, with_extra), (LEARN_SLUG, with_talk)) if on],
        'model_sources': [],
    })


BUSY_S, BUSY_TRIES = 90, 8  # Kaggle に「混み合っている」と断られたとき、待つ秒数と回数（合わせて最長 12 分）


def _kaggle(*args: str, tries: int = 3, timeout: float | None = None) -> tuple[int, str]:
    out, i, busy = '', 0, 0
    while i < tries:
        try:
            r = subprocess.run(['kaggle', *args], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            out = f'{timeout:.0f} 秒待っても終わりません'
            i += 1
            continue
        out = (r.stdout or '') + (r.stderr or '')
        if r.returncode == 0:
            return 0, out
        if '429 Client Error' in out or 'Too Many Requests' in out:  # 呼び出しの回数の上限（12-23 に発生）。失敗とは数えず、間を空けて待つ
            busy += 1
            if busy > BUSY_TRIES:
                break
            time.sleep(BUSY_S)
            continue
        if '404' in out or 'not found' in out.lower():
            return 404, out
        i += 1
        time.sleep(15 * i)
    return 1, out


OLDER = r'''
import shutil, sys, time, kagglehub
nb, dst, must = sys.argv[1:]


def get(v, **k):  # その版に無ければ None。混み合っている・通信が切れたときは、待ってやり直す（無いものとして、もっと古い版へ進まない）
    for i in range(10):
        shutil.rmtree(k.get('output_dir', ''), ignore_errors=True)  # 途中まで届いた物が残っていると、取り直せない
        try:
            return kagglehub.notebook_output_download(f'{nb}/versions/{v}', **k)
        except Exception as e:
            code = getattr(getattr(e, 'response', None), 'status_code', None)
            if not (code == 429 or (code or 0) >= 500 or (code is None and isinstance(e, OSError))):  # requests の通信の失敗は OSError の仲間
                return None
            err = e
        time.sleep(60)
    raise err


try:
    from kagglehub.clients import build_kaggle_client
    from kagglehub.handle import parse_notebook_handle
    from kagglehub.http_resolver import _get_current_version
    with build_kaggle_client() as c:
        last = int(_get_current_version(c, parse_notebook_handle(nb)))
except Exception:  # 番号を聞けなければ、大きいほうから順に探す
    last = 40
for v in range(last, 0, -1):
    if get(v, path=must) and get(v, output_dir=dst):
        print(f'前の版（{v}）を使います')
        break
else:
    sys.exit('揃っている版がありません')
'''


def older_output(slug: str, dst: str, must: str) -> bool:
    """ノートブックの出力のうち、must が揃っているいちばん新しい版を dst へ取り込む。"""
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kagglehub'])
    r = subprocess.run([sys.executable, '-c', OLDER, f'{_user()}/{slug}', dst, must], capture_output=True, text=True)
    print(f'ℹ️ {slug}: いちばん新しい版は揃っていません →', (r.stdout + r.stderr).strip().split('\n')[-1][:200], flush=True)
    return r.returncode == 0


# 1 本ずつ取ると、Colab では学習データ 10GB に 22 分かかった（12-23。その間 GPU が遊ぶ）→ 分けて同時に取る。音声の塊は audio_000.bin のように番号が付いている
SPLIT = (r'[01]\.bin$', r'[23]\.bin$', r'[45]\.bin$', r'[67]\.bin$', r'[89]\.bin$', r'^(?!.*\d\.bin$)')


def fetch_output(slug: str, dst: str, must: str, split: bool = True) -> str:
    """ノートブックの出力を dst へ取り込む。must = 最後に書かれる報告（これがあれば揃っている）。いちばん新しい版が、作り直しの途中か失敗で
    揃っていなければ、揃っている前の版を取る（12-23: データの作り直しが失敗し、使えていたデータまで取れなくなった）。
    split=False: 分けずに取る（Actions の機械は 1 本でも速い。何台も同時に動くので、Kaggle への問い合わせを増やさない）。
    戻り値: '' = 取れた / 取れなかった理由"""
    from concurrent.futures import ThreadPoolExecutor
    for d in ('shards', 'manifests', 'count/shards', 'count/manifests'):  # 同時に作ろうとすると kaggle コマンドが失敗することがある
        os.makedirs(f'{dst}/{d}', exist_ok=True)
    with ThreadPoolExecutor(len(SPLIT)) as ex:
        got = list(ex.map(lambda p: _kaggle('kernels', 'output', f'{_user()}/{slug}', '-p', dst, '--page-size', '200', '--file-pattern', p, tries=2),
                          SPLIT if split else ('.',)))
    bad = [out for rc, out in got if rc]
    if (not bad and os.path.exists(f'{dst}/{must}')) or older_output(slug, dst, must):
        return ''
    return bad[0][-300:] if bad else '出力が揃っていない'


def store_state(wait_s: int = 900) -> str:
    """保管場所（STORE_SLUG）の状態: 'ready'（使える）/ 'none'（まだ無い）/ 'unknown'（確かめられない）。
    新しい版を作った直後は処理中なので、使えるようになるまで待つ。
    確かめられないときに「無い」と見なすと、保管場所を付けずに最初から学習し、その結果で保管場所を上書きして
    しまう（前回までの学習が消える）。だから 'unknown' のときは呼び出し側で止める。"""
    ds = f'{_user()}/{STORE_SLUG}'
    t0 = time.time()
    last = ''
    while True:
        rc, out = _kaggle('datasets', 'status', ds)
        last = out.strip()[-300:]
        if rc == 404:
            return 'none'
        if rc == 0 and 'ready' in out.lower():
            return 'ready'
        if time.time() - t0 > wait_s:
            print('保管場所の状態を確かめられません:', last, file=sys.stderr)
            return 'unknown'
        time.sleep(20)


def fetch_store(dst: str, min_gen: int | None = None, wait_s: int = 600) -> str:
    """今の保管場所の塊（asr_store.pack）を dst に取ってくる。パスを返す。保管場所が無ければ ''。
    min_gen: 自分が最後に保存した世代。保存の直後は status が ready でも 1 つ前の版が届くことがある（翻訳側で 12-21 に実害）
    ので、届いた世代がこれより古ければ 20 秒おきに最大 wait_s 秒取り直し、それでも古ければ止める。"""
    if min_gen is not None:
        t0 = time.time()
        while True:
            pack = _fetch_store_once(dst)
            g = pack_info(pack)['gen'] if pack else -1
            if g >= min_gen:
                return pack
            if time.time() - t0 > wait_s:
                raise SystemExit(f'保管場所が古い版のまま届きます（世代 {g} < 最後に保存した {min_gen}）。古い中身で上書きしないよう止めます')
            print(f'⏳ 保管場所の新しい版がまだ届きません（世代 {g} < {min_gen}）。20 秒後に取り直します', flush=True)
            time.sleep(20)
    return _fetch_store_once(dst)


def _fetch_store_once(dst: str) -> str:
    st = store_state()
    if st == 'none':
        return ''
    if st != 'ready':
        raise SystemExit(f'保管場所 {STORE_SLUG} の状態を確かめられないので止めます')
    os.makedirs(dst, exist_ok=True)
    pack = os.path.join(dst, 'asr_store.pack')
    rc, out = _kaggle('datasets', 'download', f'{_user()}/{STORE_SLUG}', '-f', 'asr_store.pack', '-p', dst, '-o', '-q')
    if rc != 0:
        raise SystemExit(f'保管場所を取ってこられません: {out[-500:]}')
    if not os.path.isfile(pack):  # 大きいファイルは zip で届くことがある
        import zipfile
        for z in [f for f in os.listdir(dst) if f.endswith('.zip')]:
            with zipfile.ZipFile(os.path.join(dst, z)) as zf:
                zf.extractall(dst)
            os.remove(os.path.join(dst, z))
    if not os.path.isfile(pack):
        raise SystemExit(f'保管場所の塊が見つかりません: {os.listdir(dst)}')
    return pack


def pack_info(pack_path: str) -> dict:
    """保管場所の塊（tar）を展開せずに、世代番号と学習の進み具合を読む。"""
    import tarfile
    import tempfile
    tmp = tempfile.mkdtemp(prefix='packinfo_')
    gen = 0
    small = ('train_state.json', 'PAUSED', 'DONE', 'DATA_ID', 'GATED')
    with tarfile.open(pack_path) as t:
        for m in t:
            parts = [x for x in m.name.split('/') if x not in ('', '.')]
            if len(parts) == 1 and parts[0] == 'STORE_GEN' and m.isfile():
                gen = int(t.extractfile(m).read().decode().strip() or 0)
            if not parts or not parts[0].startswith('state'):
                continue
            d = os.path.join(tmp, parts[0])
            os.makedirs(d, exist_ok=True)
            if len(parts) == 2 and m.isfile():
                if parts[1] in small:
                    with open(os.path.join(d, parts[1]), 'wb') as f:
                        f.write(t.extractfile(m).read())
                elif parts[1] == 'last.ckpt':
                    open(os.path.join(d, 'last.ckpt'), 'wb').close()  # 有無だけ分かればよい
    info = {'gen': gen, 'progress': progress_all(tmp)}
    shutil.rmtree(tmp, ignore_errors=True)
    return info


def ahead(new: dict | None, old: dict | None) -> bool:
    """new は old より先まで学習しているか（どれかの段が進んでいて、戻っている段が無い）。学習する層を増やすとステップ数は 0 から
    数え直すので、層の数を先に比べる（ステップ数だけで比べると、増やした後の途中経過が古いものに見えて捨ててしまう）。"""
    def pos(p: dict | None) -> tuple[int, int]:
        p = p or {}
        just_changed = p.get('layers') and not p.get('has_ckpt')  # 増やした直後（新しい区切りの保存がまだ無い）
        return p.get('layers', 0), 0 if just_changed else p.get('gs', -1)
    both = [(pos((new or {}).get(k)), pos((old or {}).get(k))) for k in {*(new or {}), *(old or {})}]
    return any(a > b for a, b in both) and not any(a < b for a, b in both)


def _prog_key(progress: dict | None) -> dict:
    """比べるのは「学習が進んだ state フォルダ」だけ（空のフォルダの有無では食い違いにしない）。"""
    return {k: [v.get('gs', -1), v.get('data_id', '')] for k, v in sorted((progress or {}).items())
            if v.get('has_ckpt') or v.get('gs', -1) >= 0}


def guard_store(cur: dict | None, started: dict | None) -> str:
    """回収した結果で保管場所を置き換えてよいか。'' = よい。そうでなければ理由。
    cur = 今の保管場所（無ければ None）、started = ノートブックが始めた時点に見えていた保管場所（PREV.json）。
    2 つが一致するときだけ置き換える（＝今の保管場所の続きとして作られた結果だけを保存する）。
    一致しないのは、保管場所を読めないまま最初から学習した・別の実行が先に保存した、のどちらか。置き換えると前の学習が消える。"""
    if cur is None:
        return ''
    if started is None:
        return '' if not _prog_key(cur['progress']) and not cur['gen'] else 'ノートブックが開始時の保管場所の様子を残していません'
    if int(started.get('gen', 0)) != int(cur['gen']):
        return f"保管場所の世代が違います（今 {cur['gen']} / 開始時 {started.get('gen', 0)}）"
    if _prog_key(started.get('progress')) != _prog_key(cur['progress']):
        return ('ノートブックは今の保管場所の続きから始まっていません（今 ' + json.dumps(_prog_key(cur['progress']), ensure_ascii=False)
                + ' / 開始時 ' + json.dumps(_prog_key(started.get('progress')), ensure_ascii=False) + '）')
    return ''


def write_pack(src: str, pack: str, free: bool = False) -> None:
    """保管場所の中身 src を 1 ファイル（tar）にまとめる。free=True なら入れたものから消す（回収用のマシンはディスクが狭く、
    全 24 層ぶんの重み約 8GB を 2 つ置けない）。入れないもの: 書きかけ（.tmp / .part）と、続きの保存（last.ckpt）ができて
    役目を終えた「層を増やす前の出発点」（layers*_last.ckpt）。"""
    import tarfile
    with tarfile.open(pack, 'w') as t:
        for root, dirs, files in os.walk(src):
            dirs.sort()
            rel = os.path.relpath(root, src)
            t.add(root, arcname='.' if rel == '.' else f'./{rel}', recursive=False)
            for f in sorted(files):
                p = os.path.join(root, f)
                old_start = f.startswith('layers') and f.endswith('_last.ckpt') and 'last.ckpt' in files
                if not f.endswith(('.tmp', '.part')) and not old_start:
                    t.add(p, arcname=os.path.normpath(os.path.join(rel, f)) if rel == '.' else f'./{rel}/{f}', recursive=False)
                if free:
                    os.remove(p)


def collect(outdir: str, store_dir: str, current_pack: str | None = None, run_id: str = '', free: bool = False) -> dict:
    """GPU ノートブックの出力 → 保管場所の新しい中身。成果物が無ければ空のまま（保管場所を上書きしない）。
    current_pack: 今の保管場所の塊（無ければ ''、確かめない旧来の動きは None）。巻き戻りの検査に使う。"""
    rp = os.path.join(outdir, 'result.json')
    res = json.load(open(rp)) if os.path.exists(rp) else {'ok': False, 'missing': True}
    src = os.path.join(outdir, 'store')
    if os.path.isdir(src) and os.path.exists(os.path.join(src, 'STORE_ID')):
        if current_pack is not None:
            cur = pack_info(current_pack) if current_pack else None
            pv = os.path.join(src, 'PREV.json')
            started = json.load(open(pv)) if os.path.exists(pv) else None
            why = guard_store(cur, started)
            res['store_guard'] = {'current': cur, 'started': started, 'new': progress_all(src), 'refused': why}
            if why:
                print(f'🛑 保管場所を置き換えません: {why}', file=sys.stderr)
                res['store_refused'] = why
                return res
        # 実行ログを保管場所に残す（Kaggle は最後の 1 回ぶんしか保持しない）。新しい順に 40 本まで
        logs = sorted(glob.glob(os.path.join(outdir, '*.log')))
        if logs:
            import gzip
            ld = os.path.join(src, 'logs')
            os.makedirs(ld, exist_ok=True)
            name = time.strftime('%Y%m%d_%H%M%S', time.gmtime()) + (f'_{run_id}' if run_id else '') + '_gpu.log.gz'
            with open(logs[0], 'rb') as fi, gzip.open(os.path.join(ld, name), 'wb') as fo:
                shutil.copyfileobj(fi, fo)
            for old in sorted(os.listdir(ld))[:-40]:
                os.remove(os.path.join(ld, old))
        os.makedirs(store_dir, exist_ok=True)
        # 1 ファイルにまとめる（拡張子 .tar だと Kaggle が勝手に展開するため .pack）
        if free and current_pack and os.path.exists(current_pack):
            os.remove(current_pack)  # 照合は済んだ（正本は Kaggle にある）
        write_pack(src, os.path.join(store_dir, 'asr_store.pack'), free)
        meta = {'title': STORE_SLUG, 'id': f'{_user()}/{STORE_SLUG}', 'licenses': [{'name': 'other'}]}
        json.dump(meta, open(os.path.join(store_dir, 'dataset-metadata.json'), 'w'))
        res['store_ready'] = True
    return res


def kernel_log_text(path: str) -> str:
    """Kaggle のログファイル（JSON の配列、または 1 行 1 件）を読みやすい文字列にする。"""
    raw = open(path, encoding='utf-8', errors='replace').read()
    lines = []
    try:
        items = json.loads(raw)
    except ValueError:
        items = []
        for ln in raw.splitlines():
            ln = ln.strip().rstrip(',')
            if ln.startswith('['):
                ln = ln[1:]
            if ln.endswith(']'):
                ln = ln[:-1]
            try:
                items.append(json.loads(ln))
            except ValueError:
                if ln:
                    items.append({'data': ln + '\n'})
    for it in items:
        if isinstance(it, dict):
            lines.append(str(it.get('data', '')))
    text = ''.join(lines) if lines else raw
    out = []
    for ln in text.replace('\r', '\n').split('\n'):
        try:  # UTF-8 が latin-1 として二重に符号化されて届くことがある → 戻せる行だけ戻す
            ln = ln.encode('latin-1').decode('utf-8')
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        out.append(ln)
    return '\n'.join(out)


def failure(path: str, lines: int = 30) -> str:
    """失敗した記録の、最後のエラーの所（無ければ末尾）。公開の記録に出すので、ネパール語の文は「·」にする。"""
    text = [ln.rstrip() for ln in kernel_log_text(path).split('\n') if ln.strip()]
    starts = [i for i, ln in enumerate(text) if ln.startswith('Traceback')]
    part = text[starts[-1]:starts[-1] + lines] if starts else text[-lines:]
    return '\n'.join(re.sub('[\u0900-\u097F]+', '·', ln)[:300] for ln in part)


def bundle(dst: str, gpu_out: str = '', cpu_out: str = '', data_out: str = '', store_pack: str = '', rl_out: str = '') -> list[str]:
    """Claude へ渡すファイルを dst に集める（このあと handoff.py pack で暗号化する）。
    採否の判定専用の発話ごとの中身（FLEURS test・介護重要語の確認側）は入れない。数字だけ入れる。"""
    os.makedirs(dst, exist_ok=True)
    made = []

    def put(name: str, text: str):
        fp = os.path.join(dst, name)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, 'w', encoding='utf-8') as f:
            f.write(text)
        made.append(name)

    def strip_private(d: dict) -> dict:
        """採否の判定専用の中身を落とす: FLEURS test・無音は数字だけ、介護重要語は探索側の発話だけ残す。"""
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from asr import textnorm
        for k in list(d):
            if not isinstance(d[k], dict) or 'per' not in d[k]:
                continue
            if k in ('eval_confirm', 'eval_care_confirm', 'eval_silence_confirm', 'eval_silence'):
                d[k] = {kk: vv for kk, vv in d[k].items() if kk != 'per'}
            elif k == 'eval_care':
                d[k] = dict(d[k], per=[p for p in d[k]['per'] if textnorm.care_side(p.get('ref0') or p.get('ref', '')) == 'explore'])
        return d

    for tag, out in (('gpu', gpu_out), ('cpu', cpu_out), ('data', data_out)):
        if not out or not os.path.isdir(out):
            continue
        for lp in sorted(glob.glob(os.path.join(out, '*.log'))):
            put(f'{tag}/kernel.log', kernel_log_text(lp))
        for name in ('result.json', 'prep_report.json'):
            fp = os.path.join(out, name)
            if os.path.exists(fp):
                put(f'{tag}/{name}', open(fp, encoding='utf-8').read())
        fp = os.path.join(out, 'baseline_indicconformer_ne.json')
        if os.path.exists(fp):
            put(f'{tag}/baseline_indicconformer_ne.json',
                json.dumps(strip_private(json.load(open(fp, encoding='utf-8'))), ensure_ascii=False))
        md = os.path.join(out, 'mine')
        if os.path.isdir(md):
            for fp in sorted(glob.glob(os.path.join(md, '*'))):
                n = os.path.basename(fp)
                if n == 'confirm_private.json' or not os.path.isfile(fp):
                    continue
                put(f'{tag}/mine/{n}', open(fp, encoding='utf-8').read())
    if rl_out and os.path.isdir(rl_out):  # Stage 3 用データ作りの出力。発話ごとの中身は rl_review.json（確認側を除いた抜き取り）だけ
        for lp in sorted(glob.glob(os.path.join(rl_out, '*.log'))):
            put('rl/kernel.log', kernel_log_text(lp))
        for name in ('result.json', 'rl_report.json', 'rl_terms.json', 'rl_review.json', 'rl_texts.jsonl'):
            fp = os.path.join(rl_out, name)
            if os.path.exists(fp):
                put(f'rl/{name}', open(fp, encoding='utf-8').read())
    if store_pack and os.path.exists(store_pack):
        import gzip
        import tarfile
        put('store/info.json', json.dumps(pack_info(store_pack), ensure_ascii=False))
        with tarfile.open(store_pack) as t:
            for m in t:
                parts = [x for x in m.name.split('/') if x not in ('', '.')]
                if not m.isfile() or not parts or m.size > 30_000_000:
                    continue
                rel = '/'.join(parts)
                keep = (rel in ('history.jsonl', 'eval_candidate.json', 'adopted/eval.json', 'PREV.json')
                        or (len(parts) == 2 and parts[0].startswith('state') and parts[1].endswith('.json'))
                        or parts[0] == 'logs' or (parts[0] == 'adopted' and parts[-1] == 'export_report.json'))
                if not keep:
                    continue
                data = t.extractfile(m).read()
                if rel.endswith('.gz'):
                    put('store/' + rel[:-3], kernel_log_text_bytes(gzip.decompress(data)))
                elif rel.endswith('.json') and parts[-1] in ('eval_candidate.json', 'eval.json'):
                    put('store/' + rel, json.dumps(strip_private(json.loads(data.decode('utf-8'))), ensure_ascii=False))
                else:
                    put('store/' + rel, data.decode('utf-8', 'replace'))
    return made


def kernel_log_text_bytes(data: bytes) -> str:
    import tempfile
    with tempfile.NamedTemporaryFile('wb', suffix='.log', delete=False) as f:
        f.write(data)
    try:
        return kernel_log_text(f.name)
    finally:
        os.remove(f.name)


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
    a2.add_argument('--with-rl', action='store_true')
    a2.add_argument('--with-extra', action='store_true')
    a2.add_argument('--with-talk', action='store_true')
    a10 = sub.add_parser('extra-kernel'); a10.add_argument('dir'); a10.add_argument('--sha', required=True)
    a13 = sub.add_parser('failure'); a13.add_argument('log')
    for k in ('talk-kernel', 'vote-kernel', 'human-kernel', 'learn-kernel'):
        a12 = sub.add_parser(k); a12.add_argument('dir'); a12.add_argument('--sha', required=True); a12.add_argument('--args', default='')
    a3 = sub.add_parser('collect'); a3.add_argument('outdir'); a3.add_argument('store_dir')
    a3.add_argument('--current', default=None, help='今の保管場所の塊（無ければ空文字）。指定すると巻き戻りを検査する')
    a3.add_argument('--run-id', default='')
    a4 = sub.add_parser('summarize-data'); a4.add_argument('outdir')
    a5 = sub.add_parser('cpu-kernel'); a5.add_argument('dir'); a5.add_argument('--sha', required=True)
    a5.add_argument('--ckpt', default='last', choices=['last', 'best', 'adopted'])
    a5.add_argument('--mine-args', default='', help='mine_asr.py への追加引数（空白区切り）')
    sub.add_parser('store-state')
    a11 = sub.add_parser('base', help='asr/BASE で選んだ元モデルを取ってくる'); a11.add_argument('out')
    a7 = sub.add_parser('fetch-store'); a7.add_argument('dst')
    a12 = sub.add_parser('fetch-output', help='ノートブックの出力を取り込む（fetch_output の説明）')
    for k in ('slug', 'dst', 'must'):
        a12.add_argument(k)
    a8 = sub.add_parser('bundle'); a8.add_argument('dst')
    for k in ('gpu-out', 'cpu-out', 'data-out', 'store-pack', 'rl-out'):
        a8.add_argument('--' + k, default='')
    a9 = sub.add_parser('rl-kernel'); a9.add_argument('dir'); a9.add_argument('--sha', required=True)
    a9.add_argument('--rl-args', default='', help='rl_data.py への追加引数（空白区切り）')
    a = ap.parse_args()
    if a.cmd == 'data-kernel':
        data_kernel(a.dir, a.sha)
    elif a.cmd == 'cpu-kernel':
        cpu_kernel(a.dir, a.sha, a.ckpt, a.mine_args.split())
    elif a.cmd == 'rl-kernel':
        rl_kernel(a.dir, a.sha, a.rl_args.split())
    elif a.cmd == 'store-state':
        st = store_state()
        print(st)
        gh = os.environ.get('GITHUB_OUTPUT')
        if gh:
            with open(gh, 'a') as f:
                f.write(f'store={st}\n')
        sys.exit(0 if st in ('ready', 'none') else 1)
    elif a.cmd == 'base':
        fetch_base(a.out)
    elif a.cmd == 'fetch-store':
        print(fetch_store(a.dst))
    elif a.cmd == 'fetch-output':
        sys.exit(fetch_output(a.slug, a.dst, a.must, split=False) or 0)
    elif a.cmd == 'bundle':
        for n in bundle(a.dst, a.gpu_out, a.cpu_out, a.data_out, a.store_pack, a.rl_out):
            print(' ', n, os.path.getsize(os.path.join(a.dst, n)))
    elif a.cmd == 'summarize-data':
        summarize_data(a.outdir)
        rp = os.path.join(a.outdir, 'result.json')
        ok = os.path.exists(rp) and json.load(open(rp)).get('ok')
        gh = os.environ.get('GITHUB_OUTPUT')
        if gh:  # データ準備が成功したら、そのまま学習へ自動で進む（GPU 枠は学習側の起動前に台帳で確かめる）
            with open(gh, 'a') as f:
                f.write(f'next={"train" if ok else ""}\n')
    elif a.cmd == 'gpu-kernel':
        gpu_kernel(a.dir, a.sha, a.with_store, a.budget_h, a.with_rl, with_extra=a.with_extra, with_talk=a.with_talk)
    elif a.cmd == 'extra-kernel':
        extra_kernel(a.dir, a.sha)
    elif a.cmd == 'failure':
        print(failure(a.log))
    elif a.cmd in ('talk-kernel', 'vote-kernel', 'human-kernel', 'learn-kernel'):
        {'talk-kernel': talk_kernel, 'vote-kernel': vote_kernel, 'human-kernel': human_kernel, 'learn-kernel': learn_kernel}[a.cmd](a.dir, a.sha, a.args.split())
    else:
        res = collect(a.outdir, a.store_dir, a.current, a.run_id, free=True)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        nxt = ''
        if res.get('status') == 'paused' or res.get('train_status') == 'paused':
            nxt = 'train'
        elif res.get('train_status') == 'trained' and res.get('status') != 'evaluated':
            nxt = 'train'  # 学習は終わったが評価の時間が足りなかった → 次の実行で評価だけ行う（DONE があるので学習はしない）
        if res.get('store_refused'):
            nxt = ''  # 保存していないので続きは起動しない（同じ所からやり直すだけになる）
        gh = os.environ.get('GITHUB_OUTPUT')
        if gh:
            with open(gh, 'a') as f:
                f.write(f'next={nxt}\nstore_ready={"1" if res.get("store_ready") else ""}\n'
                        f'store_refused={"1" if res.get("store_refused") else ""}\n')
        if res.get('store_refused'):
            sys.exit(5)  # 保管場所を守るために保存を見送った（実行は赤くして気づけるようにする）


if __name__ == '__main__':
    main()
