"""いまの日本語の音声モデルの「写し」を、介護の用語が雑音の中でも書けるように学ばせる（Kaggle）。アプリのモデルには触れない。

  python -m asr.ja_train data-kernel DIR --sha S            材料を作るノートブック（CPU。asr/ja_data.py）
  python -m asr.ja_train gpu-kernel DIR --sha S --hours 5.5  学習するノートブック（GPU T4 2 枚）
  python -m asr.ja_train judge --now now.json --new new.json  採用してよいかを、下の決まりで判定する

材料と学習の出力は、Kaggle の非公開のノートブックの出力に残る。ネパール語の保管場所（magi-asr-store）と、翻訳の側のものには触れない。
利用者の録音は、学習にも、この確かめにも使わない（Kaggle にも Actions にも置かない）。

採用の決まり（2026-12-24、測る前に決めた。混ぜる割合 SHARES のうち、全部を満たすもののなかで用語がいちばん多く直るものを選ぶ）:
  1. ふだんの会話、短い返事、読み上げ、カフェと家の雑音の中の会話（asr/ja_compare.py の組）で、読みの誤り率が、いまのモデルより
     WORSE ポイントを超えて増えない。声があるのに何も書かなかった本数も増えない
  2. 声の無い音のうち、何か書くのは 120 本に 1 本の割合まで（いまのモデルと同じ）
  3. 介護の用語（asr/ja_terms.py の組）が、用語の直しを通したあとで、静かな所では減らず、雑音の中では GAIN ポイント以上増える
12-26 に、数え方だけを直した（asr/ja_more.py）: 読み上げと声の無い音を 4 倍に増やし、アルファベットのある文は読みの誤りに数えない。
小さな声と離れた声の学習（12-28、学ぶ前に決めた）: 候補は、いまのモデル（v5）+ s ×（学んだ重み − 学ぶ前の重み）、s = 0.25 と 0.5、3 本で 6 つ。
  選ぶ: 小さな声（部屋の音との差 18・12・6 dB）と離れた声（2・4 m）の、「選ぶ側」の読みの誤りの平均がいちばん小さいもの 1 つ。
  使う: その 1 つが「確かめる側」（選ぶのに使っていない声）で、小さな声と離れた声を合わせて GAIN_HARD ポイント以上、確かに（差の 95% の幅の全部が）良くなり、
        静かな会話と読み上げは +0.15、0 dB の雑音の中のほかの人の声は +0.3 ポイントまで、声の無い 480 本に書くのは 4 本まで、介護の用語（静か）は 1 語、
        打ち消しと数の文は 2 文までしか減らないとき。割れた声は、直してから聞かせる形（公開の声で 18 dB の割れが 3.1%）で足りているので、学習では扱わない
  結果（12-28、小さな声と離れた声を両方足した 1 本）: 不採用。選ぶ側 120 文の誤りの平均は、いま 5.61% → s = 0.25 で 5.55、0.5 で 5.7 前後。
        いちばん良い 0.25 でも、差の 95% の幅は -0.31〜+0.21 で、必要な 0.5 に届く見込みが無い。残りの 2 本（片方ずつ）は動かさない
どれか 1 つでも欠ければ、入れ替えない。満たしたときも、最後に利用者の録音をこの作業場所だけで測り、数字を利用者に見せてから決める。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from asr.kaggle_asr import BASES, COMMON, NEMO_ON_GPU, NEMO_VERSION, REPO_URL, _user, _write

DATA_SLUG, GPU_SLUG = 'magi-asr-ja-data', 'magi-asr-ja-gpu'
SHARES = (.3, .5, .7, 1.0)
QUIET, LOUD = ('conv', 'short', 'read'), ('cafe10', 'cafe0', 'home10', 'home0')
WORSE = {**{k: .15 for k in QUIET}, **{k: .5 for k in LOUD}}   # ポイント
WROTE, GAIN = 1 / 120, 2.0
GAIN_HARD = 0.5
LAYERS = 24
# 12-27: 雑音（5 dB）の中で、用語の 4 割が文ごと聞き取れなかった。材料に重ねてある雑音のほかに、学習のたびに、ほかの人の声を強く重ねる（--p-behind）
# 学習率は、このモデルを作った DeNA の追加学習（5e-5）より小さくする。材料が少なく、覚えたことを忘れさせないため
TRAIN_ARGS = ['--keep-vocab', '--epochs', '3', '--train-layers', str(LAYERS), '--lr-enc', '2e-5', '--lr-head', '2e-5', '--llrd', '0.9', '--warmup', '200',
              '--silence-frac', '0.10', '--tts-frac', '0.70', '--fleurs-rep', '2', '--max-batch-sec', '240', '--p-behind', '0.4', '--behind-db', '3,18', '--val-every', '300', '--save-every', '300']
# 12-28: その学習は、本人の声の用語は増えたが、ほかの人の声が強い雑音の中で悪くなり、入れ替えなかった。次は、小さな声（soft）と離れた声（far）に強くする。
# Colab で並べて動かす 1 本ごとに、asr/colab_runs/*.json の env の JA_HARD で選ぶ。うしろの声は、弱めに戻す
if os.environ.get('JA_HARD'):
    TRAIN_ARGS[TRAIN_ARGS.index('--p-behind') + 1], TRAIN_ARGS[TRAIN_ARGS.index('--behind-db') + 1] = '0.25', '5,20'
    TRAIN_ARGS += ['--hard', os.environ['JA_HARD']]
if os.environ.get('JA_VRAM'):     # 1 台で 2 本を動かすとき: 1 本が使ってよい GPU の記憶の割合（バッチを測って決めるときの上限）
    TRAIN_ARGS += ['--vram-frac', os.environ['JA_VRAM']]

END = r'''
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

DATA_ENTRY = COMMON + r'''
try:
    os.makedirs(W, exist_ok=True)
    clone()
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime', 'soundfile', 'scipy', 'pyopenjtalk-plus'])
    os.chdir('/tmp')
    rc, why = supervise([sys.executable, '-u', '-m', 'asr.ja_data', '--out', OUT], wall_ts=T_START + 11 * 3600, env=dict(os.environ, PYTHONPATH=f'{W}/code'))
    if rc:
        raise RuntimeError(f'材料作りが失敗 rc={rc} {why}')
    res['data'] = json.load(open(f'{OUT}/prep_report.json'))
''' + END

GPU_ENTRY = COMMON + r'''
HOURS = __HOURS__
try:
    os.makedirs(W, exist_ok=True)
    clone()
    found = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/prep_report.json', recursive=True)]
    assert found, '材料（magi-asr-ja-data の出力）が添付されていません'
    data = '/tmp/ja_data'
    shutil.copytree(found[0], data)
    res['data'] = json.load(open(f'{data}/prep_report.json'))
''' + NEMO_ON_GPU + r'''    base = '/tmp/base.nemo'
    sh([sys.executable, '-c', 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])', __BASE_URL__, base])
    import torch
    ck, hb, end = f'{OUT}/ck', '/tmp/heartbeat', T_START + (HOURS - 0.2) * 3600
    os.makedirs(ck, exist_ok=True)
    env, devices, state = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1'), max(1, torch.cuda.device_count()), 'failed'
    for attempt in range(5):
        for m in ('PAUSED', 'OOM', 'NAN'):
            if os.path.exists(f'{ck}/{m}'):
                os.remove(f'{ck}/{m}')
        rc, why = supervise([sys.executable, '-u', f'{W}/code/asr/train_asr.py', '--data', data, '--base', base, '--ckpt-dir', ck, '--deadline', str(end),
                             '--devices', str(devices), '--heartbeat', hb] + __TRAIN_ARGS__, wall_ts=end + 600, hb=hb, hb_stale_s=1200, env=env)
        print(f'学習プロセス終了 rc={rc} 理由={why}（{attempt + 1} 回目）', flush=True)
        state = next((m for m in ('DONE', 'PLATEAU', 'DIVERGED', 'PAUSED') if os.path.exists(f'{ck}/{m}')), 'failed')
        if state != 'failed' or time.time() > end - 900:
            break
        if rc == 76 or os.path.exists(f'{ck}/OOM'):      # GPU の記憶が足りない → 1 度に渡す量を半分にして、続きから
            st = json.load(open(f'{ck}/train_state.json'))
            st['batch_sec'] = max(24.0, st.get('batch_sec', 120) / 2)
            json.dump(st, open(f'{ck}/train_state.json', 'w'))
        elif attempt:                                    # 理由の分からない止まり方が続く → 2 枚の同期を疑い、1 枚で
            devices = 1
    st = json.load(open(f'{ck}/train_state.json'))
    res['train'] = {'state': state, **{k: st.get(k) for k in ('start_val', 'best_val', 'batch_sec')}}
    assert os.path.exists(f'{ck}/best.ckpt'), '学習した重みがありません'
    for f in glob.glob(f'{ck}/*.ckpt'):                  # 出力の場所は 20GB まで。続きが要るのは、途中で止まったときだけ
        if os.path.basename(f) != 'best.ckpt' and state != 'PAUSED':
            os.remove(f)
''' + END


def kernel(kdir: str, slug: str, code: str, sources: list[str], gpu: bool) -> None:
    u = _user()
    meta = {'id': f'{u}/{slug}', 'title': slug, 'code_file': 'entry.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': gpu, 'enable_internet': True, 'dataset_sources': [], 'competition_sources': [],
            'kernel_sources': [f'{u}/{s}' for s in sources], 'model_sources': []}
    _write(kdir, code, meta | ({'machine_shape': 'NvidiaTeslaT4'} if gpu else {}))


def entry(template: str, sha: str, hours: float = 0) -> str:
    for k, v in {'__SHA__': repr(sha), '__REPO__': repr(REPO_URL), '__NEMO__': NEMO_VERSION, '__HOURS__': repr(hours),
                 '__BASE_URL__': repr(BASES['dena']), '__TRAIN_ARGS__': repr(TRAIN_ARGS)}.items():
        template = template.replace(k, v)
    return template


def judge(now: dict, new: dict) -> list[str]:
    """採用しない理由（無ければ空）。now と new: {'cer': {組: 読みの誤り率 %}, 'empty': 書かなかった本数, 'wrote': 声の無い音に書いた本数, 'silent': 声の無い音の本数,
    'terms': {'quiet': %, 'noise': %}}。用語は、直しを通したあとの正答。"""
    out = [f'{k}: 誤り率 {now["cer"][k]:.2f} → {new["cer"][k]:.2f}' for k, room in WORSE.items() if new['cer'][k] > now['cer'][k] + room]
    if new['empty'] > now['empty']:
        out.append(f'書かなかった本数 {now["empty"]} → {new["empty"]}')
    if new['wrote'] > round(WROTE * new['silent']):
        out.append(f'声の無い音に書いた {new["wrote"]} 本 / {new["silent"]} 本')
    if new['terms']['quiet'] < now['terms']['quiet']:
        out.append(f'用語（静か） {now["terms"]["quiet"]:.1f} → {new["terms"]["quiet"]:.1f}')
    if new['terms']['noise'] < now['terms']['noise'] + GAIN:
        out.append(f'用語（雑音） {now["terms"]["noise"]:.1f} → {new["terms"]["noise"]:.1f}')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('data-kernel', 'gpu-kernel'):
        p = sub.add_parser(c)
        p.add_argument('dir')
        p.add_argument('--sha', required=True)
        p.add_argument('--hours', type=float, default=5.5, help='GPU を使う時間の上限。利用者に伝えた上限は 6 時間')
    p = sub.add_parser('judge')
    p.add_argument('--now', required=True)
    p.add_argument('--new', required=True)
    a = ap.parse_args()
    if a.cmd == 'data-kernel':
        kernel(a.dir, DATA_SLUG, entry(DATA_ENTRY, a.sha), [], False)
    elif a.cmd == 'gpu-kernel':
        if not 1 <= a.hours <= 6:
            sys.exit('--hours は 1〜6')
        kernel(a.dir, GPU_SLUG, entry(GPU_ENTRY, a.sha, a.hours), [DATA_SLUG], True)
    else:
        why = judge(*(json.load(open(f, encoding='utf-8')) for f in (a.now, a.new)))
        print('採用してよい' if not why else '入れ替えない: ' + ' / '.join(why))


if __name__ == '__main__':
    main()
