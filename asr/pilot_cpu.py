"""仕上げの段（全 17 層。3a = 追加学習、3b = 報酬つきの学習）の小さな試し学習を、無料の CPU の機械でする。GPU を使う前に、どれだけ伸びるか・壊れないかを数字で見る。

  ASR_BASE=indic python asr/pilot_cpu.py --lr-enc 5e-5 --lr-head 2e-4 --data D --rl R --extra E                       # 3a を、学習前のモデルから
  ASR_BASE=indic python asr/pilot_cpu.py --stage s3b --weights model --lr-enc 5e-6 --lr-head 5e-5 --data D --rl R …   # 3b を、いま採用中のモデルから
  ASR_BASE=indic python asr/pilot_cpu.py --stage s3n --weights "before_s3a model 0.7" --lr-enc 3e-5 --lr-head 1e-4 --count C/count …     # 数の学び直しを、混ぜた重みから

本番と同じプログラム（train_asr.py / eval_asr.py）、同じ混ぜ方で、量だけを 1 割ほどに減らす（--limit = 介護の文の件数）。学習率は、この短い学習の中で
上がって下がりきる。学習前と学習後を、同じ音で測って比べる。出すのは数字だけ（文は出さない）。モデルは残さない。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from asr import kaggle_asr as ka  # noqa: E402

SETS = 'eval_confirm,eval_silence,eval_care2,eval_short,eval_foreign,eval_noise'
COUNT_CLIPS = 11_850   # 本番で混ぜる、数を言う声の本数


def rate(row: dict, key: str) -> float | None:
    """探索側と確認側を合わせた割合（件数で重み付け）。"""
    sides = [(b.get(key), b.get('term_n') if key == 'term_recall' else b['n']) for b in (row.get('by_side') or {}).values()]
    sides = [(v, n) for v, n in sides if v is not None and n]
    return sum(v * n for v, n in sides) / sum(n for _, n in sides) if sides else row.get(key)


def table(a: dict, b: dict) -> list[str]:
    out = []
    for name, key, what in (('eval_confirm', 'cer', '自然な声の文（FLEURS test）の文字の誤り'), ('eval_care2', 'cer', '介護の文の文字の誤り'),
                            ('eval_care2', 'term_recall', '介護の言葉が正しい割合'), ('eval_short', 'exact', '短い言葉が完全に正しい割合'),
                            ('eval_silence', 'hallucination_rate', '無音に書いた割合'), ('eval_noise', 'hallucination_rate', '本物の雑音に書いた割合'),
                            ('eval_foreign', 'hallucination_rate', '日本語の声に書いた割合'), ('eval_count', 'numbers', '数を言う声で、数が全部正しい割合'),
                            ('eval_confirm', 'numbers', '自然な声の文で、数が全部正しい割合（数のある文だけ）')):
        x, y = rate(a.get(name) or {}, key), rate(b.get(name) or {}, key)
        if x is not None and y is not None:
            out.append(f'RESULT {what}: {x * 100:.1f}% → {y * 100:.1f}%（{b[name].get("numbers_n") if key == "numbers" else b[name]["n"]} 本）')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='s3a', choices=[n for n, _ in ka.S3_ALL])
    ap.add_argument('--weights', default='', help='出発点にする、保管場所の adopted/ の重み（model = いま採用中、before_s3b = 3b の前）。「A B 割合」なら 2 つを混ぜたもの。空 = 学習前のモデル')
    ap.add_argument('--lr-enc', required=True)
    ap.add_argument('--lr-head', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--rl', required=True)
    ap.add_argument('--extra', default='')
    ap.add_argument('--count', default='', help='数を言う声（num_data.py の出力の count）。少ない声で試すときは、混ぜる割合が本番と同じになるよう、行を繰り返す')
    ap.add_argument('--work', default='/tmp/pilot')
    ap.add_argument('--limit', default='2800', help='介護の文の件数（全体で 24,581 件。ほかも同じ割合で減る）')
    ap.add_argument('--eval-limit', default='240')
    ap.add_argument('--batch-sec', default='48', help='CPU の RAM 16GB に入る大きさ')
    ap.add_argument('--more', default='', help='train_asr.py に足す設定（試し用）')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    base, start, t0 = f'{a.work}/base.nemo', f'{a.work}/start.ckpt', time.time()
    ka.fetch_base(base)

    def run(prog: str, *args: str) -> None:
        with open(f'{a.work}/log.txt', 'ab') as f:
            rc = subprocess.call([sys.executable, '-u', f'{HERE}/{prog}', '--data', a.data, '--base', base, *args], stdout=f, stderr=subprocess.STDOUT)
        if rc:
            print(re.sub('[\u0900-\u097f]+', '…', open(f'{a.work}/log.txt', encoding='utf-8', errors='replace').read()[-3000:]))
            raise SystemExit(f'{prog} が失敗しました rc={rc}')
        print(f'[{(time.time() - t0) / 60:.0f} 分] {prog} 終わり', flush=True)
    measure = ['--rl-data', a.rl, '--sets', SETS + (',eval_count' if a.count else ''), '--limit', a.eval_limit]
    if a.count:
        measure += ['--count-data', a.count]
        with open(f'{a.count}/manifests/train_count.jsonl', encoding='utf-8') as f:
            rows = f.readlines()
        with open(f'{a.count}/manifests/train_count.jsonl', 'w', encoding='utf-8') as f:
            f.writelines(rows * max(1, round(COUNT_CLIPS / len(rows))))
    if a.weights:
        from asr import mix_eval
        *names, x = a.weights.split() if ' ' in a.weights else (a.weights, '')
        f = mix_eval.fetch_weights(names, a.work)
        if x:
            mix_eval.blend(f[names[0]], f[names[1]], float(x), start)
        else:
            os.replace(f[names[0]], start)
        run('eval_asr.py', '--model', f'nemo:{start}', '--out', f'{a.work}/before.json', *measure)
    else:
        run('eval_asr.py', '--model', 'base:', '--save', start, '--out', f'{a.work}/before.json', *measure)
    args = ka.with_args(dict(ka.S3_ALL)[a.stage], {'--lr-enc': a.lr_enc, '--lr-head': a.lr_head, '--epochs': '1', '--batch-sec': a.batch_sec, '--limit': a.limit,
                              '--val-every': '300', '--val-limit': '120', '--save-every': '100000', '--workers': '1'})
    run('train_asr.py', '--ckpt-dir', f'{a.work}/ck', '--rl-data', a.rl, '--extra-data', a.extra, *(('--count-data', a.count) if a.count else ()),
        '--init-from', start, *args, *a.more.split())
    lines = open(f'{a.work}/log.txt', encoding='utf-8', errors='replace').read().split('\n')
    print('\n'.join(x[:200] for x in lines if any(k in x for k in ('🔎', '📈', '🎯', '学習データ:', '🛑', '⏹️', '✅'))))
    run('eval_asr.py', '--model', f'nemo:{a.work}/ck/best.ckpt', '--out', f'{a.work}/after.json', '--prev', f'{a.work}/before.json', *measure)
    x, y = (json.load(open(f'{a.work}/{n}.json')) for n in ('before', 'after'))
    print(f'RESULT {a.stage}（出発点 {a.weights or "学習前"}）学習率 {a.lr_enc} / {a.lr_head}')
    print('\n'.join(table(x, y)))
    print('RESULT 判定:', json.dumps(y.get('decision'), ensure_ascii=False))


if __name__ == '__main__':
    main()
