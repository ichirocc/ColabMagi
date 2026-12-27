"""医療の本物の話し言葉（VietMed の test、MIT）を、いまのモデルと学び直したモデルに聞かせ、2 つの文の表を作る。翻訳の担当が、薬の量や体の部位の書かれ方を見るため。

  python asr/vi_texts.py --now DIR --new DIR --out t.tsv

まだ入れていないモデルの文なので、表は暗号化して渡す。記録に出すのは数字だけ。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import vi_export, vi_train as vt  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for x in ('--now', '--new', '--out'):
        ap.add_argument(x, required=True)
    a = ap.parse_args()
    path = vt.get(vt.MED + 'test-00000-of-00001.parquet', 'med_test.parquet')
    rows = [(vt.sound(r['audio']['bytes']), r['text']) for r in vt.table(path, ['audio', 'text'])]
    total, rows = len(rows), [r for r in rows if len(r[0]) <= vt.LONGEST * vt.SR]     # ONNX の形は、1 本 40 秒より長い声を受け取れない。学習と判定と同じ 20 秒まで
    clips = [np.pad(x, (0, max(0, vt.SR - len(x)))) for x, _ in rows]  # 1 秒より短い声は、モデルの最初の層に足りないことがある
    said = [vi_export.hear(d, clips) for d in (a.now, a.new)]
    with open(a.out, 'w', encoding='utf-8') as f:
        f.writelines('\t'.join(r) + '\n' for r in [('reference', 'now', 'new'), *zip((t for _, t in rows), *said)])
    print(len(rows), '/', total, '本。語の誤り（いま・新しい）', *(f'{vt.rate(vt.wrong(rows, t)):.2f}%' for t in said))
