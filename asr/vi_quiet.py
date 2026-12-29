"""小さい声で VietASR が何も書かなくなるかを、声の大きさを変えて測る（12-29、利用者の magi.613 のログで、空の区切りが小さい声に偏っていたため）。数字だけ。

  python -m asr.vi_quiet --model NAME=DIR ... --public DIR --work W

音: FLEURS の test（CC BY 4.0）の文と、vi_short と同じ 1〜3 語の切れ端。声の大きさ（RMS、dBFS）を LEVELS にそろえ、-50 dBFS の背景音（augment.background）を足す
（ログの場面の行: 背景 約 -50 dB、文字が出た声 中央 -19 dB、空の声 中央 -34 dB）。「上げる」は、アプリで声を -20 dBFS まで上げてから聞いた場合（背景音も一緒に上がる）。
聞き方はアプリと同じ（vi_short.Hear: 何も書かなければ BLANK_LESS で聞き直す）。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from asr import augment, vi_short, vi_text
from asr import vi_train as vt

LEVELS, BG, LIFT, SENTENCES = (-20, -30, -35, -40, -45), -50, -20, 300


def rms_db(x: np.ndarray) -> float:
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


def at(x: np.ndarray, db: float) -> np.ndarray:
    return (x * 10 ** ((db - rms_db(x)) / 20)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', required=True, help='NAME=DIR')
    ap.add_argument('--public', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    sents = [(x, vi_text.norm(t).split()) for x, t in vt.fleurs('test', a.work, SENTENCES)]
    short = vi_short.pieces(a.work, vi_short.Hear(a.public))
    rng = np.random.default_rng(29)
    sets = {'文': sents, '1-3語': short}
    bg = {k: [at(augment.background(len(x), rng), BG) for x, _ in v] for k, v in sets.items()}
    res = {}
    for name, d in (m.split('=', 1) for m in a.model):
        h = vi_short.Hear(d)
        for k, clips in sets.items():
            for db in LEVELS:
                for lift in (False, True):
                    if lift and db == LEVELS[0]:
                        continue
                    e = dict.fromkeys(('n', 'empty', 'words', 'bad'), 0)
                    for (x, ref), b in zip(clips, bg[k]):
                        y = at(x, db) + b
                        if lift:
                            y = (y * 10 ** ((LIFT - db) / 20)).astype(np.float32)
                        got = h(np.clip(y, -1, 1))
                        er = vi_text.errors(' '.join(ref), ' '.join(got))
                        e['n'] += 1
                        e['empty'] += not got
                        e['words'] += er['n']
                        e['bad'] += er['wrong'] + er['marks'] + er['tone'] + er['missing'] + er['extra']
                    row = f'{name} {k} {db}dB{" 上げる" if lift else ""}'
                    res[row] = {'n': e['n'], 'empty': e['empty'], 'wer': round(100 * e['bad'] / max(1, e['words']), 1)}
                    print(row, res[row], flush=True)
    print('RESULT', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
