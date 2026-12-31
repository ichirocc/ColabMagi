"""VietASR（v4）が書いた語と語の間の長さで、文の切れ目がどれだけ当たるかを数える（高精度モードの担当の問い、12-31）。数字だけ。

  python -m asr.vi_gap --model DIR --work W

間 = 次の語の最初の音節を書いた時刻 − 前の語の最後の音節を書いた時刻（encoder の 40 ms 枠の番号から。無音の長さそのものではなく、音節 1 つぶんほどの長さを含む）。
声:
  cut0   FLEURS vi dev（CC BY 4.0）を 3 本ずつ、前後の静かな所を切ってすき間なしでつないだもの（切れ目の無音がいちばん短い、厳しい側）
  cut2   同じものを 0.2 秒のすき間でつないだもの（asr/vi_mid.py と同じ）
  raw    録音のまま（前後の無音を残して）つないだもの（実際より切れ目が長く出る、甘い側）
  care   VietMed test（医療の話し言葉、CC BY-NC-ND 4.0、測るだけ）の 1 発話ずつ。本当の切れ目は分からないので、文の途中の間がどれだけ長く出るかだけを見る
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from asr import vi_short
from asr import vi_train as vt
from asr.vi_mid import trim
from asr.vi_quiet import App

SR, FRAME, LINES = 16000, 0.04, (0.2, 0.3, 0.4, 0.6, 0.8)


class Timed(App):
    def decode(self, enc: np.ndarray, less: float):
        """[(音節, 枠の番号)]"""
        pred = lambda a, b: self.dec.run(None, {'y': np.array([[a, b]], np.int64)})[0]  # noqa: E731
        last, out = [-1, 0], []
        p = pred(*last)
        for t, frame in enumerate(enc):
            y = self.join.run(None, {'encoder_out': frame[None], 'decoder_out': p})[0][0]
            z = y.copy()
            z[0] -= less
            k = int(z.argmax())
            if k in (0, 2):
                continue
            out.append((self.vocab[k], t))
            last = [last[1], k]
            p = pred(*last)
        return out

    def __call__(self, x: np.ndarray):
        f = vt.fbank(x).numpy()[None]
        if f.shape[1] < 9:
            return []
        enc = self.enc.run(None, {'x': f, 'x_lens': np.array([f.shape[1]], np.int64)})[0][0]
        return self.decode(enc, 0.0) or self.decode(enc, vi_short.BLANK_LESS)


def gaps(toks) -> list[tuple[float, float]]:
    """語と語の間ごとに（前の語の最後の時刻, 次の語の最初の時刻）秒"""
    starts = [i for i, (s, _) in enumerate(toks) if s.startswith('\u2581') and i > 0]
    return [(toks[i - 1][1] * FRAME, toks[i][1] * FRAME) for i in starts]


def joined(work: str, how: str):
    rows = []
    for x, t in vt.fleurs('dev', work, 10_000):
        if not rows or rows[-1][1] != t:
            rows.append((x, t))
    for i in range(0, len(rows) - 2, 3):
        parts = [trim(x) if how != 'raw' else (x * (.05 / float(np.sqrt(np.mean(x ** 2) + 1e-12)))).astype(np.float32) for x, _ in rows[i:i + 3]]
        gap = np.zeros(int((.2 if how == 'cut2' else 0) * SR), np.float32)
        x, joins = [], []
        for k, p in enumerate(parts):
            if k:
                x.append(gap)
                joins.append(sum(len(y) for y in x) / SR - len(gap) / SR / 2)
            x.append(p)
        x = np.concatenate(x)
        if len(x) <= 28 * SR:                                             # encoder が一度に受ける長さまで
            yield x, joins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    hear, res = Timed(a.model), {}
    for how in ('cut0', 'cut2', 'raw'):
        r = {'streams': 0, 'joins': 0, **{f'hit@{s}': 0 for s in LINES}, **{f'mid@{s}': 0 for s in LINES}, 'gaps': 0}
        for x, joins in joined(a.work, how):
            g = gaps(hear(x))
            r['streams'] += 1
            r['joins'] += len(joins)
            r['gaps'] += len(g)
            for s in LINES:
                long = [(b, e) for b, e in g if e - b >= s]
                on = [any(b - .2 <= j <= e + .2 for j in joins) for b, e in long]          # 書いた時刻はずれるので 0.2 秒の余裕
                r[f'mid@{s}'] += on.count(False)
                r[f'hit@{s}'] += sum(any(b - .2 <= j <= e + .2 for b, e in long) for j in joins)
        res[how] = r
        print(how, json.dumps(r), flush=True)
    care = [vt.sound(row['audio']['bytes']) for i, row in enumerate(vt.table(vt.get(vt.MED + 'test-00000-of-00001.parquet', f'{a.work}/med_test.parquet'), ['audio'])) if i % 2 == 0][:400]
    r = {'utterances': 0, 'gaps': 0, **{f'mid@{s}': 0 for s in LINES}}
    for x in care:
        g = gaps(hear(x))
        r['utterances'] += 1
        r['gaps'] += len(g)
        for s in LINES:
            r[f'mid@{s}'] += sum(e - b >= s for b, e in g)
    res['care'] = r
    print('care', json.dumps(r), flush=True)
    print('RESULT', json.dumps(res))
    for how in ('cut0', 'cut2', 'raw'):
        r = res[how]
        print(f"{how}: {r['streams']} 本、文の切れ目 {r['joins']}、語の間 {r['gaps']}")
        for s in LINES:
            print(f"  {s} 秒以上: 切れ目に当たった {r[f'hit@{s}']} / {r['joins']}、文の途中 {r[f'mid@{s}']}")
    r = res['care']
    print(f"care（話し言葉 1 発話ずつ、切れ目は不明）: {r['utterances']} 発話、語の間 {r['gaps']}: " + '、'.join(f"{s} 秒以上 {r[f'mid@{s}']}" for s in LINES))


if __name__ == '__main__':
    main()
