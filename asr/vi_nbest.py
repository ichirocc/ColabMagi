"""VietASR（v4）が迷った音節を、前後の文で選び直す余地があるかを測る（12-31、写真の読み取りの「迷った字を前後の文で選ぶ」の水平展開）。文は出さない。数字だけ。

  python -m asr.vi_nbest --model DIR --work W

聞き方はアプリの zipformer.rs と同じ貪欲法（asr/vi_quiet.App）。書いた音節ごとに、joiner の 2〜6 番目の候補と、1 番目との確からしさの差（自然対数）を残す。
数えるのは「上限」: 迷った音節（1 番目の確率が SURE 未満）を候補で置きかえれば正しい語になる誤りが、誤り全体のどれだけか（言葉のモデルがいくら良くても、
これより多くは直らない）。あわせて、迷ったが正しかった語の数（選び直しが壊しうる語）を数える。
音: FLEURS の dev（読み上げ、CC BY 4.0）と VietMed の test（医療の話し言葉、CC BY-NC-ND 4.0 = 測るだけ、配らない）。
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

from asr import vi_short, vi_text
from asr import vi_train as vt
from asr.vi_quiet import App

TOP = 5
SURES = (0.5, 0.8, 0.95, 1.01)                                             # 1.01 = 迷いを問わず全部


class Nbest(App):
    def decode(self, enc: np.ndarray, less: float):
        """(語ごとの [(音節の文字, 確率, [(候補の文字, 対数の差)])], 点数)"""
        pred = lambda a, b: self.dec.run(None, {'y': np.array([[a, b]], np.int64)})[0]  # noqa: E731
        last, toks, total, n = [-1, 0], [], 0.0, 0
        p = pred(*last)
        for frame in enc:
            y = self.join.run(None, {'encoder_out': frame[None], 'decoder_out': p})[0][0].astype(np.float64)
            z = y.copy()
            z[0] -= less
            k = int(z.argmax())
            if k in (0, 2):
                continue
            lp = y - y[k] - np.log(np.exp(y - y[k]).sum())                # 対数確率
            total += lp[k]
            n += 1
            alt = [int(i) for i in np.argsort(-lp) if i not in (0, 2, k)][:TOP]
            said = np.delete(y, [0, 2])                                   # 確率は「何も書かない」を除いて数える（書く枠のずれを迷いと数えないため。12-31 の机上検証で直した）
            toks.append((self.vocab[k], float(1 / np.exp(said - y[k]).sum()), [(self.vocab[i], float(lp[i] - lp[k])) for i in alt]))
            last = [last[1], k]
            p = pred(*last)
        return toks, (total / n if n else 0.0)

    def __call__(self, x: np.ndarray):
        f = vt.fbank(x).numpy()[None]
        if f.shape[1] < 9:
            return []
        enc = self.enc.run(None, {'x': f, 'x_lens': np.array([f.shape[1]], np.int64)})[0][0]
        toks, _ = self.decode(enc, 0.0)
        if not toks:
            toks, _ = self.decode(enc, vi_short.BLANK_LESS)
        return toks


def words(toks) -> list[list]:
    """語ごとの音節の並び（▁ で始まる音節が語の始まり）"""
    out: list[list] = []
    for t in toks:
        if t[0].startswith('\u2581') or not out:
            out.append([])
        out[-1].append(t)
    return out


def text_of(w, swap: dict | None = None) -> str:
    return vi_text.norm(''.join((swap or {}).get(i, t[0]) for i, t in enumerate(w)).replace('\u2581', ' '))


def candidates(w, sure: float) -> set[str]:
    """迷った音節を 1 つだけ候補に置きかえた語（norm した形）"""
    out = set()
    for i, t in enumerate(w):
        if t[1] < sure:
            for c, _ in t[2]:
                if c.startswith('\u2581') == t[0].startswith('\u2581') or i == 0:
                    out.add(text_of(w, {i: c}))
    return out


def count(clips, hear) -> dict:
    r = collections.Counter()
    for x, ref in clips:
        ws = words(hear(x))
        hyp = [text_of(w) for w in ws]
        cand = {}
        for j, w in enumerate(ws):
            for s in SURES:
                cand[j, s] = candidates(w, s)
        refw = vi_text.norm(ref).split()
        flat, owner = [], []
        for j, h in enumerate(hyp):
            for part in h.split():
                flat.append(part)
                owner.append(j)
        k = 0
        for a, b in vi_text.align(refw, flat):
            r['n'] += a is not None
            r['right'] += a is not None and a == b
            if a is None:
                r['extra'] += 1
            elif b is None:
                r['missing'] += 1
            if b is not None:
                j = owner[k]
                k += 1
                if a is not None and a != b:
                    r['sub'] += 1
                    r['sub_tone'] += vi_text.no_tone(a) == vi_text.no_tone(b)
                    for s in SURES:
                        r[f'fix@{s}'] += any(a in c.split() for c in cand[j, s])
                elif a == b:
                    for s in SURES:
                        r[f'risk@{s}'] += any(t[1] < s for t in ws[j])
    return dict(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--n', type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    hear = Nbest(a.model)
    sets = {'read_dev': vt.fleurs('dev', a.work, a.n),
            'care_test': [(vt.sound(r['audio']['bytes']), r['text']) for i, r in enumerate(vt.table(vt.get(vt.MED + 'test-00000-of-00001.parquet', f'{a.work}/med_test.parquet'), ['audio', 'text'])) if i % 2 == 0][:a.n]}
    res = {k: count(v, hear) for k, v in sets.items()}
    print('RESULT', json.dumps(res, ensure_ascii=False))
    for k, r in res.items():
        err = r['sub'] + r['missing'] + r['extra']
        print(f"{k}: 語 {r['n']}、誤り {err}（置きかえ {r['sub']}、うち声調だけ {r['sub_tone']}）")
        for s in SURES:
            print(f"  迷い = 確率 {s} 未満: 候補で直せる置きかえ {r[f'fix@{s}']}（誤りの {100 * r[f'fix@{s}'] / max(1, err):.1f}%）、迷ったが正しい語 {r[f'risk@{s}']}")


if __name__ == '__main__':
    main()
