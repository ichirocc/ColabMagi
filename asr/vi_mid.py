"""長い話を、話している途中に STEP 秒ごとに聞いて、言葉の間で区切る案を、ベトナム語（VietASR v3・v4）で測る（会話の流れの担当の
/mnt/project-files/rust-flow/cut/mid.py と同じ手順。12-29）。数字だけ。

  python -m asr.vi_mid --model v3=DIR --model v4=DIR --work W

声: FLEURS vi dev（CC BY 4.0）を 3 本ずつ、0.2 秒の間でつないだもの（音の大きさをそろえ、前後の静かな所を切る）。
w = 全体を一度に聞く（encoder が受けない長さのものは除く）、a = CAP 秒ごとに切る、c = 途中で聞き、すき間（GAP 秒以上）で切って先に聞いた文字をそのまま使う、b = c の切れ目で聞き直す。
誤りは語の誤り率（vi_text.errors）。待ち = 区切りの最初の言葉が聞き取りに回るまでの秒数（mid.py の waitN と同じ数え方）。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st

import numpy as np

from asr import vi_short, vi_text
from asr import vi_train as vt
from asr.long_clips import pauses

SR, CAP, STEP, MINP, N = 16000, 13.0, 3.0, 4.0, 40


def trim(x: np.ndarray) -> np.ndarray:
    x = x * (.05 / float(np.sqrt(np.mean(x ** 2) + 1e-12)))
    v = np.where(~pauses(x))[0]
    return x[max(0, v[0] * 160 - 800):min(len(x), (v[-1] + 1) * 160 + 2400)].astype(np.float32)


def streams(work: str) -> list:
    rows, out = [], []
    for x, t in vt.fleurs('dev', work, 10_000):
        if not rows or rows[-1][1] != t:          # FLEURS は同じ文を別の人が読んだものが続く
            rows.append((x, t))
    gap = np.zeros(int(.2 * SR), np.float32)
    for i in range(0, len(rows) - 2, 3):
        g = rows[i:i + 3]
        out.append((np.concatenate(sum(([trim(x), gap] for x, _ in g), [])[:-1]), ' '.join(t for _, t in g)))
    return out[::max(1, len(out) // N)][:N]


def run(h: vi_short.Hear, data: list, gap: float) -> dict:
    def hear(x):
        if len(x) < .3 * SR:                   # アプリも 9 フレームより短い音は聞かない
            return []
        r = h.result(x)
        return list(zip(r.tokens, r.timestamps))

    txt = lambda toks: ''.join(k for k, _ in toks)  # noqa: E731
    tot = {k: [0, 0] for k in 'wabc'}
    wait_a, wait_n, cuts, caps, too_long = [], [], 0, 0, 0
    add = lambda k, hyp, ref: [tot[k].__setitem__(i, tot[k][i] + v) for i, v in enumerate(err(ref, hyp))]  # noqa: E731
    for x, ref in data:
        d = len(x) / SR
        try:                                   # 長すぎると書き出した encoder が受けない（約 50 秒で落ちた）。そのときは w に数えない
            add('w', txt(hear(x)), ref)
        except RuntimeError:
            too_long += 1
        out, s = [], 0.0
        while s < d:
            t = min(d, s + CAP)
            out.append(txt(hear(x[int(s * SR):int(t * SR)])))
            wait_a.append(t - s)
            s = t
        add('a', ' '.join(out), ref)
        ob, oc, s, t = [], [], 0.0, MINP
        while True:
            t = min(t, d)
            toks = hear(x[int(s * SR):int(t * SR)])
            if t >= d:
                ob.append(txt(toks)); oc.append(txt(toks)); wait_n.append(t - s)
                break
            idx = [i for i in range(len(toks) - 3) if toks[i + 1][1] - toks[i][1] >= gap and toks[i + 1][0].startswith((' ', '▁'))]
            idx = sorted(idx, key=lambda i: toks[i + 1][1] - toks[i][1])[-1:]
            if idx:
                i = idx[-1]
                cut = s + (toks[i][1] + toks[i + 1][1]) / 2
                oc.append(txt(toks[:i + 1])); ob.append(txt(hear(x[int(s * SR):int(cut * SR)])))
                wait_n.append(t - s); cuts += 1
                s = cut
                t = max(t + STEP, s + MINP) if t - s < MINP else t + STEP
            elif t - s >= CAP:
                ob.append(txt(toks)); oc.append(txt(toks)); wait_n.append(t - s); caps += 1
                s, t = t, t + MINP
            else:
                t += STEP
        add('b', ' '.join(ob), ref)
        add('c', ' '.join(oc), ref)
    return {'gap': gap, 'wer': {k: round(100 * v[0] / max(1, v[1]), 2) for k, v in tot.items()}, 'words': tot['w'][1], 'w_too_long': too_long, 'gap_cuts': cuts, 'cap_cuts': caps,
            'wait_first_word_A': round(st.median(wait_a), 1), 'wait_first_word_N': round(st.median(wait_n), 1), 'p90N': round(sorted(wait_n)[int(len(wait_n) * .9)], 1)}


def err(ref: str, hyp: str) -> tuple[int, int]:
    e = vi_text.errors(ref, hyp)
    return e['wrong'] + e['marks'] + e['tone'] + e['missing'] + e['extra'], e['n']


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', required=True, help='NAME=DIR')
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    data = streams(a.work)
    print('streams', len(data), round(sum(len(x) for x, _ in data) / SR), 's', flush=True)
    for name, d in (m.split('=', 1) for m in a.model):
        h = vi_short.Hear(d)
        for gap in (.16, .32):
            print('RESULT', name, json.dumps(run(h, data, gap)), flush=True)


if __name__ == '__main__':
    main()
