"""小さい声で VietASR が何も書かなくなるかを、声の大きさを変えて測る（12-29、利用者の magi.613 のログで、空の区切りが小さい声に偏っていたため）。数字だけ。

  python -m asr.vi_quiet --model NAME=DIR ... --public DIR --work W

音: FLEURS の test（CC BY 4.0）の文と、vi_short と同じ 1〜3 語の切れ端。声の大きさ（RMS、dBFS）を LEVELS にそろえ、-50 dBFS の背景音（augment.background）を足す
（ログの場面の行: 背景 約 -50 dB、文字が出た声 中央 -19 dB、空の声 中央 -34 dB）。「上げる」は、アプリで声を -20 dBFS まで上げてから聞いた場合（背景音も一緒に上がる）。
聞き方はアプリの実行部（zipformer.rs の transcribe）と同じ: 貪欲に読み、何も書かなければ BLANK_LESS で聞き直す。点（score）は書いた字の
対数確率の平均（聞き直しのときも、blank から引く前の確率で数える）。点の線（THRESHOLDS）より下を捨てたら、正しく聞けた文や切れ端をいくつ失うかも数える。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from asr import augment, vi_short, vi_text
from asr import vi_train as vt

LEVELS, BG, LIFT, SENTENCES = (-20, -30, -35, -40, -45), -50, -20, 300
THRESHOLDS = (-1.0, -1.2, -1.5)


def rms_db(x: np.ndarray) -> float:
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


def at(x: np.ndarray, db: float) -> np.ndarray:
    return (x * 10 ** ((db - rms_db(x)) / 20)).astype(np.float32)


class App:
    """zipformer.rs の transcribe と同じ聞き方（features は vi_train.fbank）。"""

    def __init__(self, d: str):
        import onnxruntime as ort
        f = vi_short.files(d)
        o = ort.SessionOptions()
        o.intra_op_num_threads = os.cpu_count()
        self.enc, self.dec, self.join = (ort.InferenceSession(x, o, providers=['CPUExecutionProvider']) for x in f[:3])
        self.vocab = [ln.rsplit(' ', 1)[0] if ln.strip() else ' ' for ln in open(f[3], encoding='utf-8').read().split('\n') if ln]

    def decode(self, enc: np.ndarray, less: float):
        pred = lambda a, b: self.dec.run(None, {'y': np.array([[a, b]], np.int64)})[0]  # noqa: E731
        last, text, total, n = [-1, 0], '', 0.0, 0
        p = pred(*last)
        for frame in enc:
            y = self.join.run(None, {'encoder_out': frame[None], 'decoder_out': p})[0][0]
            z = y.copy()
            z[0] -= less
            k = int(z.argmax())
            if k in (0, 2):
                continue
            total -= float(np.log(np.exp((y - y[k]).astype(np.float64)).sum()))
            n += 1
            text += self.vocab[k]
            last = [last[1], k]
            p = pred(*last)
        return text.replace('\u2581', ' ').strip(), (total / n if n else 0.0)

    def __call__(self, x: np.ndarray):
        f = vt.fbank(x).numpy()[None]
        if f.shape[1] < 9:
            return [], 0.0
        enc = self.enc.run(None, {'x': f, 'x_lens': np.array([f.shape[1]], np.int64)})[0][0]
        text, score = self.decode(enc, 0.0)
        if not text:
            text, score = self.decode(enc, vi_short.BLANK_LESS)
        return vi_text.norm(text).split(), score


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
        h, ref_h = App(d), vi_short.Hear(d)
        same = sum(h(x)[0] == ref_h(x) for x, _ in sents[:40])
        print(name, 'アプリと同じ聞き方 vs sherpa-onnx: 40 文中', same, '文が同じ字', flush=True)
        for k, clips in sets.items():
            for db in LEVELS:
                for lift in (False, True):
                    if lift and db == LEVELS[0]:
                        continue
                    e = dict.fromkeys(('n', 'empty', 'words', 'bad'), 0)
                    scores = []
                    for (x, ref), b in zip(clips, bg[k]):
                        y = at(x, db) + b
                        if lift:
                            y = (y * 10 ** ((LIFT - db) / 20)).astype(np.float32)
                        got, sc = h(np.clip(y, -1, 1))
                        if got:
                            scores.append((sc, got == ref))
                        er = vi_text.errors(' '.join(ref), ' '.join(got))
                        e['n'] += 1
                        e['empty'] += not got
                        e['words'] += er['n']
                        e['bad'] += er['wrong'] + er['marks'] + er['tone'] + er['missing'] + er['extra']
                    row = f'{name} {k} {db}dB{" 上げる" if lift else ""}'
                    q = np.percentile([sc for sc, _ in scores], (1, 5, 50)).round(2).tolist() if scores else []
                    res[row] = {'n': e['n'], 'empty': e['empty'], 'wer': round(100 * e['bad'] / max(1, e['words']), 1), 'score_p1_p5_p50': q,
                                'below': {t: [sum(sc < t for sc, _ in scores), sum(sc < t and ok for sc, ok in scores)] for t in THRESHOLDS}}
                    print(row, res[row], flush=True)
    print('RESULT', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
