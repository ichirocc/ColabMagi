"""割れた大きな声で、雑音を減らす機能が「声なし」と間違える件の線（上限に張り付いた点が 1% 以上なら元の音）を、公開の声で確かめる。

  python -m asr.noise_clip run --ev ev --shard 0/4 --out c0.json
  python -m asr.noise_clip report c*.json

線はもとの音声の担当が本人の録音（割れた 18 dB）で決めたもの。ここでは別の音で確かめる:
  割った声 = ev の conv・read を 6/12/18/24 dB 上げて ±1 で切ったもの。
  割れていない騒がしい声 = ev の cafe10/cafe0/home10/home0。声の無い音 = ev の noise。
合格の線（結果を見る前に決めた）: 割った声で、今のアプリの決め方が「声なし」にした本のうち、線を足すと残る本が 100%。
割れていない騒がしい声で線が雑音を減らす機能を止める本が 1% 以下。声の無い音で線が働く本が 0。線を足して読みの誤り率が悪くなる組が無い（0.1 点まで）。
12-28 03:15 追加: 線が働いた音を補間（spline）してから聞く形も同じ線で判定する（もとのスレッドの本人の声と公開 40 本では、中くらいの割れ 5.4→4.0%、ひどい割れ 8.8→6.0%）。
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
import soundfile as sf

from asr.denoise import Denoiser, loud
from asr.ja_compare import Parakeet, TAIL, load, bare
from asr.noise_share import V5, noisy_db

LIMIT, SHARE_MAX = float(os.environ.get('CLIP_LIMIT', '0.99')), 0.01
# CLIP_CHAIN=hp: 割ったあと、スマホの Recorder と同じ 80 Hz のうなり除け（HighPass.java、16 kHz）を通してから判定する（12-28 追加）
CHAIN = os.environ.get('CLIP_CHAIN', '')
FIX = ('guard', 'spline', 'poly')


def repair(x, how):
    """上限に張り付いた所（40 点以内）を、前後 4 点ずつから描き足し、最後に全体を 0.95 まで下げる（もとのスレッドの declip_and_soft.py の spline と同じ）。
    how='spline' = scipy の 3 次スプライン（not-a-knot）、how='poly' = 8 点に最小二乗で合わせた 3 次式（アプリへ写しやすい形）。"""
    bad = np.abs(x) >= LIMIT
    if bad.sum() < 2:
        return x
    good, y = ~bad, x.astype(np.float64).copy()
    d = np.diff(np.r_[0, bad.astype(int), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        lf, rt = np.arange(max(0, a - 4), a), np.arange(b, min(len(x), b + 4))
        k = np.r_[lf[good[lf]], rt[good[rt]]]
        if len(k) < 4 or b - a > 40:
            continue
        t = np.arange(a, b)
        if how == 'spline':
            from scipy.interpolate import CubicSpline
            v = CubicSpline(k, x[k])(t)
        else:
            c = np.polyfit(k - a, x[k].astype(np.float64), 3)
            v = np.polyval(c, t - a)
        sg = np.sign(x[a])
        y[a:b] = np.where(np.sign(v) == sg, sg * np.clip(np.abs(v), 1, 4), x[a:b])
    m = np.abs(y).max()
    return (y / m * 0.95 if m > 0.95 else y).astype(np.float32)
GAINS = (6, 12, 18, 24)


def high_pass(x, sr=16000, hz=80.0):
    """HighPass.java（RBJ の 2 次 Butterworth）と同じ式。"""
    from scipy.signal import lfilter
    w = 2 * np.pi * hz / sr
    c, al = np.cos(w), np.sin(w) / (2 * np.sqrt(0.5))
    a0 = 1 + al
    return lfilter([(1 + c) / 2 / a0, -(1 + c) / a0, (1 + c) / 2 / a0], [1, -2 * c / a0, (1 - al) / a0], x).astype(np.float32)


def jobs(ev):
    out = []
    for r in load(ev):
        if r['set'] in ('conv', 'read'):
            out += [(f'clip{g}', r, g) for g in GAINS]
        elif r['set'] in ('cafe10', 'cafe0', 'home10', 'home0', 'noise'):
            out.append((r['set'], r, 0))
    return out


def run(ev, shard, out):
    k, n = map(int, shard.split('/'))
    m, d = Parakeet('v5', V5), Denoiser('dpdfnet4.onnx', threads=4)
    hear = lambda y: m.text(j for j, _ in m.decode(m.encode(m.mel(np.concatenate([y.astype(np.float32), TAIL])))))  # noqa: E731
    res = []
    for i, (s, r, g) in enumerate(jobs(ev)[k::n]):
        x = sf.read(f"{ev}/{r['wav']}", dtype='float32')[0]
        if g:
            x = np.clip(x / (np.abs(x).max() + 1e-9) * 10 ** (g / 20), -1, 1).astype(np.float32)
        if CHAIN == 'hp':
            x = high_pass(x)
        c = d(x)
        drop = float(20 * np.log10((loud(c) + 1e-6) / (loud(x) + 1e-6)))
        nd, at = noisy_db(x), float(np.mean(np.abs(x) >= LIMIT))
        app = None if drop < -20 else (0.5 * c + 0.5 * x if nd < 25 else x)
        h = {'app': '' if app is None else hear(app)}
        for f in FIX:
            h[f] = h['app'] if at < SHARE_MAX else hear(x if f == 'guard' else repair(x, f))
        res.append({'set': s, 'text': r['text'], 'noisy': nd, 'drop': drop, 'at': at, **h})
        if i % 100 == 99:
            print(i + 1, flush=True)
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False)


def report(files):
    import jacer
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['set']].append(r)
    ok = True
    print('組 / 本数 / 上限に張り付いた点の割合（中央値・最小） / 線が働いた本 / 今の決め方で声なし → 線を足して声なし / 読みの誤り率 今 → 線')
    for s in sorted(by):
        v = by[s]
        at = np.array([r['at'] for r in v])
        fired = int((at >= SHARE_MAX).sum())
        nv_app = sum(r['drop'] < -20 for r in v)
        nv_guard = sum(r['drop'] < -20 and r['at'] < SHARE_MAX for r in v)
        line = f'{s:8s} {len(v):4d} 本 {np.median(at):.4f} {at.min():.4f}  線 {fired:4d}  声なし {nv_app} → {nv_guard}'
        if s == 'noise':
            line += f"  何か書いた {sum(bool(bare(r['app'])) for r in v)} → {sum(bool(bare(r['guard'])) for r in v)}"
            ok = ok and fired == 0
        else:
            e = np.array([[jacer.error_counts(r['text'], r[k], 'cer_kana').errors for k in ('app',) + FIX] + [len(bare(r['text']))] for r in v if bare(r['text'])], float)
            rate = [100 * e[:, j].sum() / e[:, -1].sum() for j in range(len(FIX) + 1)]
            line += '  ' + ' / '.join(f'{k} {x:.2f}' for k, x in zip(('app',) + FIX, rate))
            for j, k in enumerate(FIX, 1):     # 差（線 − 今）の 95% の幅
                i = np.random.default_rng(0).integers(0, len(e), (2000, len(e)))
                dd = 100 * (e[i, j].sum(1) - e[i, 0].sum(1)) / e[i, -1].sum(1)
                line += f'  {k} {np.percentile(dd, 2.5):+.2f}〜{np.percentile(dd, 97.5):+.2f}'
            worst = max(rate[1:3])
            ok = ok and worst - rate[0] <= 0.1 and nv_guard == 0 if s.startswith('clip') else ok and fired <= 0.01 * len(v) and worst - rate[0] <= 0.1
        print(line)
    print('合格（guard と spline）' if ok else '不合格（guard か spline）', '。poly はアプリへ写す形の参考')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run'); p.add_argument('--ev', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    run(a.ev, a.shard, a.out) if a.cmd == 'run' else report(a.files)


if __name__ == '__main__':
    main()
