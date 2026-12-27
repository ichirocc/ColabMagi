"""割れた大きな声で、雑音を減らす機能が「声なし」と間違える件の線（上限に張り付いた点が 1% 以上なら元の音）を、公開の声で確かめる。

  python -m asr.noise_clip run --ev ev --shard 0/4 --out c0.json
  python -m asr.noise_clip report c*.json

線はもとの音声の担当が本人の録音（割れた 18 dB）で決めたもの。ここでは別の音で確かめる:
  割った声 = ev の conv・read を 6/12/18/24 dB 上げて ±1 で切ったもの。
  割れていない騒がしい声 = ev の cafe10/cafe0/home10/home0。声の無い音 = ev の noise。
合格の線（結果を見る前に決めた）: 割った声で、今のアプリの決め方が「声なし」にした本のうち、線を足すと残る本が 100%。
割れていない騒がしい声で線が雑音を減らす機能を止める本が 1% 以下。声の無い音で線が働く本が 0。線を足して読みの誤り率が悪くなる組が無い（0.1 点まで）。
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np
import soundfile as sf

from asr.denoise import Denoiser, loud
from asr.ja_compare import Parakeet, TAIL, load, bare
from asr.noise_share import V5, noisy_db

LIMIT, SHARE_MAX = 0.99, 0.01
GAINS = (6, 12, 18, 24)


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
        c = d(x)
        drop = float(20 * np.log10((loud(c) + 1e-6) / (loud(x) + 1e-6)))
        nd, at = noisy_db(x), float(np.mean(np.abs(x) >= LIMIT))
        app = None if drop < -20 else (0.5 * c + 0.5 * x if nd < 25 else x)
        guard = x if at >= SHARE_MAX else app
        h_app = '' if app is None else hear(app)
        h_guard = h_app if guard is app else ('' if guard is None else hear(guard))
        res.append({'set': s, 'text': r['text'], 'noisy': nd, 'drop': drop, 'at': at, 'app': h_app, 'guard': h_guard})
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
            e = np.array([[jacer.error_counts(r['text'], r[k], 'cer_kana').errors for k in ('app', 'guard')] + [len(bare(r['text']))] for r in v if bare(r['text'])], float)
            a, b = 100 * e[:, 0].sum() / e[:, 2].sum(), 100 * e[:, 1].sum() / e[:, 2].sum()
            line += f'  {a:.2f} → {b:.2f}'
            ok = ok and b - a <= 0.1 and nv_guard == 0 if s.startswith('clip') else ok and fired <= 0.01 * len(v) and b - a <= 0.1
        print(line)
    print('合格' if ok else '不合格')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run'); p.add_argument('--ev', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    run(a.ev, a.shard, a.out) if a.cmd == 'run' else report(a.files)


if __name__ == '__main__':
    main()
