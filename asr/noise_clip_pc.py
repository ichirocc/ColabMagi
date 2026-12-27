"""割れた大きな声の描き足しを、パソコン版の入力の流れ（48 kHz で割れる → 16 kHz へ変換 → 80 Hz のうなり除け）を通した音で測る（MPtranslation PR 171、線 0.97）。

  python -m asr.noise_clip_pc prep --ev ev --shard 0/4 --out p0           48 kHz で割った音と、割れていない騒がしい音を作る（list.txt）
  pc_chain p0/list.txt > p0/flags.tsv                                    パソコン版のコードで流す（asr/pc_chain/pc_chain.rs）
  python -m asr.noise_clip_pc hear --dir p0 --out r0.json                 流した音と描き足した音を文字にする
  python -m asr.noise_clip_pc report r*.json

合格の線（結果を見る前に決めた）: 割った声の組（12/18/24 dB）それぞれで、描き足した音の読みの誤り率が流しただけの音より低く、
差の 95% の幅の上が 0 未満（6 dB は 0.1 点を超えて悪くならない）。割れていない騒がしい音と静かな会話で線が働くのは 1% 以下。
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
import soundfile as sf

from asr.ja_compare import Parakeet, TAIL, load, bare
from asr.noise_share import V5

GAINS = (6, 12, 18, 24)


def prep(ev, shard, out):
    from scipy.signal import resample_poly
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rows, lines = [], []
    for i, r in enumerate(load(ev)):
        if i % n != k or r['set'] not in ('conv', 'read', 'cafe0', 'cafe10', 'home0', 'home10'):
            continue
        x = sf.read(f"{ev}/{r['wav']}", dtype='float32')[0]
        x48 = resample_poly(x, 3, 1).astype(np.float32)
        kinds = [(f'clip{g}', g) for g in GAINS] if r['set'] in ('conv', 'read') else []
        kinds.append((r['set'] if r['set'] not in ('conv', 'read') else 'calm', 0))
        for s, g in kinds:
            y = np.clip(x48 / (np.abs(x48).max() + 1e-9) * 10 ** (g / 20), -1, 1).astype(np.float32) if g else x48
            name = f'{out}/{i}_{s}'
            y.tofile(name + '.in.f32')
            lines.append(f'{name}.in.f32 {name}')
            rows.append({'set': s, 'name': name, 'text': r['text']})
    open(f'{out}/list.txt', 'w').write('\n'.join(lines) + '\n')
    json.dump(rows, open(f'{out}/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)


def hear(d, out):
    m = Parakeet('v5', V5)
    say = lambda y: m.text(j for j, _ in m.decode(m.encode(m.mel(np.concatenate([y, TAIL])))))  # noqa: E731
    flags = {l.split('\t')[0]: (l.split('\t')[1] == '1', float(l.split('\t')[2])) for l in open(f'{d}/flags.tsv').read().splitlines()}
    res = []
    for r in json.load(open(f'{d}/rows.json', encoding='utf-8')):
        b, share = flags[r['name']]
        chain = np.fromfile(r['name'] + '.chain.f32', np.float32)
        h = say(chain)
        res.append({**r, 'broken': b, 'share': share, 'chain': h, 'fixed': say(np.fromfile(r['name'] + '.fixed.f32', np.float32)) if b else h})
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False)


def report(files):
    import jacer
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['set']].append(r)
    ok = True
    print('組 / 本数 / 0.97 以上の点の割合（中央値・最小） / 線が働いた本 / 読みの誤り率 流しただけ → 描き足し（差の 95% の幅）')
    for s in sorted(by):
        v = [r for r in by[s] if bare(r['text'])]
        sh = np.array([r['share'] for r in v])
        fired = sum(r['broken'] for r in v)
        e = np.array([[jacer.error_counts(r['text'], r[k], 'cer_kana').errors for k in ('chain', 'fixed')] + [len(bare(r['text']))] for r in v], float)
        a, b = (100 * e[:, j].sum() / e[:, 2].sum() for j in (0, 1))
        i = np.random.default_rng(0).integers(0, len(e), (2000, len(e)))
        d = 100 * (e[i, 1].sum(1) - e[i, 0].sum(1)) / e[i, 2].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f'{s:7s} {len(v):4d} 本 {np.median(sh):.4f} {sh.min():.4f}  線 {fired:4d}  {a:.2f} → {b:.2f}（{lo:+.2f}〜{hi:+.2f}）  空 {sum(not bare(r["chain"]) for r in v)} → {sum(not bare(r["fixed"]) for r in v)}')
        if s in ('clip12', 'clip18', 'clip24'):
            ok = ok and b < a and hi < 0
        elif s == 'clip6':
            ok = ok and b - a <= 0.1
        else:
            ok = ok and fired <= 0.01 * len(v)
    print('合格' if ok else '不合格')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--ev', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True)
    p = sub.add_parser('hear'); p.add_argument('--dir', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.ev, a.shard, a.out)
    elif a.cmd == 'hear':
        hear(a.dir, a.out)
    else:
        report(a.files)


if __name__ == '__main__':
    main()
