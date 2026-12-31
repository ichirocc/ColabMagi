"""点の低い、短いネパール語の文は、どこからが聞き違いか（12-31）。出すのは数だけ。

  python -m asr.ne_doubt run --ev ev --shard 0/4 --out p0.json
  python -m asr.ne_doubt report p*.json

声 = 公開の本物の声（asr/ne_real.py prep の ev）: 1 つだけ言った数、読み上げと会話から切った 1〜4 語（文の中で正しく書けた所だけ）、会話の全文。
音 = そのまま（部屋の音つき）と、別の人の声を 5 dB 下に重ねたもの（ドラマやテレビの代わり）。
外れ = 読みが合わない（字の誤りが 2 割を超える）。sure = もう 1 つの出口（CTC）の確かさ（1 文字の部品あたり。アプリの AsrDoubt と同じ考え方）。
"""
from __future__ import annotations

import argparse
import json
import random
import zlib

import numpy as np

SR = 16000


def run(a):
    import onnxruntime as ort
    from asr import textnorm
    from asr.ja_compare import Parakeet, fit, mix
    from asr.ne_digits import V2
    from asr.ne_input import phrases, room
    from asr.ne_real import form, said
    first = ort.InferenceSession

    def one(f, so, **k):
        so.intra_op_num_threads = 1
        return first(f, so, **k)
    ort.InferenceSession = one
    m = Parakeet('v2_model', V2)
    L = json.load(open(a.ev + '/list.json', encoding='utf-8'))
    load = lambda r: np.fromfile(f"{a.ev}/{r['file']}", '<i2').astype(np.float32) / 32768
    voices = [r for r in L if r['kind'] == 'read']
    k, n = map(int, a.shard.split('/'))
    order = lambda r: zlib.crc32(r['file'].encode())
    todo = [r for kind, most in (('number', a.most), ('read', a.most // 4), ('talk', a.most // 2)) for r in sorted((r for r in L if r['kind'] == kind and r['dur'] < 25), key=order)[:most]]
    out = []

    def hear(kind, x, ref, clip):
        seed = zlib.crc32(f'{clip}{len(x)}'.encode())
        rng = random.Random(seed)
        for how in ('plain', 'voices'):
            y = room(x, seed) if how == 'plain' else room(mix(x, fit(load(rng.choice(voices)), len(x), rng), 5), seed)
            e = m.encode(m.mel(np.concatenate([y, np.zeros(SR // 2, np.float32)])))
            toks = m.decode(e)
            t = m.text(i for i, _ in toks)
            if not t.strip():
                out.append({'kind': kind, 'how': how, 'clip': clip, 'n': 0})
                continue
            h, w = (said(t), said(ref)) if kind == 'number' else (form(t), form(ref))
            d, c = textnorm.cer_counts(w, h)
            out.append({'kind': kind, 'how': how, 'clip': clip, 'n': sum(ch.isalnum() for ch in t), 'words': len(t.split()), 'score': round(m.score, 3),
                        'sure': round(float(m.ctc(e[0].T).max(axis=1).sum()) / len(toks), 3), 'bad': d / max(1, c) > 0.2})
    for r in todo[k::n]:
        x = load(r)
        if r['kind'] == 'number':
            hear('number', x, r['ref'], r['file'])
            continue
        if r['kind'] == 'talk':
            hear('talk', x, r['ref'], r['file'])
        for b, z, ref in phrases(m, x, textnorm.normalize(r['ref']))[:3]:
            hear('phrase', x[b:z], ref, r['file'])
    json.dump(out, open(a.out, 'w'))


def report(files):
    R = [r for f in files for r in json.load(open(f))]
    S = lambda r: r['n'] and r['words'] <= 2
    print('何も書かない', {(k, h): sum(r['n'] == 0 for r in R if r['kind'] == k and r['how'] == h) for k in ('number', 'phrase', 'talk') for h in ('plain', 'voices')})
    half = lambda r: zlib.crc32(r['clip'].encode()) >> 9 & 1
    for name, want in (('1〜2 語', S), ('3 語以上', lambda r: r['n'] and r['words'] > 2)):
        for how in ('plain', 'voices'):
            rs = [r for r in R if want(r) and r['how'] == how]
            g, b = [r for r in rs if not r['bad']], [r for r in rs if r['bad']]
            print(f'\n{name} / {how}: 当たり {len(g)}、外れ {len(b)}（点が線より低い数 当たり・外れ、選ぶ半分 | 確かめる半分）')
            for w, lines in ((0, (-1, -.8, -.7, -.6, -.5, -.4, -.3, -.2)), (.45, (-1.2, -1, -.8, -.7, -.6, -.5, -.4, -.3))):
                for line in lines:
                    c = [sum(r['score'] + w * r['sure'] < line for r in q if half(r) == h) for h in (0, 1) for q in (g, b)]
                    print(f'  {"点" if not w else "点 + 0.45 × 確かさ"} < {line}: {c[0]}・{c[1]} | {c[2]}・{c[3]}')


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest='cmd', required=True)
    p = s.add_parser('run'); p.add_argument('--ev', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True); p.add_argument('--most', type=int, default=400)
    p = s.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else report(a.files)


if __name__ == '__main__':
    main()
