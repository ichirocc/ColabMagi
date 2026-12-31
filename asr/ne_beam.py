"""ネパール語のモデルの、文字の選び方を変えると当たりが増えるか（27-01-01、学習なし）。出すのは数だけ。

  python -m asr.ne_beam run --ev ev --shard 0/4 --out b0.json
  python -m asr.ne_beam report b*.json

今のアプリは、声の 1 コマごとに、いちばん点の高い文字だけを残す（貪欲法）。ここでは候補を --beam 個残し（同じ文字列は合わせる）、
最後の候補ごとに、もう 1 つの出口（CTC）がその文につける点も出しておく。合わせ方の割合は report が、半分の声で選び、残り半分で確かめる。
先行例: Grigoryan ほか 2025（arXiv 2506.00185）= 候補を残すだけでは約 0.1〜0.3 点、言葉の並びの点を足すと 2〜8 点減る。
Sudo ほか 2024（arXiv 2406.02950）= CTC 0.3・transducer 0.7 で合わせる。
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np

SR = 16000


def search(m, e, beam=4, most=3):
    """(文字の番号の列, transducer の対数確率) の候補。1 コマに most 文字まで。"""
    c = m.c
    blank = c['blank']
    z = np.zeros((c['pred_layers'], 1, c['pred_hidden']), np.float32)
    known = {}

    def pred(seq):
        if seq not in known:
            h = known[seq[:-1]][1:] if seq else (z, z)
            known[seq] = m.dec.run(None, {'targets': np.array([[seq[-1] if seq else blank]], np.int32), 'h_in': h[0], 'c_in': h[1]})
        return known[seq][0]
    pred(())
    B = {(): 0.0}
    for t in range(e.shape[2]):
        f = e[:, :, t:t + 1].transpose(0, 2, 1)
        done, A = {}, B
        for n in range(most + 1):
            new = {}
            for seq, s in A.items():
                y = m.joint.run(None, {'encoder_frame': f, 'pred': pred(seq)})[0].reshape(-1)
                y = y - y.max()
                y -= np.log(np.exp(y).sum())
                done[seq] = np.logaddexp(done.get(seq, -np.inf), s + y[blank])
                if n < most:
                    y[blank] = -np.inf
                    for k in np.argpartition(-y, beam)[:beam]:
                        if y[k] > -7:
                            q = seq + (int(k),)
                            new[q] = np.logaddexp(new.get(q, -np.inf), s + y[k])
            top = sorted(done.values(), reverse=True)[:beam]
            line = max(top[-1] if len(top) == beam else -np.inf, top[0] - 10)
            A = dict(sorted(((q, s) for q, s in new.items() if s > line), key=lambda x: -x[1])[:beam])
            if not A:
                break
        B = dict(sorted(done.items(), key=lambda x: -x[1])[:beam])
        if len(known) > 4000:
            keep = {q[:i] for q in B for i in (len(q), max(0, len(q) - 1))}
            for q in [q for q in known if q not in keep and q]:
                del known[q]
    return sorted(B.items(), key=lambda x: -x[1])


def ctc_score(lp, seq):
    """CTC がこの文字の列に付ける対数確率（全部の並べ方の合計）。"""
    blank = lp.shape[1] - 1
    s = np.full(2 * len(seq) + 1, blank)
    s[1::2] = seq
    a = np.full(len(s), -np.inf)
    a[0] = lp[0, blank]
    if len(seq):
        a[1] = lp[0, s[1]]
    skip = np.zeros(len(s), bool)
    skip[3::2] = s[3::2] != s[1:-2:2]
    for t in range(1, len(lp)):
        b = np.logaddexp(a, np.concatenate([[-np.inf], a[:-1]]))
        b = np.where(skip, np.logaddexp(b, np.concatenate([[-np.inf, -np.inf], a[:-2]])[:len(a)]), b)
        a = b + lp[t, s]
    return float(np.logaddexp(a[-1], a[-2]) if len(seq) else a[-1])


def run(a):
    import onnxruntime as ort
    from asr.ja_compare import Parakeet
    from asr.ne_digits import V2
    from asr.ne_real import distance, form, said
    first = ort.InferenceSession

    def one(f, so, **k):
        so.intra_op_num_threads = 1
        return first(f, so, **k)
    ort.InferenceSession = one
    m = Parakeet('v2_model', V2)
    L = json.load(open(a.ev + '/list.json', encoding='utf-8'))
    order = lambda r: zlib.crc32(r['file'].encode())
    todo = [r for kind, most in (('talk', 269), ('number', 400), ('read', 160), ('phone', 78)) for r in sorted((r for r in L if r['kind'] == kind), key=order)[:min(most, a.most)]]
    k, n = map(int, a.shard.split('/'))
    out = []
    for r in todo[k::n]:
        x = np.fromfile(f"{a.ev}/{r['file']}", '<i2').astype(np.float32) / 32768
        e = m.encode(m.mel(np.concatenate([x, np.zeros(SR // 2, np.float32)])))
        lp = m.ctc(e[0].T)

        def row(seq, tr):
            t = m.text(seq)
            h, w = (said(t), said(r['ref'])) if r['kind'] == 'number' else (form(t), form(r['ref']))
            return {'text': t, 'tr': round(float(tr), 3), 'ctc': round(ctc_score(lp, seq), 3), 'n': len(seq), 'w': distance(w.split(), h.split()),
                    'c': distance(w.replace(' ', ''), h.replace(' ', '')), 'W': len(w.split()), 'C': len(w.replace(' ', '')), 'empty': not h}
        g = [i for i, _ in m.decode(e)]
        out.append({'kind': r['kind'], 'file': r['file'], 'greedy': row(g, m.score * len(g)), 'best': [row(list(q), s) for q, s in search(m, e, a.beam)]})
    json.dump(out, open(a.out, 'w'), ensure_ascii=False)


def report(files):
    R = [r for f in files for r in json.load(open(f))]
    half = lambda r: zlib.crc32(r['file'].encode()) >> 9 & 1
    kinds = ('talk', 'phone', 'read', 'number')

    def rate(rs, pick, key='w'):
        p = [pick(r) for r in rs]
        return 100 * sum(q[key] for q in p) / max(1, sum(q[key.upper()] for q in p))
    greedy = lambda r: r['greedy']
    oracle = lambda r: min(r['best'], key=lambda q: q['w'])

    def joint(l, b):
        return lambda r: max(r['best'], key=lambda q: (1 - l) * q['tr'] + l * q['ctc'] + b * q['n'])
    print('語の誤り %（文字の誤り %）', {k: sum(r['kind'] == k for r in R) for k in kinds})
    show = lambda name, f: print(f'{name:22}', '  '.join(f"{k} {rate(rs, f):5.1f}（{rate(rs, f, 'c'):4.1f}）空{sum(f(r)['empty'] for r in rs)}" for k in kinds for rs in [[r for r in R if r['kind'] == k]]))
    show('今（貪欲法）', greedy)
    show('候補の中の最良', oracle)
    for l in (0, .1, .2, .3, .5, .7):
        for b in (0, .3, .6, 1):
            show(f'CTC {l} 長さ {b}', joint(l, b))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('do', choices=('run', 'report'))
    p.add_argument('files', nargs='*')
    p.add_argument('--ev', default='ev')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out', default='b.json')
    p.add_argument('--beam', type=int, default=4)
    p.add_argument('--most', type=int, default=9999)
    a = p.parse_args()
    run(a) if a.do == 'run' else report(a.files)


if __name__ == '__main__':
    main()
