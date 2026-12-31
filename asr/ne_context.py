"""ネパール語の聞き取りで、認識が迷った所だけを、前後の文の自然さで選び直す（画像の読み取りの by_sentence と同じ考え、12-31）。測るだけ。

  python -m asr.ne_context lm --text newiki.txt --out lm.pkl          文字 4-gram（公開のネパール語版ウィキペディアの文）
  python -m asr.ne_context run --ev ev --lm lm.pkl --out alt.json      v2 で聞き、迷った字の候補を控える（音も文も配らない）
  python -m asr.ne_context score alt.json --lm lm.pkl                  境目ごとに、語の誤りと「正しい語を壊した数」を出す（同じ文は同じ側に置いて半分に分ける）

候補は認識そのものが 2 番目以下に挙げた字だけ（確からしさ 0.001 より上、5 つまで）。替えるのは、文の自然さの差 + 確からしさの差（自然対数）が境目を超えたときだけ。
数の語と数字、否定の न の付け外し（गर्नुहोस् ↔ नगर्नुहोस्）は替えない。
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle

import numpy as np

N = 4
NUM = set('०१२३४५६७८९0123456789')
NUMWORDS = {'शून्य', 'एक', 'दुई', 'तीन', 'चार', 'पाँच', 'छ', 'सात', 'आठ', 'नौ', 'दस', 'सय', 'हजार', 'लाख'}


def build_lm(text: str, out: str, limit: int = 40_000_000):
    c = collections.Counter()
    n = 0
    for line in open(text, encoding='utf-8'):
        s = f'^{line.strip()}$'
        for k in range(1, N + 1):
            for i in range(len(s) - k + 1):
                c[s[i:i + k]] += 1
        n += len(s)
        if n > limit:
            break
    c = {k: v for k, v in c.items() if v > 1 or len(k) < 3}
    pickle.dump((c, sum(v for k, v in c.items() if len(k) == 1)), open(out, 'wb'))


class LM:
    def __init__(self, path):
        self.c, self.total = pickle.load(open(path, 'rb'))

    def logp(self, s: str) -> float:
        """文字 4-gram、stupid backoff（0.4）。"""
        s, c, out = f'^{s}$', self.c, 0.0
        for i in range(1, len(s)):
            back = 0.0
            for k in range(min(N, i + 1), 0, -1):
                ctx, g = s[i - k + 1:i], s[i - k + 1:i + 1]
                if g in c and (k == 1 or ctx in c):
                    out += back + math.log(c[g] / (c[ctx] if k > 1 else self.total))
                    break
                back += math.log(0.4)
            else:
                out += back + math.log(0.5 / self.total)
        return out


def decode_alts(m, e):
    """ja_compare.Parakeet.decode と同じ貪欲法。書いた字ごとに (番号, 対数確率, [(候補, 対数確率)…])。"""
    c = m.c
    blank, V, h = c['blank'], c['vocab_size'], np.zeros((c['pred_layers'], 1, c['pred_hidden']), np.float32)
    g, h2, c2 = m.dec.run(None, {'targets': np.array([[blank]], np.int32), 'h_in': h, 'c_in': h})
    out, t, same = [], 0, 0
    while t < e.shape[2]:
        y = m.joint.run(None, {'encoder_frame': e[:, :, t:t + 1].transpose(0, 2, 1), 'pred': g})[0].reshape(-1)
        z = y[:V + 1] - y[:V + 1].max()
        c0 = np.delete(z, blank)                          # 「何も書かない」は除いて割合にする（いつ書くかの迷いは、どの字かの迷いではない）
        lp = z - (c0.max() + np.log(np.exp(c0 - c0.max()).sum()))
        k = int(np.argmax(y[:V + 1]))
        if k != blank:
            alts = [(int(j), float(lp[j])) for j in np.argsort(-lp)[:7] if j != k and j != blank and lp[j] > math.log(1e-3)][:5]
            out.append((k, float(lp[k]), alts))
            g, h2, c2 = m.dec.run(None, {'targets': np.array([[k]], np.int32), 'h_in': h2, 'c_in': c2})
            same += 1
        if k == blank or same >= 10:
            t += 1
            same = 0
    return out


def run(ev: str, out: str, shard: str = '0/1'):
    import os
    from asr.ja_compare import Parakeet
    from asr.ne_digits import V2
    m = Parakeet('v2_model', V2)
    rows = [r for r in json.load(open(ev + '/list.json', encoding='utf-8')) if r['kind'] in ('read', 'talk', 'phone')]
    a, n = map(int, shard.split('/'))
    rows, res = rows[a::n], []
    for i, r in enumerate(rows):
        x = np.fromfile(os.path.join(ev, r['file']), '<i2').astype(np.float32) / 32768
        x = np.concatenate([x, np.zeros(8000, np.float32)])
        res.append({'kind': r['kind'], 'ref': r['ref'], 'toks': decode_alts(m, m.encode(m.mel(x)))})
        if i % 100 == 0:
            print(i, len(rows), flush=True)
    json.dump({'vocab': m.vocab, 'rows': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False)


def text(vocab, ids):
    return ''.join(vocab[i] for i in ids).replace('▁', ' ').strip()


def word_of(vocab, ids, pos):
    """pos 番目の字を含む語（前後の空白まで）の文字列。"""
    s = ''.join(vocab[i] for i in ids).replace('▁', ' ')
    a = len(''.join(vocab[i] for i in ids[:pos]).replace('▁', ' '))
    b = a + len(vocab[ids[pos]])
    lo, hi = s.rfind(' ', 0, a + (1 if vocab[ids[pos]].startswith('▁') else 0)) + 1, s.find(' ', b)
    return s[lo:hi if hi >= 0 else len(s)].strip()


def guarded(a: str, b: str) -> bool:
    if NUM & set(a + b) or a in NUMWORDS or b in NUMWORDS:
        return True
    for x, y in ((a, b), (b, a)):
        if y.startswith('न') and y[1:] == x or y.startswith('ने') and y[2:] == x:
            return True
    return not a or not b


def choose(vocab, toks, lm, line, cache, guard=True):
    ids = [k for k, _, _ in toks]
    base = text(vocab, ids)
    lb = cache.setdefault(base, lm.logp(base))
    for p, (k, lpk, alts) in enumerate(toks):
        if lpk >= math.log(0.95):
            continue
        best, gain = None, line
        for j, lpj in alts:
            new = ids[:p] + [j] + ids[p + 1:]
            if guard and guarded(word_of(vocab, ids, p), word_of(vocab, new, p)):
                continue
            s = text(vocab, new)
            d = cache.setdefault(s, lm.logp(s)) - lb + (lpj - lpk)
            if d > gain:
                best, gain = j, d
        if best is not None:
            ids[p] = best
            base, lb = text(vocab, ids), None
            lb = cache.setdefault(base, lm.logp(base))
    return text(vocab, ids)


def words(ref, hyp):
    """(誤りの数, 正解の語ごとに合ったか)。並びを合わせて数える（普通の語の誤り率と同じ）。"""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0] = range(n + 1), range(m + 1)
    for i in range(n):
        for j in range(m):
            d[i + 1, j + 1] = min(d[i, j] + (ref[i] != hyp[j]), d[i, j + 1] + 1, d[i + 1, j] + 1)
    ok, i, j = [False] * n, n, m
    while i and j:
        if d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            ok[i] = ref[i] == hyp[j]
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(d[n, m]), ok


def score(paths, lm_path: str, lines=(3, 5, 8, 12)):
    import zlib
    from asr.ne_real import form
    ds, lm, cache = [json.load(open(p, encoding='utf-8')) for p in paths], LM(lm_path), {}
    vocab, rows = ds[0]['vocab'], [r for d in ds for r in d['rows']]
    base, up = [], collections.Counter()
    for r in rows:
        ref = form(r['ref']).split()
        ids = [k for k, _, _ in r['toks']]
        e, ok = words(ref, form(text(vocab, ids)).split())
        base.append((ref, e, ok))
        up['誤り'] += e
        up['字'] += len(ids)
        have, best = set(ref), {}
        for p, (k, lp, alts) in enumerate(r['toks']):
            if lp >= math.log(0.95):
                continue
            up['迷った字'] += 1
            up['迷った字のうち正しい語の中'] += form(word_of(vocab, ids, p)) in have
            for j, _ in alts:
                new = ids[:p] + [j] + ids[p + 1:]
                w = word_of(vocab, new, p)
                if form(w) in have:
                    e2 = words(ref, form(text(vocab, new)).split())[0]
                    best[p] = max(best.get(p, 0), e - e2)
        up['1 字替えて減らせる誤りの上限'] += min(e, sum(best.values()))
    print(dict(up), flush=True)
    for line in lines:
        tot = collections.Counter()
        for r, (ref, e, ok) in zip(rows, base):
            k = r['kind'], zlib.crc32(' '.join(ref).encode()) % 2      # 同じ文を別の人が読んだ声は、同じ側に置く
            hyp = form(choose(vocab, r['toks'], lm, line, cache)).split()
            same = hyp == form(text(vocab, [x for x, _, _ in r['toks']])).split()
            e1, ok1 = (e, ok) if same else words(ref, hyp)
            for name, v in (('n', len(ref)), ('a', e), ('b', e1), ('chg', not same),
                            ('fix', sum(y and not x for x, y in zip(ok, ok1))), ('brk', sum(x and not y for x, y in zip(ok, ok1)))):
                tot[k, name] += v
        for k in sorted({x for x, _ in tot}):
            t = lambda n: tot[k, n]
            print(f"境目 {line} {k[0]} {'決める側' if k[1] == 0 else '確かめる側'}: {t('a') / t('n'):.2%} → {t('b') / t('n'):.2%}（変えた文 {t('chg')}・直った語 {t('fix')}・壊した語 {t('brk')}）", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    a = sp.add_parser('lm'); a.add_argument('--text', required=True); a.add_argument('--out', required=True)
    a = sp.add_parser('run'); a.add_argument('--ev', required=True); a.add_argument('--out', required=True); a.add_argument('--shard', default='0/1')
    a = sp.add_parser('score'); a.add_argument('path', nargs='+'); a.add_argument('--lm', required=True)
    a = ap.parse_args()
    if a.cmd == 'lm':
        build_lm(a.text, a.out)
    elif a.cmd == 'run':
        run(a.ev, a.out, a.shard)
    else:
        score(a.path, a.lm)


if __name__ == '__main__':
    main()
