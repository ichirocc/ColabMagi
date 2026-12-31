"""番号の数字が落ちる誤りを、新しい学習なしで直せるかを測る（12-31）。出すのは数だけ。

  python -m asr.ne_digit_fix --src 'voices/**/train-*.parquet' --ev ev --model base=base --model s3m=c1 --shard 0/4 --out p0.json
  python -m asr.ne_digit_fix --report p*.json

試すこと:
  部品の組みかえ  声を読む側（encoder）と、字を書く側（decoder・joint）を、別のモデルから取る。「A+B」= A の encoder と B の書く側
  A:ctc           encoder の上のもう 1 つの出口（CTC。アプリのファイルに入っている）で書く
  v2:lessN        v2 の「何も書かない」の点数を、さらに N 下げる
  v2>B            v2 が 3 つ以上続く数字を書いた声だけ、B でも聞き、B の数字のほうが多ければ B の文にする
数字は IndicVoices の番号を読む声（非公開）、会話・読み上げ・電話は公開の声（asr/ne_real.py prep）。
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np


def ctc_text(m, e):
    ids, last, blank = [], -1, len(m.ctc_b) - 1
    for k in m.ctc(e[0].T).argmax(axis=1):
        if k != last and k != blank:
            ids.append(int(k))
        last = k
    return m.text(ids)


def hear(models, x):
    """{やり方: 書いた文}"""
    out, enc = {}, {k: m.encode(m.mel(x)) for k, m in models.items()}
    for a, e in enc.items():
        for b, m in models.items():
            out[a if a == b else f'{a}+{b}'] = m.text(i for i, _ in m.decode(e))
        out[f'{a}:ctc'] = ctc_text(models[a], e)
    for n in (1, 2):
        out[f'v2:less{n}'] = models['v2'].text(i for i, _ in models['v2'].decode(enc['v2'], less=n))
    return out


def second(first: str, other: str) -> str:
    from asr.ne_digits import all_digits, digit_runs
    return other if digit_runs(first, 3) and len(all_digits(other)) > len(all_digits(first)) else first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src'); ap.add_argument('--ev'); ap.add_argument('--model', action='append', default=[])
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--out'); ap.add_argument('--report', nargs='+')
    ap.add_argument('--count', help='2 回目。自作の数の声の置き場（--fetch で取ったもの）'); ap.add_argument('--fetch'); ap.add_argument('--report2', nargs='+')
    a = ap.parse_args()
    if a.fetch:
        return fetch(a.fetch)
    if a.report2:
        return report2(a.report2)
    if a.report:
        return report(a.report)
    import onnxruntime as ort
    first = ort.InferenceSession

    def one_thread(f, so, **k):
        so.intra_op_num_threads = 1
        return first(f, so, **k)
    ort.InferenceSession = one_thread
    if a.count:
        return again(a)
    from asr.ja_compare import Parakeet
    from asr.ne_context import words
    from asr.ne_digits import SR, LONGEST, V2, clips, decode, digit_runs, score
    from asr.ne_real import form, said
    k, n = map(int, a.shard.split('/'))
    models = {'v2': Parakeet('v2_model', V2), **{x: Parakeet(d) for x, d in (m.split('=', 1) for m in a.model)}}
    tail, tot = np.zeros(SR // 2, np.float32), collections.Counter()

    def add(kind, ref, x, runs=None):
        h = hear(models, np.concatenate([x, tail]))
        for b in models:
            for way in (b, f'{b}:ctc'):
                if way != 'v2':
                    h[f'v2>{way}'] = second(h['v2'], h[way])
        same = said if kind == 'number' else form
        want = None if runs else same(ref).split()
        for way, t in h.items():
            if runs:
                for c, v in score(runs, t).items():
                    tot[f'{way}\t{kind}\t{c}'] += v
            else:
                tot[f'{way}\t{kind}\twrong'] += words(want, same(t).split())[0]
                tot[f'{way}\t{kind}\twords'] += len(want)
                tot[f'{way}\t{kind}\tchanged'] += t != h['v2']
    for i, (_, cell, ref, _) in enumerate(clips(a.src)):
        if i % n == k:
            x = decode(cell)
            if x is not None and len(x) <= LONGEST * SR:
                add(f'digits{i % 2}', ref, x, digit_runs(ref))
    for i, r in enumerate(json.load(open(a.ev + '/list.json', encoding='utf-8'))):
        if i % n == k and (r['kind'] in ('talk', 'phone') or r['kind'] in ('read', 'number') and i // n % 3 == 0):
            add(r['kind'], r['ref'], np.fromfile(f"{a.ev}/{r['file']}", '<i2').astype(np.float32) / 32768)
    json.dump(tot, open(a.out, 'w'))


def again(a):
    """2 回目: 元のモデルが聞いたことのない声（自作の番号の声）でも効くか、もとから正しい数を壊さないか。数字の並び全部が合ったときだけ正解。"""
    import random
    import re
    from asr.ja_compare import Parakeet
    from asr.ne_digits import LONGEST, SR, V2, all_digits, clips, decode, digit_runs
    from asr.ne_real import form
    from asr import textnorm
    k, n = map(int, a.shard.split('/'))
    models = {'v2': Parakeet('v2_model', V2), 'base': Parakeet(dict(m.split('=', 1) for m in a.model)['base'])}
    v, b, tail, tot = models['v2'], models['base'], np.zeros(SR // 2, np.float32), collections.Counter()
    nums = lambda t: re.sub(r'\D', '', form(t))
    run = lambda t, least: bool(digit_runs(t, least))   # 1 回目と同じ。数の語も数字に数える（form だけだと、語で書かれた番号を見落とす）

    def add(kind, ref, x):
        x = np.concatenate([x, tail])
        e, e2 = v.encode(v.mel(x)), b.encode(b.mel(x))
        say = lambda m, enc, less=0: m.text(i for i, _ in m.decode(enc, less=less))
        first, free = say(v, e), [ctc_text(v, e)]
        mix, base = say(v, e2), say(b, e2)
        more = lambda least, *o: max([first, *o], key=lambda t: len(all_digits(t))) if run(first, least) else first
        ways = {'v2': first, 'base': base}
        for least in (2, 3, 4):
            ways |= {f'v2>ctc ({least})': more(least, free[0]), f'v2>base ({least})': more(least, base), f'v2>base+v2 ({least})': more(least, mix)}
        right = lambda t: nums(t) == nums(ref) or all_digits(t) == all_digits(ref) != ''
        for w, t in ways.items():
            ok, was = right(t), right(first)
            for c, y in (('n', 1), ('ok', ok), ('fixed', ok and not was), ('broken', was and not ok), ('heard again', '(' in w and run(first, int(w[-2])))):
                tot[f'{w}\t{kind}\t{c}'] += int(y)
    for i, (_, cell, ref, _) in enumerate(clips(a.src)):
        if i % n == k:
            x = decode(cell)
            if x is not None and len(x) <= LONGEST * SR:
                add('real', ref, x)
    rows = [json.loads(x) for x in open(a.count + '/manifests/train_count.jsonl', encoding='utf-8')]
    rows = [r for r in rows if os.path.exists(f"{a.count}/shards/{r['shard']}")]
    pick = random.Random(4).sample
    dig, rest = [r for r in rows if r['kind'] == '桁読み'], [r for r in rows if r['kind'] != '桁読み']
    for kind, rs in (('made', pick(dig, min(400, len(dig)))), ('amounts', pick(rest, min(600, len(rest))))):
        for r in rs[k::n]:
            with open(f"{a.count}/shards/{r['shard']}", 'rb') as f:
                f.seek(r['off'])
                x = decode(f.read(r['len']))
            add(kind, textnorm.repair(r['text']), x)
    json.dump(tot, open(a.out, 'w'))


def fetch(out: str):
    """自作の数の声の、番号を多く含む塊を 2 つだけ。"""
    import subprocess
    get = lambda p: subprocess.run(['kaggle', 'kernels', 'output', f"{os.environ['KAGGLE_USERNAME']}/magi-asr-ne-extra", '-p', out, '--page-size', '200', '--file-pattern', p], check=True, capture_output=True)
    os.makedirs(out + '/count/shards', exist_ok=True); os.makedirs(out + '/count/manifests', exist_ok=True)
    get(r'count/manifests/train_count\.jsonl$')
    rows = [json.loads(x) for x in open(out + '/count/manifests/train_count.jsonl', encoding='utf-8')]
    many = [s for s, _ in collections.Counter(r['shard'] for r in rows if r['kind'] == '桁読み').most_common(1)]
    many += [s for s, _ in collections.Counter(r['shard'] for r in rows if r['kind'] != '桁読み').most_common(3) if s not in many][:1]
    for s in many:
        get('count/shards/' + s.replace('.', r'\.') + '$')
    print(len(many), 'shards')


def report2(files):
    t = collections.Counter()
    for f in files:
        t.update(json.load(open(f)))
    for w in dict.fromkeys(x.split('\t')[0] for x in t):
        print(f'{w:16s}', ' | '.join(f"{k}: {t[f'{w}{chr(9)}{k}{chr(9)}ok']}/{t[f'{w}{chr(9)}{k}{chr(9)}n']} fixed {t[f'{w}{chr(9)}{k}{chr(9)}fixed']} broken {t[f'{w}{chr(9)}{k}{chr(9)}broken']} again {t[f'{w}{chr(9)}{k}{chr(9)}heard again']}" for k in ('real', 'made', 'amounts')), flush=True)


def report(files):
    t = collections.Counter()
    for f in files:
        t.update(json.load(open(f)))
    ways = list(dict.fromkeys(x.split('\t')[0] for x in t))
    for w in ways:
        g = lambda k, c: t[f'{w}\t{k}\t{c}']
        dig = [f"{g(f'digits{s}', 'exact')}/{g(f'digits{s}', 'runs')}" for s in (0, 1)]
        print(f"{w:14s} digits {dig[0]} {dig[1]} | " + ' | '.join(
            f"{k} {100 * g(k, 'wrong') / max(1, g(k, 'words')):.2f} ({g(k, 'changed')})" for k in ('talk', 'phone', 'read', 'number')), flush=True)


if __name__ == '__main__':
    main()
