"""学習したネパール語の Parakeet（スマホ用の int8）を、アプリの実行部のまま、今の Whisper（asr/whisper_app.py）と同じ音で測り、対で比べる。

  python -m asr.parakeet_app fetch --out model                       Kaggle の非公開の保管場所から、採用中のスマホ用のファイルだけを取り出す
  python -m asr.whisper_app prep --shard 0/8 --out d [--rl 場所]      試験の音（Whisper のときと同じもの）
  python -m asr.parakeet_app run --data d --bin 実行ファイル --model model --out d/raw.tsv
  python -m asr.parakeet_app score --data d --raw d/raw.tsv --out s0.json
  python -m asr.parakeet_app report s*.json --whisper whisper_ne_app.json --out parakeet_ne_app.json

置き換えてよいかの線（利用者にまだ確かめていない案。結果を見る前に決めた）のうち、ここで測れるもの:
  1 FLEURS test の文字の誤り（アプリで見える形）が Whisper より 20% 以上少なく、対で比べた差の 95% の幅がすべて 0 より下
  2 介護の用語・短い言葉（確認側）が、Whisper より減らない
  3 無音・環境音だけの音に何か書くのは 5% 以下で、Whisper より増えない
  4 10 秒の声で、Whisper より遅くない（使用メモリは別に表示）
文も重みも、記録にも成果物にも出さない。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tarfile

import numpy as np

from asr import ne_numbers, textnorm, whisper_app


def fetch(out: str):
    from asr import kaggle_asr as ka
    pack = ka.fetch_store('store')
    os.makedirs(out, exist_ok=True)
    meta = {}
    with tarfile.open(pack) as t:
        for m in t:
            p = os.path.normpath(m.name).split('/')
            if m.isfile() and p[:2] == ['adopted', 'Parakeet_ne'] and len(p) == 3:
                with open(os.path.join(out, p[2]), 'wb') as f:
                    f.write(t.extractfile(m).read())
            elif p == ['adopted', 'eval.json']:
                meta = json.load(t.extractfile(m))
    os.remove(pack)
    got = {f: os.path.getsize(os.path.join(out, f)) for f in sorted(os.listdir(out))}
    print('スマホ用のファイル', got)
    print('学習側の判定のときの数字', {k: {a: b for a, b in v.items() if isinstance(b, (int, float))} for k, v in meta.items() if k.startswith('eval_') and isinstance(v, dict)})
    if 'encoder.int8.onnx' not in got:
        raise SystemExit('採用中のスマホ用のファイルが、保管場所にありません')


def score(data: str, raw: str, out: str):
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))}
    res = []
    for r in json.load(open(data + '/list.json', encoding='utf-8')):
        xs = [got[f] for f in r['files']]
        hyp = textnorm.normalize(' '.join(x[1] for x in xs))
        d, n = textnorm.cer_counts(r['ref'], hyp)
        da, na = textnorm.cer_counts(ne_numbers.normalize(r['ref']), ne_numbers.normalize(hyp))
        hits = [h for _, h in textnorm.term_hits_v2(r['ref'], hyp)] if r['set'] == 'care' else []
        res.append({'id': r['id'], 'set': r['set'], 'side': r.get('side', ''), 'dur': r['dur'], 'd': d, 'n': n, 'da': da, 'na': na, 'chars': len(hyp),
                    'terms': [sum(hits), len(hits)], 'exact': int(hyp == r['ref']), 'hit': 0,
                    'ms': [sum(int(x[2].split(',')[i]) for x in xs) for i in range(3)] + [0]})
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def compare(new: list[dict], old: list[dict]) -> bool:
    """同じ音どうしで比べる。(新しい方, 今の Whisper) の組だけを使う。"""
    a, b = ({(r['set'], r['id'], r['side']): r for r in rs} for rs in (new, old))
    both = [(a[k], b[k]) for k in sorted(a.keys() & b.keys())]
    pick = lambda s, side=None: [(x, y) for x, y in both if x['set'] == s and side in (None, x['side'])]  # noqa: E731
    rng, ok = np.random.default_rng(0), {}
    fl = pick('fleurs')
    v = np.array([[x['da'], y['da'], y['na']] for x, y in fl], float)
    s = v[rng.integers(0, len(v), (5000, len(v)))].sum(1)
    lo, hi = np.percentile(100 * (s[:, 0] - s[:, 1]) / s[:, 2], [2.5, 97.5])
    n0, o0 = 100 * v[:, 0].sum() / v[:, 2].sum(), 100 * v[:, 1].sum() / v[:, 2].sum()
    ok['1 文字の誤り'] = n0 <= 0.8 * o0 and hi < 0
    print(f'1 文字の誤り: {n0:.2f}% / 今の Whisper {o0:.2f}%（{100 * (n0 / o0 - 1):+.0f}%、差の 95% の幅 {lo:+.2f}〜{hi:+.2f} 点、{len(fl)} 本）')
    care, short = pick('care', 'confirm'), pick('short', 'confirm')
    if care and short:
        t = [sum(r[i]['terms'][0] for r in care) for i in (0, 1)]
        e = [sum(r[i]['exact'] for r in short) for i in (0, 1)]
        ok['2 介護の用語と短い言葉'] = t[0] >= t[1] and e[0] >= e[1]
        print(f'2 介護の用語 {t[0]} / {t[1]}（{sum(x["terms"][1] for x, _ in care)} 語中）、短い言葉をそのまま {e[0]} / {e[1]}（{len(short)} 本中）')
    for name, rs in (('3 無音', pick('silence')), ('3 本物の環境音', pick('noise', 'confirm'))):
        if rs:
            w = [sum(r[i]['chars'] > 0 for r in rs) for i in (0, 1)]
            ok[name] = w[0] <= w[1] and w[0] <= 0.05 * len(rs)
            print(f'{name}に何か書いた: {w[0]} / {w[1]}（{len(rs)} 本中）')
    ten = [(sum(x['ms']), sum(y['ms'])) for x, y in fl if 9 <= x['dur'] < 11]
    m = [statistics.median(t[i] for t in ten) for i in (0, 1)]
    ok['4 速さ'] = m[0] <= m[1]
    print(f'4 10 秒の声の時間: {m[0]:.0f} ms / {m[1]:.0f} ms')
    for k, g in ok.items():
        print('✅' if g else '❌', k)
    missing = [k for k, rs in (('2（介護の用語と短い言葉）', care and short), ('3（本物の環境音）', pick('noise', 'confirm'))) if not rs]
    if missing:
        print('まだ測っていない線:', '、'.join(missing))
    return all(ok.values()) and not missing


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('fetch'); p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    for x in ('--data', '--bin', '--model', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('score')
    for x in ('--data', '--raw', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+'); p.add_argument('--whisper', required=True); p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'fetch':
        fetch(a.out)
    elif a.cmd == 'run':
        sys.exit(subprocess.run([a.bin, a.model, a.data + '/list.txt', a.out]).returncode)
    elif a.cmd == 'score':
        score(a.data, a.raw, a.out)
    else:
        whisper_app.report(a.files, a.out)
        print('\n== 今の Whisper と、同じ音で比べる（左が新しいモデル）==')
        print('置き換えの線:', 'すべて満たす' if compare(json.load(open(a.out)), json.load(open(a.whisper))) else 'まだ満たさない')


if __name__ == '__main__':
    main()
