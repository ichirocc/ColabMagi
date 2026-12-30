"""学習した日本語の写し（asr/ja_train.py）を、割合ごとに、いまのアプリのモデルと同じ計算で比べ、採用の決まり（ja_train.judge）にかける。

  python -m asr.ja_judge list  --ev ev more --voice v --out x --shard 0/3   聞かせる音の一覧 x/list と、正解 x/rows.json
  python -m asr.ja_judge pack  --app app --out m                       書き出したモデルを、アプリの配布と同じ 1 つのファイルに
  python -m asr.ja_judge count --rows x/rows.json --heard h.tsv --share 0.5 --out n.json   数だけを残す
  python -m asr.ja_judge sum   n*.json                                 割合ごとの数字と、判定

文字にするのは Windows 版の部品（MPtranslation の core-rs/examples/asr_check）。モデルも用語の直しも、スマホのアプリと同じ計算をする。
音（ev = asr/ja_compare.py prep、more = asr/ja_more.py）: 本物の会話、短い返事、読み上げ、雑音の中の会話、声の無い音と、介護の用語の文の機械の声（asr/ja_read.py voice）を静かなまま、雑音つきで。
聞いた文は残さない。学習したモデルも、承認の前なので、公開の置き場には置かない。
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import zipfile

import numpy as np

from asr import ja_train
from asr.ja_compare import bare, fit, load, mix, rms
from asr.ja_context import terms
from asr.ja_more import latin
from asr.ja_read import NOISE_DB, terms_in
from asr.ja_terms import norm

NOW = 0.0       # 割合 0 = いまのアプリのモデル


def listing(evs: list[str], voice: str, out: str, shard: str) -> None:
    import soundfile as sf
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rows = [{'wav': os.path.abspath(f"{ev}/{r['wav']}"), 'set': r['set'], 'text': r['text']} for ev in evs for r in load(ev)]
    noise = [sf.read(p, dtype='float32')[0] for kind in ('cafe', 'home') for p in sorted(glob.glob(f'{evs[0]}/wav/noise_{kind}_*.wav'))]
    said = sorted((r for f in glob.glob(voice + '/rows*.json') for r in json.load(open(f, encoding='utf-8'))), key=lambda r: r['id'])
    assert noise and said
    rows += [{'wav': os.path.abspath(f"{out}/{r['id']}_{kind}.wav"), 'set': 'terms_' + kind, 'text': r['text'], 'id': r['id']} for r in said for kind in ('quiet', 'noise')]
    rows = rows[k::n]
    for r in rows:
        if 'id' in r:           # asr/ja_read.py の hear と同じ作り方
            x, g = sf.read(f"{voice}/{r['id']}.wav", dtype='float32')[0], random.Random(r['id'])
            x = x * (.05 / rms(x))
            sf.write(r['wav'], x if r['set'] == 'terms_quiet' else mix(x, fit(g.choice(noise), len(x), g), NOISE_DB), 16000, subtype='PCM_16')
    json.dump(rows, open(out + '/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)
    open(out + '/list', 'w').write(''.join(r['wav'] + '\n' for r in rows))
    print(len(rows), '本', dict(collections.Counter(r['set'] for r in rows)))


def pack(app: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(out + '/Parakeet_ja_v4.zip', 'w') as z:       # 縮めない（そのまま読めるように）
        for p in sorted(glob.glob(app + '/*')):
            z.write(p, 'Parakeet_ja/' + os.path.basename(p))


def count(rows: list[dict], heard: dict[str, str]) -> dict:
    """{組: [読みの誤り, 正解の文字, 何も書かなかった本数, 何か書いた本数, 用語, 書けた用語]}。アルファベットのある文は、読みの誤りを数えない（asr/ja_more.py の latin）。"""
    import jacer
    words, out = terms(), collections.defaultdict(lambda: np.zeros(6, int))
    for r in rows:
        h, c = heard[r['wav']], out[r['set']]
        c[2 + bool(bare(h))] += 1
        if bare(r['text']) and not latin(r['text']):
            e = jacer.error_counts(r['text'], h, 'cer_kana')
            c[:2] += e.errors, e.reference_chars
        if r['set'].startswith('terms_'):
            found = terms_in(r['text'], words)
            c[4:] += len(found), sum(norm(t) in norm(h) for t in found)
    return {k: v.tolist() for k, v in out.items()}


def numbers(c: dict) -> dict:
    """ja_train.judge が読む形。"""
    return {'cer': {k: float(100 * c[k][0] / c[k][1]) for k in ja_train.WORSE}, 'empty': int(sum(c[k][2] for k in ja_train.WORSE)), 'wrote': int(c['noise'][3]), 'silent': int(c['noise'][2] + c['noise'][3]),
            'terms': {k: float(100 * c['terms_' + k][5] / c['terms_' + k][4]) for k in ('quiet', 'noise')}}


def total(files: list[str]) -> dict[float, dict]:
    parts, seen = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(6, int))), collections.Counter()
    for f in files:
        d = json.load(open(f))
        seen[d['share']] += 1
        for k, v in d['counts'].items():
            parts[d['share']][k] += np.array(v)
    assert NOW in seen and len(set(seen.values())) == 1, f'そろっていない: {dict(seen)}'
    size = {s: {k: int(v[2] + v[3]) for k, v in p.items()} for s, p in parts.items()}
    assert all(v == size[NOW] for v in size.values()), f'聞いた本数がちがう: {size}'
    return {s: numbers(parts[s]) for s in sorted(parts)}


def best(all_: dict[float, dict]) -> float | None:
    """決まりを全部満たす割合のうち、用語がいちばん多く書けるもの。同じなら、元のモデルに近いほう。"""
    good = [s for s in sorted(all_) if s != NOW and not ja_train.judge(all_[NOW], all_[s])]
    return max(good, key=lambda s: sum(all_[s]['terms'].values()), default=None)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list')
    p.add_argument('--ev', nargs='+', required=True)
    for name in ('voice', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--shard', default='0/1')
    p = sub.add_parser('pack')
    p.add_argument('--app', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('count')
    for name in ('rows', 'heard', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--share', type=float, required=True)
    p = sub.add_parser('sum')
    p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'list':
        listing(a.ev, a.voice, a.out, a.shard)
    elif a.cmd == 'pack':
        pack(a.app, a.out)
    elif a.cmd == 'count':
        heard = dict(l.rstrip('\n').split('\t')[:2] for l in open(a.heard, encoding='utf-8'))
        c = count(json.load(open(a.rows, encoding='utf-8')), heard)
        json.dump({'share': a.share, 'counts': c}, open(a.out, 'w'))
    else:
        all_ = total(a.files)
        for s, v in all_.items():
            print('いまのアプリ' if s == NOW else f'割合 {s}', {k: round(x, 2) for k, x in v['cer'].items()}, '書かなかった', v['empty'], '声の無い音に書いた', v['wrote'], '/', v['silent'],
                  '用語', {k: round(x, 1) for k, x in v['terms'].items()})
            if s != NOW:
                print('  ', '決まりを満たす' if not (why := ja_train.judge(all_[NOW], v)) else '入れ替えない: ' + ' / '.join(why))
        print('RESULT 選んだ割合:', best(all_))


if __name__ == '__main__':
    main()
