"""公開したネパール語のモデル（parakeet-ne-v1）が、短い言葉と介護の文のどこを間違えるかを調べる（次の学習で何を足すかを決めるため）。

  python -m asr.ne_errors list --rl 場所 --out x     発話ごとの正解と、モデルが書いた文を x/errors.jsonl に書き、数だけを画面に出す
  python -m asr.ne_errors show x/errors.jsonl        手元で、間違いを種類ごとに並べる

見るのは探索側の発話だけ（確認側は採否の判定専用で、発話ごとには見ない。asr/textnorm.py の care_side）。文は非公開なので、記録には数だけを出し、
errors.jsonl は暗号化して渡す（asr/handoff.py）。
"""
from __future__ import annotations

import argparse
import collections
import difflib
import io
import json
import os
import re

import numpy as np

from asr import textnorm

SETS = {'eval_short': '短い言葉', 'eval_care2': '介護の文'}
KINDS = ('そのまま', '区切りだけ違う', 'つづりだけ違う', '1〜2 字違う', '大きく違う', '何も書かない')


def sound(t: str) -> str:
    """読みが同じになる書き方をそろえる（長短の母音、鼻にかかる印、श/ष/स、ब/व、語の終わりの ्）。翻訳に渡しても意味の変わらない違い。"""
    for a, b in (('ज्ञ', 'ग्य'), ('ृ', '्रि'), ('ऋ', 'रि'), ('ई', 'इ'), ('ऊ', 'उ'), ('ी', 'ि'), ('ू', 'ु'), ('ष', 'स'), ('श', 'स'), ('ण', 'न'), ('व', 'ब')):
        t = t.replace(a, b)
    t = re.sub('[ङञनम]्(?=[क-ह])|[ंँः]', '', t)
    return re.sub(r'्(?=\s|$)', '', t).replace(' ', '')


def kind(ref: str, hyp: str) -> str:
    if not hyp:
        return KINDS[5]
    if hyp == ref:
        return KINDS[0]
    if hyp.replace(' ', '') == ref.replace(' ', ''):
        return KINDS[1]
    if sound(hyp) == sound(ref):
        return KINDS[2]
    return KINDS[3] if textnorm.cer_counts(sound(ref), sound(hyp))[0] <= 2 else KINDS[4]


def write(rl: str, out: str):
    import soundfile as sf
    from asr.ja_compare import NE_MODEL, Parakeet
    from asr.prep_data import to16k
    m, wav, rows = Parakeet('ne_model', NE_MODEL), out + '/one.wav', []
    os.makedirs(out, exist_ok=True)
    for s, name in SETS.items():
        for line in open(f'{rl}/manifests/{s}.jsonl', encoding='utf-8'):
            e = json.loads(line)
            if e['side'] != 'explore':
                continue
            with open(f"{rl}/shards/{e['shard']}", 'rb') as g:
                g.seek(e['off'])
                x, sr = sf.read(io.BytesIO(g.read(e['len'])), dtype='float32')
            sf.write(wav, np.asarray(to16k(x, sr), np.float32), 16000, subtype='FLOAT')
            ref, hyp = textnorm.repair(e.get('text') or ''), textnorm.normalize(m(wav))
            rows.append({'set': s, 'ref': ref, 'hyp': hyp, 'score': round(m.score, 3), 'dur': e.get('dur'), 'kind': kind(ref, hyp),
                         **{k: e[k] for k in ('voice', 'spk', 'style', 'term', 'aug') if k in e}})
        v = [r for r in rows if r['set'] == s]
        c = collections.Counter(r['kind'] for r in v)
        print(f'{name}: {len(v)} 本（探索側）。' + '、'.join(f'{k} {100 * c[k] / max(1, len(v)):.1f}%' for k in KINDS), flush=True)
    os.path.exists(wav) and os.remove(wav)
    with open(out + '/errors.jsonl', 'w', encoding='utf-8') as f:
        f.write('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n')


def show(path: str):
    rows = [json.loads(x) for x in open(path, encoding='utf-8')]
    for s, name in SETS.items():
        v = [r for r in rows if r['set'] == s]
        print(f'\n######## {name} {len(v)} 本 ########')
        for k in KINDS[2:]:
            w = [r for r in v if r['kind'] == k]
            print(f'\n-- {k}: {len(w)} 本')
            by = collections.defaultdict(collections.Counter)
            for r in w:
                by[r['ref']][r['hyp']] += 1
            for ref, hyps in sorted(by.items(), key=lambda x: -sum(x[1].values()))[:40]:
                print(f'  {ref}  →  ' + ' / '.join(f'{h or "(無し)"}×{n}' for h, n in hyps.most_common(5)))
        swap = collections.Counter()
        for r in v:
            a, b = r['ref'], r['hyp']
            if b and r['kind'] in KINDS[3:5]:
                for op, i, j, p, q in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                    if op != 'equal' and j - i <= 2 and q - p <= 2:
                        swap[(a[i:j] or '·', b[p:q] or '·')] += 1
        print('\n-- 取り違えの多い字（正解 → 書いた字）:', '  '.join(f'{a}→{b}×{n}' for (a, b), n in swap.most_common(40)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list'); p.add_argument('--rl', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('show'); p.add_argument('path')
    a = ap.parse_args()
    write(a.rl, a.out) if a.cmd == 'list' else show(a.path)


if __name__ == '__main__':
    main()
