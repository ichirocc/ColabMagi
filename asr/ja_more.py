"""日本語の採用の決まり（asr/ja_judge.py）に足す、読み上げと声の無い音。

  python -m asr.ja_more --ev ev --out more      ev = asr/ja_compare.py prep の音。同じ音は使わない

asr/ja_compare.py の読み上げ 150 本と声の無い音 120 本では、モデルどうしの差が、どれも偶然の幅に入ってしまった（12-26）。読み上げの 1 本
（アルファベットの団体名を、新しいモデルがカタカナで正しく書いた文）だけで、差の半分を決めていたこともある。そこで、FLEURS test の残りのうち、
正解にアルファベットの無い文の全部と、声の無い音を種類ごとに 160 本足す。音は評価にだけ使い、配らない。
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import random
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from asr.ja_compare import FLEURS, NOISE, SR, get, jsonl, load, rms

EACH = 160                          # 声の無い音の、種類ごとの本数
SOURCES = {'cafe': 'WHAM! noise', 'home': 'ESC-50', 'music': 'Free Music Archive'}


def latin(text: str) -> bool:
    """アルファベットのある文。読みを仮名で比べられない（「USA」と「アメリカ」、「ユーエスエー」は、どれも正しい）。"""
    return bool(re.search('[A-Za-zＡ-Ｚａ-ｚ]', text))


def prep(ev: str, out: str) -> None:
    os.makedirs(out + '/wav', exist_ok=True)
    old, rows, rng = {os.path.basename(r['wav'])[:-4] for r in load(ev)}, [], random.Random(26)

    def add(kind, name, x, text):
        p = f'wav/{kind}_{name}.wav'
        sf.write(f'{out}/{p}', np.clip(x, -1, 1), SR, subtype='PCM_16')
        rows.append({'set': kind, 'wav': p, 'text': text, 'dur': round(len(x) / SR, 3)})

    ref = {r[1]: r[2] for r in csv.reader(get(FLEURS + 'test.tsv').decode('utf-8').splitlines(), delimiter='\t', quoting=csv.QUOTE_NONE)}
    get(FLEURS + 'audio/test.tar.gz', out + '/test.tar.gz')
    with tarfile.open(out + '/test.tar.gz') as tar:
        for m in tar:
            name = os.path.basename(m.name)
            if m.isfile() and name in ref and 'read_' + name[:-4] not in old and not latin(ref[name]):
                x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype='float32')
                assert sr == SR
                add('read', name[:-4], x, ref[name])
    os.remove(out + '/test.tar.gz')

    files = collections.defaultdict(list)
    for x in jsonl(get(NOISE + 'data/noise.jsonl')):
        files[x['source']].append(x['file'])
    for kind, source in SOURCES.items():
        new = [f for f in sorted(files[source]) if f'noise_{kind}_{os.path.basename(f)[:-5]}' not in old]
        new = rng.sample(new, min(EACH + 40, len(new)))          # 形の合わない音と、ほとんど無音のものの分だけ多めに取る
        with ThreadPoolExecutor(8) as ex:
            sounds = list(ex.map(lambda f: get(NOISE + f), new))
        n = 0
        for f, b in zip(new, sounds):
            x, sr = sf.read(io.BytesIO(b), dtype='float32')
            x = (x if x.ndim == 1 else x.mean(1))[:8 * SR]
            if n < EACH and sr == SR and rms(x) > 1e-4:
                add('noise', f'{kind}_{os.path.basename(f)[:-5]}', x * (10 ** (-30 / 20) / rms(x)), '')
                n += 1
    with open(out + '/list.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    print(dict(collections.Counter(r['set'] for r in rows)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ev', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    prep(a.ev, a.out)
