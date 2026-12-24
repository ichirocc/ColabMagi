"""用語を文と音で直す仕組み（asr/sentence_repair.py）の材料を、アプリが読む 1 つのファイルにまとめる。

  python -m asr.sentence_pack READER.npz STATISTICS.arpa OUT.bin

中身は順に、印 MJST1、直すかどうかの決まり（asr/app_context/sentence_rule.tsv）、音をかなで読む部品（MJSR1、重みは 8 ビット）、文字の並びの統計（MJCM1、確率は 256 段）。
重みはこの部品と統計に合わせて決めたものなので、3 つを 1 つのファイルにして、別々に替えられないようにする。数はすべて little endian。
読むのは、アプリの rtranslator-native の sentence_repair.rs、sound_reader.rs、char_model.rs。
できたファイルはモデルにあたるので、公開のリポジトリには置かない（利用者が認めるまで）。
"""
from __future__ import annotations

import struct
import sys

import numpy as np

from asr.sentence_repair import RULE

SPECIAL = ['<unk>', '<s>', '</s>']


def words(*n) -> bytes:
    return struct.pack(f'<{len(n)}I', *n)


def rows(weights, bias) -> bytes:
    """1 行（出力 1 つ）ごとに、いちばん大きい重みが 127 になるようにそろえた 8 ビットの重み、行ごとの倍率、足す数。"""
    scale = np.abs(weights).max(1, keepdims=True) / 127 + 1e-12
    return np.round(weights / scale).astype(np.int8).tobytes() + scale[:, 0].astype('<f4').tobytes() + bias.astype('<f4').tobytes()


def reader(path: str) -> bytes:
    z = np.load(path)
    w = {k: z[k] for k in z.files}
    units, hidden = [str(u) for u in w['units']], len(w['ab'])
    first = w['aw'] / w['sd']                                     # 平均と幅をそろえる計算も、1 つ目の層に入れる
    out = [b'MJSR1\0\0\0', words(first.shape[1], hidden, len(units)), rows(first, w['ab'] - first @ w['mu']),
           rows(w['cw'].transpose(0, 2, 1).reshape(hidden, -1), w['cb']), rows(w['ow'].reshape(-1, hidden), w['ob'].reshape(-1))]
    names = '\n'.join(units).encode()
    return b''.join(out + [words(len(names)), names])


def steps(v):
    """数を 256 段に分け、（段ごとの値、何段目か）にする。段の境は、同じ数ずつ入るように取る。"""
    edges = np.unique(np.quantile(v, np.linspace(0, 1, 257))) if len(v) else np.zeros(1)
    step = np.clip(np.searchsorted(edges, v, 'right') - 1, 0, max(len(edges) - 2, 0))
    return np.array([v[step == i].mean() if (step == i).any() else 0 for i in range(256)], '<f4').tobytes(), step.astype(np.uint8).tobytes()


def statistics(path: str) -> bytes:
    """KenLM の ARPA（文字 1〜4 つの並び）から。並びは、前の長さの並びごとにまとめ、最後の文字だけを書く。"""
    grams, order = {1: [], 2: [], 3: [], 4: []}, 0
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line.startswith('\\'):
            order = int(line[1]) if line[1].isdigit() else 0
        elif order and line:
            prob, run, *back = line.split('\t')
            grams[order].append((run.split(' '), float(prob), float(back[0]) if back else 0.0))
    single = {run[0]: (prob, back) for run, prob, back in grams[1]}
    chars = SPECIAL + sorted((c for c in single if c not in SPECIAL), key=ord)
    ids = {c: i for i, c in enumerate(chars)}
    out = [b'MJCM1\0\0\0', words(*(len(grams[k]) for k in (1, 2, 3, 4))), words(*(0 if c in SPECIAL else ord(c) for c in chars)),
           np.array([single[c] for c in chars], '<f4').tobytes()]
    before = {(i,): i for i in range(len(chars))}
    for k in (2, 3, 4):
        rows_k = sorted((tuple(ids[c] for c in run), prob, back) for run, prob, back in grams[k])
        count = np.zeros(len(before), int)
        for run, _, _ in rows_k:
            count[before[run[:-1]]] += 1
        packed = bytearray()                                      # 続きの数。1 バイトに 7 ビットずつ、続くときは 8 ビット目を立てる
        for n in count.tolist():
            while n > 127:
                packed.append(n & 127 | 128)
                n >>= 7
            packed.append(n)
        out += [words(len(packed)), bytes(packed), np.array([run[-1] for run, _, _ in rows_k], '<u2').tobytes(), *steps(np.array([r[1] for r in rows_k]))]
        if k < 4:
            out += steps(np.array([r[2] for r in rows_k]))
        before = {run: i for i, (run, _, _) in enumerate(rows_k)}
    return b''.join(out)


def pack(reader_path: str, arpa: str, rule: str = RULE) -> bytes:
    text, sounds = open(rule, 'rb').read(), reader(reader_path)
    return b''.join([b'MJST1\0\0\0', words(len(text)), text, words(len(sounds)), sounds, statistics(arpa)])


if __name__ == '__main__':
    data = pack(sys.argv[1], sys.argv[2])
    open(sys.argv[3], 'wb').write(data)
    print(len(data), 'バイト')
