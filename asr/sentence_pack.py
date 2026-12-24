"""用語を文と音で直す仕組み（asr/sentence_repair.py）の材料を、アプリが読む 1 つのファイルにまとめる。

  python -m asr.sentence_pack READER.npz STATISTICS.arpa OUT.bin      まわりの言葉の表は、統計と同じ名前の .npz（asr/ja_context.py が、いっしょに作る）
  python -m asr.sentence_pack stand-in OUT.bin          同じ大きさの、役に立たないファイル。だれでも見られる計算機で、速さとメモリを測るとき用

中身は順に、印 MJST1、直すかどうかの決まり（asr/app_context/sentence_rule.tsv）、音をかなで読む部品（MJSR1、重みは 8 ビット）、まわりの言葉の表、
文字の並びの統計（MJCM1、確率は 256 段）。決まりは、この部品と表と統計に合わせて作ったものなので、1 つのファイルにして、別々に替えられないようにする。数はすべて little endian。
読むのは、アプリの rtranslator-native の sentence_repair.rs、sound_reader.rs、char_model.rs。
できたファイルはモデルにあたるので、公開のリポジトリには置かない（利用者が認めるまで）。
"""
from __future__ import annotations

import math
import os
import struct
import sys
import tempfile

import numpy as np

from asr.sentence_repair import AROUND, RULE, SUBJECTS

SPECIAL = ['<unk>', '<s>', '</s>']
SHARP = .8      # stand-in の、最後の層の重みの大きさ。小さくすると、どの用語も見つかったことになり、本物よりずっと重くなる（.8 で、本物より 2 割ほど重い）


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


def beside(path: str) -> bytes:
    """用語の数、介護の話らしさの表、用語ごとの表、用語を 1 行ずつ。"""
    z = np.load(path)
    return words(len(z['words'])) + z['subject'].tobytes() + z['around'].tobytes() + '\n'.join(z['words'].tolist()).encode()


def pack(reader_path: str, arpa: str, rule: str = RULE) -> bytes:
    parts = open(rule, 'rb').read(), reader(reader_path), beside(os.path.splitext(arpa)[0] + '.npz')
    return b''.join([b'MJST1\0\0\0', *(x for part in parts for x in (words(len(part)), part)), statistics(arpa)])


def stand_in(folder: str) -> bytes:
    """統計は、公開の会話の文（RealPersonaChat。足りない分は逆さに読む）を、並びの数が本物と同じになるまで数えたもの。
    音の部品は、でたらめな重み。まわりの言葉の表は、すべて 0。"""
    from asr.ja_context import chat, terms as names
    from asr.ja_terms import HERE, kata, sound
    from asr.open_voice import KANA
    from asr.sentence_repair import MORA
    sizes, seen = (5459, 319362, 1213599, 1184194), [{}, {}, {}, {}]
    lines = list(chat())
    for line in (*lines, *(line[::-1] for line in lines)):
        run = ['<s>', *line, '</s>']
        for k, (n, grams) in enumerate(zip(sizes, seen), 1):
            for i in range(len(run) - k + 1):
                g = tuple(run[i:i + k])
                if g in grams or len(grams) < n and (k == 1 or g[:-1] in seen[k - 2]):
                    grams[g] = grams.get(g, 0) + 1
    seen[0] = {('<unk>',): 1, **seen[0]}
    print('並びの数', *map(len, seen))
    total = sum(seen[0].values())
    with open(folder + '/stand_in.arpa', 'w', encoding='utf-8') as f:
        for k, grams in enumerate(seen, 1):
            f.write(f'\\{k}-grams:\n')
            for g, n in grams.items():
                f.write(f"{math.log10(n / (seen[k - 2][g[:-1]] + 1 if k > 1 else total)):.4f}\t{' '.join(g)}" + ('\t-0.4\n' if k < 4 else '\n'))
    terms = [line.split('\t')[1] for line in open(HERE + '/app_terms/sound_terms.tsv', encoding='utf-8') if line.strip() and line[0] != '#']
    units = ['_', *sorted({*KANA, *(m for t in terms for m in MORA.findall(sound(kata(t))))})]
    g, hidden = np.random.default_rng(0), 192
    w = {'mu': np.zeros(1024), 'sd': np.ones(1024), 'aw': g.normal(0, .05, (hidden, 1024)), 'ab': np.zeros(hidden), 'cw': g.normal(0, .05, (hidden, hidden, 5)),
         'cb': np.zeros(hidden), 'ow': g.normal(0, SHARP, (2, len(units), hidden)), 'ob': np.zeros((2, len(units)))}
    np.savez(folder + '/reader.npz', units=np.array(units), **{k: v.astype(np.float32) for k, v in w.items()})
    np.savez(folder + '/stand_in.npz', words=np.array(names()), subject=np.zeros(SUBJECTS, np.int8), around=np.zeros((len(names()), AROUND), np.int8))
    return pack(folder + '/reader.npz', folder + '/stand_in.arpa')


if __name__ == '__main__':
    if sys.argv[1] == 'stand-in':
        with tempfile.TemporaryDirectory() as folder:
            data = stand_in(folder)
    else:
        data = pack(sys.argv[1], sys.argv[2])
    open(sys.argv[-1], 'wb').write(data)
    print(len(data), 'バイト')
