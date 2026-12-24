"""用語を文と音で直す仕組み（asr/sentence_repair.py）に学ばせる 2 つ、音をかなで読む部品と、手がかりの重みを作る。材料は asr/ja_kana.py。

  python -m asr.sentence_learn reader  --out r.npz DIR…                                      部品。材料は learn と open/talk（CPU で 15 分ほど）
                                                                                             --start 前の.npz なら、できている部品に続けて学ばせる（声を足すとき。数分）
  python -m asr.sentence_learn numbers --out n0.json --reader r.npz --statistics u30.bin --shard 0/4 DIR…
                                                                                             音ごとの、直す候補と手がかり。材料は open/rule と、確かめ用の組
  python -m asr.sentence_learn rule    --out rule.tsv --reader r.npz --statistics u30.bin n*.json     重み（open/rule の手がかりから）
  python -m asr.sentence_learn judge   --reader r.npz --statistics u30.bin --learn 'n*.json' t*.json  確かめ用の組で、いまのアプリと比べる。どの文も、その文から学んでいない重みで測る

部品だけの良し悪しは「拍の読みまちがい」、仕組み全体は「用語が正しく書けた割合」と「余計な書きかえ」で見る。
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import time
import zlib

import numpy as np

from asr.ja_terms import HERE, distance, kata, norm, sound
from asr.open_voice import phonemes
from asr.sentence_repair import MORA, NAMES

LINE = .8                   # 直す線（12-24 に、余計な書きかえの数を見て決めた）
HIDDEN, BATCH = 192, 1500   # 中の数の個数、一度に見るフレーム数（大きくすると、同じ時間ではあまり学べない）
SEEN = 8                    # 学ばせる文にこの数より少ない拍は、用語に出てくるときだけ扱う


def material(dirs: list[str]):
    """[フォルダごとの数字の表]、[(表の番号, 始まり, 長さ, 拍の並び, 組の名前, 文の番号)]"""
    tables, rows = [], []
    for q, d in enumerate(dirs):
        scale = np.load(d + '/scale.npy') if os.path.exists(d + '/scale.npy') else None
        tables.append((np.load(d + '/h.npy', mmap_mode='r'), scale))
        for r in json.load(open(d + '/rows.json', encoding='utf-8')):
            who = {'open': '機械の声', 'own': '利用者の声'}.get(r['kind'], '人の声')
            name = f"{who} {'雑音' if r['snr'] else '静か'}"
            rows.append((q, r['at'], r['frames'], MORA.findall(r['kana']), name, r['id']))
    return tables, rows


def parts(mora: str) -> tuple[str, str]:
    """拍を、始めの音と母音に分ける。めずらしい拍（ギャ）も、ほかの拍（ギ、カ）から学べるように。"""
    p = phonemes(mora).replace('ɨ', 'ɯ').replace('ʣ', 'z')
    return (p[:-1], p[-1]) if p[-1:] in tuple('aiɯeo') else (mora, '')


def reader(out: str, dirs: list[str], seconds: float, hidden: int = HIDDEN, start: str | None = None):
    import torch
    import torch.nn.functional as F
    from torch import nn
    random.seed(0), torch.manual_seed(0), np.random.seed(0), torch.set_num_threads(4)
    tables, rows = material(dirs)
    count = collections.Counter(m for r in rows for m in r[3])
    needed = {m for line in open(HERE + '/app_terms/sound_terms.tsv', encoding='utf-8') if line.strip() and line[0] != '#' for m in MORA.findall(sound(kata(line.split('\t')[1])))}
    before = np.load(start) if start else None
    units = before['units'][1:].tolist() if start else sorted({m for m, n in count.items() if n >= SEEN} | needed)
    hidden = len(before['ab']) if start else hidden
    ids = {m: i + 1 for i, m in enumerate(units)}
    rows = [(*r[:3], [ids.get(m, ids.get(m[0])) for m in r[3] if m in ids or m[0] in ids], *r[4:]) for r in rows]
    rows = [r for r in rows if 0 < len(r[3]) < 1.8 * r[2]]
    held = [r for r in rows if zlib.crc32(r[5].encode()) % 20 == 0]                # 20 文に 1 文は学ばせず、読みまちがいを数える
    rows = [r for r in rows if zlib.crc32(r[5].encode()) % 20]
    print(f'{len(rows)} 本 {sum(r[2] for r in rows) * .08 / 3600:.1f} 時間、拍 {len(units)} 種類、用語に出てくるのに少ない拍', {m: count[m] for m in sorted(needed) if count[m] < 50})

    def numbers(r):
        h, scale = tables[r[0]]
        x = h[r[1]:r[1] + r[2]].astype(np.float32)
        return x if scale is None else x * scale

    some = np.concatenate([numbers(r) for r in random.sample(rows, min(800, len(rows)))])
    mu, sd = (torch.tensor(before[k]) for k in ('mu', 'sd')) if start else (torch.tensor(some.mean(0)), torch.tensor(some.std(0) + 1e-4))
    heads, vowels = (sorted({parts(m)[i] for m in units}) for i in (0, 1))

    class Net(nn.Module):
        """1024 個の数字 → hidden 個 → 前後 2 フレームと合わせる → 1 フレームから 2 つの答え。拍の重み = 始めの音 + 母音 + その拍だけの分"""

        def __init__(self):
            super().__init__()
            self.a, self.c, self.drop = nn.Linear(1024, hidden), nn.Conv1d(hidden, hidden, 5, padding=2), nn.Dropout(.15)
            self.head, self.vowel, self.own = (nn.Parameter(torch.randn(2, n, hidden) * .02) for n in (len(heads), len(vowels), len(units)))
            self.nothing, self.bias = nn.Parameter(torch.zeros(2, 1, hidden)), nn.Parameter(torch.zeros(2, len(units) + 1))
            self.register_buffer('h', torch.tensor([heads.index(parts(m)[0]) for m in units]))
            self.register_buffer('v', torch.tensor([vowels.index(parts(m)[1]) for m in units]))

        def weights(self):
            return torch.cat([self.nothing, self.head[:, self.h] + self.vowel[:, self.v] + self.own], 1)

        def forward(self, x):
            y = F.relu(self.a(self.drop((x - mu) / sd)))
            y = self.drop(y + F.relu(self.c(y.transpose(1, 2)).transpose(1, 2)))
            return (torch.einsum('bth,kuh->btku', y, self.weights()) + self.bias).flatten(1, 2).log_softmax(-1)

    def batches(rs, shuffle=True):
        out, b = [], []
        for r in sorted(rs, key=lambda r: r[2] + (random.random() * 20 if shuffle else 0)):
            if b and (len(b) + 1) * max(r[2], b[-1][2]) > BATCH:
                out.append(b)
                b = []
            b.append(r)
        out.append(b)
        if shuffle:
            random.shuffle(out)
        return out

    def load(b):
        x = np.zeros((len(b), max(r[2] for r in b), 1024), np.float32)
        for i, r in enumerate(b):
            x[i, :r[2]] = numbers(r)
        return torch.tensor(x), torch.tensor([2 * r[2] for r in b])

    def misread():
        net.eval()
        wrong, n = collections.Counter(), collections.Counter()
        with torch.no_grad():
            for b in batches(held, False):
                x, long = load(b)
                best = net(x).argmax(-1).numpy()
                for r, s, t in zip(b, best, long):
                    said = [int(u) for i, u in enumerate(s[:t]) if u and (i == 0 or s[i - 1] != u)]
                    wrong[r[4]] += distance(r[3], said)
                    n[r[4]] += len(r[3])
        net.train()
        return '、'.join(f'{k} {100 * wrong[k] / n[k]:.2f}%' for k in sorted(n))

    net = Net()
    if start:                                                       # 前の部品の拍の重みは、もう 1 つの数にまとまっている。その拍だけの分として受け取る
        with torch.no_grad():
            for p, k in ((net.a.weight, 'aw'), (net.a.bias, 'ab'), (net.c.weight, 'cw'), (net.c.bias, 'cb'), (net.bias, 'ob')):
                p.copy_(torch.tensor(before[k]))
            net.nothing.copy_(torch.tensor(before['ow'][:, :1])), net.own.copy_(torch.tensor(before['ow'][:, 1:])), net.head.zero_(), net.vowel.zero_()
        print('始め 拍の読みまちがい', misread(), flush=True)
    best, own = (3e-4, .01) if start else (3e-3, .3)                 # 学ぶ速さと、その拍だけの分をどれだけ小さく保つか
    opt = torch.optim.AdamW([{'params': [p for n, p in net.named_parameters() if n != 'own'], 'weight_decay': .01}, {'params': [net.own], 'weight_decay': own}], lr=best)
    begun, step, turn = time.time(), 0, 0
    while time.time() - begun < seconds:
        turn, total, todo = turn + 1, 0.0, batches(rows)
        for b in todo:
            done = min(1, (time.time() - begun) / seconds)
            for g in opt.param_groups:
                g['lr'] = best * min(step / 60, 1) * (.5 + .5 * math.cos(math.pi * done)) + 1e-6
            x, long = load(b)
            loss = F.ctc_loss(net(x).transpose(0, 1), torch.tensor([u for r in b for u in r[3]]), long, torch.tensor([len(r[3]) for r in b]), zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total, step = total + loss.item(), step + 1
            if done >= 1:
                break
        print(f'{turn} 回目 {time.time() - begun:.0f} 秒 損失 {total / len(todo):.3f} 拍の読みまちがい {misread()}', flush=True)
    a, c = net.a, net.c
    w = {'mu': mu, 'sd': sd, 'aw': a.weight, 'ab': a.bias, 'cw': c.weight, 'cb': c.bias, 'ow': net.weights(), 'ob': net.bias}
    np.savez(out, **{k: v.detach().numpy() for k, v in w.items()}, units=np.array(['_', *units]))


def candidates(out: str, dirs: list[str], reader: str, statistics: str, shard: str):
    from asr.ja_compare import Parakeet
    from asr.sentence_repair import SentenceTerms
    from asr.sound_repair import SoundTerms, one_reading
    k, n = map(int, shard.split('/'))
    model, rows = Parakeet(), []
    today, new = SoundTerms(model.vocab, one_reading()), SentenceTerms(model.vocab, reader, statistics)
    for d in dirs:
        h = np.load(d + '/h.npy', mmap_mode='r')
        for r in json.load(open(d + '/rows.json', encoding='utf-8'))[k::n]:
            x = h[r['at']:r['at'] + r['frames']].astype(np.float32)
            lp = model.ctc(x)
            plain, near = new.places(lp, x, r['toks'])
            text, fixes = today.repair(lp, r['toks'])
            rows.append({'id': r['id'], 'set': r['set'], 'noise': bool(r['snr']) if 'snr' in r else '雑音' in r['set'], 'ref': r['ref'], 'terms': r['terms'], 'plain': plain,
                         'today': [text, [f[1] for f in fixes]], 'near': [[int(k), a, z, [float(v) for v in x]] for k, a, z, x in near]})
    json.dump(rows, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本、候補', sum(len(r['near']) for r in rows))


def said(term: str, r: dict) -> bool:
    """その用語が、本当に話された言葉か。"""
    return norm(term) in {norm(f) for forms in r['terms'] for f in forms} or norm(term) in norm(r['ref'])


def letter(name: str) -> str:
    """文の組: 同じ組の文は、声がちがっても同じ文なので、いっしょに学ばせるか、いっしょに測る。"""
    m = re.match('([B-E]) |(?:sentences|everyday)_([b-e])$', name)
    return (m[1] or m[2]).upper() if m else 'A' if name in ('sentences', 'everyday', '静か', '雑音', '普通の言葉', '普通の言葉+雑音') else name


def fit(rows: list[dict], names: list[str]):
    """候補が本当に話された言葉だった割合に合う重み。"""
    from sklearn.linear_model import LogisticRegression
    x = np.array([c[3] for r in rows for c in r['near']])
    y = np.array([said(names[c[0]], r) for r in rows for c in r['near']])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    m = LogisticRegression(max_iter=5000).fit((x - mu) / sd, y)
    w = np.round(m.coef_[0] / sd, 4)
    return float(np.round(m.intercept_[0] - (m.coef_[0] / sd * mu).sum(), 4)), w


def load_rows(files: list[str]) -> list[dict]:
    return [r for f in files for r in json.load(open(f, encoding='utf-8'))]


def rule(out: str, files: list[str], reader: str, statistics: str):
    from asr.sentence_repair import SentenceTerms
    vocab = [line.rstrip('\n') for line in open(glob.glob('app_model/**/vocab.txt', recursive=True)[0], encoding='utf-8')]
    names, rows = [t[0] for t in SentenceTerms(vocab, reader, statistics).terms], load_rows(files)
    const, w = fit(rows, names)
    used = {'reader': reader, 'statistics': statistics, 'beside': os.path.splitext(statistics)[0] + '.npz'}
    sha = {k: hashlib.sha256(open(p, 'rb').read()).hexdigest() for k, p in used.items()}
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# 介護の用語を文と音で直す決まり（asr/sentence_repair.py）。手がかりの名前と重み。line 以上の合計で直す\n'
                '# asr/sentence_learn.py が、学習に使ってよい声だけから作った。reader、statistics、beside は、いっしょに使うファイルの SHA-256\n')
        f.write(f'line\t{LINE}\nconst\t{const}\n' + ''.join(f'{k}\t{v}\n' for k, v in zip(NAMES, w.tolist())) + ''.join(f'#{k}\t{v}\n' for k, v in sha.items()))
    print(open(out, encoding='utf-8').read())


def judge(files: list[str], learn: str, reader: str, statistics: str, lines=(LINE,)):
    from asr.sentence_repair import SentenceTerms
    vocab = [line.rstrip('\n') for line in open(glob.glob('app_model/**/vocab.txt', recursive=True)[0], encoding='utf-8')]
    new, rows, known = SentenceTerms(vocab, reader, statistics), load_rows(files), load_rows(sorted(glob.glob(learn)))
    names, ways, table = [t[0] for t in new.terms], ['直さない', 'いまのアプリ', *(f'新しい直し方（線 {line}）' for line in lines)], collections.defaultdict(collections.Counter)
    for part in sorted({letter(r['set']) for r in rows}):
        new.const, new.weights = fit([r for r in known if letter(r['set']) != part], names)
        for r in (r for r in rows if letter(r['set']) == part):
            texts = [(r['plain'].strip(), []), r['today']]
            for new.line in lines:
                text, fixes = new.choose(r['plain'], [(k, a, z, x) for k, a, z, x in r['near']])
                texts.append((text, [f[1] for f in fixes]))
            for way, (text, fixes) in zip(ways, texts):
                c = table[r['set'], way]
                c['clips'] += 1
                c['same'] += norm(text) == norm(r['ref'])
                c['bad'] += sum(not said(t, r) for t in fixes)
                for forms in r['terms']:
                    c['terms'] += 1
                    c['right'] += any(norm(f) in norm(text) for f in forms)
    for name in sorted({k[0] for k in table}):
        for way in ways:
            c = table[name, way]
            print(f"{name:14s} {way}: {c['clips']} 本、" + (f"言葉 {100 * c['right'] / c['terms']:.1f}%、" if c['terms'] else '') + f"全部合った文 {100 * c['same'] / c['clips']:.1f}%、余計な書きかえ {c['bad']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for cmd in ('reader', 'numbers', 'rule', 'judge'):
        p = sub.add_parser(cmd)
        p.add_argument('paths', nargs='+')
        if cmd != 'judge':
            p.add_argument('--out', required=True)
        if cmd == 'reader':
            p.add_argument('--seconds', type=float, default=900)
            p.add_argument('--hidden', type=int, default=HIDDEN)
            p.add_argument('--start')
        else:
            p.add_argument('--reader', required=True)
            p.add_argument('--statistics', required=True)
        if cmd == 'numbers':
            p.add_argument('--shard', default='0/1')
        if cmd == 'judge':
            p.add_argument('--learn', required=True)
            p.add_argument('--lines', default=str(LINE))
    a = ap.parse_args()
    if a.cmd == 'reader':
        reader(a.out, a.paths, a.seconds, a.hidden, a.start)
    elif a.cmd == 'numbers':
        candidates(a.out, a.paths, a.reader, a.statistics, a.shard)
    elif a.cmd == 'rule':
        rule(a.out, a.paths, a.reader, a.statistics)
    else:
        judge(a.paths, a.learn, a.reader, a.statistics, [float(x) for x in a.lines.split(',')])


if __name__ == '__main__':
    main()
