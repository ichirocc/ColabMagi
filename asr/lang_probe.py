"""真ん中のマイク（日本語とベトナム語）で、日本語のモデルの中の信号から、声がどちらの言葉かを見分ける小さな判定を作り、確かめる。

なぜ: ベトナム語の 1〜4 秒の声の 1 割に、日本語のモデルが「確かな日本語」（点数 -0.3 以上）の文を書き、日本語とされてしまう。点数や語数の決まりでは直らなかった
（12-26）。日本語のモデルの encoder は、文にする前の声の響きを 1,024 個の数で持っている。その平均・ばらつき・最大に、1 行の掛け算（ロジスティック回帰）を足すだけで
言葉を見分ける。新しいモデルは要らず、時間もほとんど増えない。

  python -m asr.lang_probe learn --shard 0/4 --out l0.npz          学ぶ音の信号を取り出す（音は FLEURS と VietMed の train。どちらも配ってよい音）
  python -m asr.lang_probe test --shard 0/4 --ev 場所 --out t0.npz  確かめる音（asr/ja_compare.py の日本語、VietMed・FLEURS・ViMD の test）
  python -m asr.lang_probe report DIR --out probe.json              判定を作り、数字を出す

決まり（測る前に決めた）: 線は、確かめる音の半分で「確かな日本語とされた日本語の声を、1 本もベトナム語にしない」いちばん低い所に、余裕 1 を足して選ぶ。残りの半分で、
日本語の声を間違えるのが 0.2% 以下で、確かな日本語とされていた短いベトナム語の声の半分より多くを救えたら使う。文と音はどこにも出さない。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random

import numpy as np

SR, SURE = 16000, -0.3
MODEL = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
LANGS = ('ja', 'vi', 'ne')
LEARN = {'ja_read': 1800, 'vi_read': 700, 'vi_care': 1700, 'ne_read': 600}
TEST = {'vi_read': 500, 'vi_care': 900, 'vi_dialect': 900}
MARGIN = 1.0


def cut(x: np.ndarray, rng: random.Random, low: float, high: float) -> np.ndarray:
    """low〜high 秒の、いちばん音の大きい切れ端。"""
    m = int(SR * rng.uniform(low, high))
    return max((x[a:a + m] for a in (rng.randrange(max(1, len(x) - m + 1)) for _ in range(5))), key=lambda y: float(np.mean(y ** 2)))


def fleurs(lang: str, part: str, work: str) -> list[np.ndarray]:
    import tarfile

    from asr.vi_train import FLEURS, get, sound
    out = []
    with tarfile.open(get(f"{FLEURS.replace('vi_vn', lang)}audio/{part}.tar.gz", f'{work}/{lang}_{part}.tgz')) as t:
        for m in t:
            if m.isfile():
                out.append(sound(t.extractfile(m).read()))
    return out


def parquet(url: str, work: str) -> list[np.ndarray]:
    from asr.vi_train import get, sound, table
    p = get(url, f'{work}/t.parquet')
    out = [sound(r['audio']['bytes']) for r in table(p, ['audio'])]
    os.remove(p)
    return out


def heard(model, x: np.ndarray, seed: int, room: bool, below: float) -> tuple[np.ndarray, float]:
    """前後に静かな間を付けて（room = アプリの切り出しに近い長さ）聞かせる: (encoder の出力のまとめ, 文の点数。文が無ければ -9)。"""
    from asr.ne_input import quiet
    a, b = (SR, int(0.7 * SR)) if room else (SR // 10, SR // 10)
    y = quiet(len(x) + a + b, x, below, seed)
    y[a:a + len(x)] += x
    e = model.encode(model.mel(y))
    wrote, h = model.decode(e), e[0]
    return np.concatenate([h.mean(axis=1), h.std(axis=1), h.max(axis=1)]).astype(np.float32), model.score if wrote else -9.0


def run(clips, out: str):
    """clips = [(組, 音, 間を付けるか, 部屋の音は声の何 dB 下か)]。"""
    from asr.ja_compare import Parakeet
    model, rows = Parakeet('ja', MODEL), []
    for i, (kind, x, room, below) in enumerate(clips):
        if not np.any(x):
            continue
        f, score = heard(model, x, i, room, below)
        rows.append((kind, len(x) / SR, score, f))
        if i % 200 == 0:
            print(i, flush=True)
    kinds, dur, score, feats = zip(*rows)
    np.savez(out, kind=np.array(kinds), dur=np.array(dur, np.float32), score=np.array(score, np.float32), feats=np.array(feats, np.float16))
    print({k: kinds.count(k) for k in sorted(set(kinds))})


def learn(shard: str, out: str, work: str):
    from asr.vi_train import MED
    k, n = map(int, shard.split('/'))
    rng, clips = random.Random(100 + k), []
    sources = {'ja_read': lambda: fleurs('ja_jp', 'train', work), 'vi_read': lambda: fleurs('vi_vn', 'train', work),
               'vi_care': lambda: parquet(f'{MED}train-00000-of-00001.parquet', work), 'ne_read': lambda: fleurs('ne_np', 'train', work)}
    for kind, make in sources.items():
        xs = make()
        random.Random(1).shuffle(xs)
        for x in xs[k::n][:LEARN[kind] // n]:
            clips += [(kind, cut(x, rng, 0.4, 4), room, rng.uniform(5, 35)) for room in (True, False)]
    run(clips, out)


def test(shard: str, ev: str, out: str, work: str):
    import soundfile as sf

    from asr.vi_train import DIALECT, MED
    k, n = map(int, shard.split('/'))
    rng, clips = random.Random(200 + k), []
    sources = {'vi_read': lambda: fleurs('vi_vn', 'test', work), 'vi_care': lambda: parquet(f'{MED}test-00000-of-00001.parquet', work),
               'vi_dialect': lambda: parquet(f'{DIALECT}test-{3 * k:05d}-of-00014.parquet', work)}
    for kind, make in sources.items():
        xs = make()
        random.Random(1).shuffle(xs)
        clips += [(kind, cut(x, rng, 0.6, 4), True, 25) for x in (xs if kind == 'vi_dialect' else xs[k::n])[:TEST[kind] // n]]
    for e in [json.loads(line) for line in open(ev + '/list.jsonl', encoding='utf-8')][k::n]:
        if e['set'] in ('conv', 'short', 'read', 'quiet', 'home0', 'cafe0'):
            clips.append(('ja_' + e['set'], sf.read(f"{ev}/{e['wav']}", dtype='float32')[0], True, 25))
            if e['set'] in ('conv', 'read'):                              # 日本語も短い切れ端で。短い声ほど間違えやすい
                clips.append(('ja_cut', cut(clips[-1][1], rng, 0.6, 4), True, 25))
    run(clips, out)


def load(files: list[str]) -> dict[str, np.ndarray]:
    parts = [np.load(f) for f in sorted(files)]
    return {k: np.concatenate([p[k] for p in parts]) for k in ('kind', 'dur', 'score', 'feats')}


def report(folder: str, out: str):
    from sklearn.linear_model import LogisticRegression
    a, b = load(glob.glob(folder + '/l*.npz')), load(glob.glob(folder + '/t*.npz'))
    mu, sd = a['feats'].astype(np.float32).mean(axis=0), a['feats'].astype(np.float32).std(axis=0) + 1e-3
    fit = LogisticRegression(C=0.003, max_iter=500, class_weight='balanced').fit((a['feats'] - mu) / sd, [LANGS.index(k[:2]) for k in a['kind']])
    w, c = (fit.coef_[1] - fit.coef_[0]) / sd, float(fit.intercept_[1] - fit.intercept_[0])
    s = b['feats'].astype(np.float32) @ w + c - float(mu @ w)
    half = np.array([hashlib.md5(f'{k}|{d:.4f}|{i}'.encode()).digest()[0] & 1 for i, (k, d) in enumerate(zip(b['kind'], b['dur']))])
    sure, ja = b['score'] >= SURE, np.char.startswith(b['kind'], 'ja')
    line = float(s[(half == 0) & sure & ja].max()) + MARGIN
    print(f'学んだ {len(a["kind"])} 本、線 {line:.2f}（ベトナム語らしさ − 日本語らしさ）')
    for h, name in ((0, '線を選ぶ半分'), (1, '確かめる半分')):
        print(f'\n{name}')
        for kind in sorted(set(b['kind'])):
            for low, high in ((0, 1.5), (1.5, 99)):
                m = (half == h) & (b['kind'] == kind) & (b['dur'] >= low) & (b['dur'] < high)
                if m.any():
                    print(f'  {kind:11s} {low}-{high} 秒 {m.sum():4d} 本: 確かな日本語とされる {(m & sure).sum():4d} 本、そのうち線を超える {(m & sure & (s > line)).sum():3d} 本、全部では {100 * (s[m] > line).mean():5.1f}%')
        for lang, m in (('日本語', ja), ('ベトナム語', ~ja)):
            m = (half == h) & m & sure
            print(f'  確かな日本語とされた{lang}の声 {m.sum()} 本のうち、線を超える {(m & (s > line)).sum()} 本（線を変えると ' + '、'.join(f'{t:+d}: {(m & (s > line + t)).sum()}' for t in (-4, -2, 2)) + '）')
    json.dump({'model': MODEL.rsplit('/', 1)[1], 'line': line, 'bias': c - float(mu @ w), 'weights': [round(float(v), 6) for v in w]}, open(out, 'w'))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for cmd in ('learn', 'test'):
        p = sub.add_parser(cmd)
        p.add_argument('--shard', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--work', default='.')
        if cmd == 'test':
            p.add_argument('--ev', required=True)
    p = sub.add_parser('report')
    p.add_argument('dir')
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'learn':
        learn(a.shard, a.out, a.work)
    elif a.cmd == 'test':
        test(a.shard, a.ev, a.out, a.work)
    else:
        report(a.dir, a.out)


if __name__ == '__main__':
    main()
