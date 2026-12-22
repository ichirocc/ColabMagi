"""FLEURS の学習用のうち、12 秒を超えるために使っていなかった録音を、文の途中の間（ま）で切り分けて使えるようにする。
Kaggle の CPU ノートブック（magi-asr-ne-extra）で動かす。GPU 枠は使わない。

なぜ: FLEURS（いろいろな人が文を読み上げた、自然な声）の学習用 11.3 時間のうち 6.6 時間（1,495 本。そこにしか無い文が 507）が、
仕様の「0.4〜12 秒」に入らず、丸ごと捨てられていた。自然な声の文はこのほかにほとんど無い（OpenSLR54 は中央 3.3 秒の短い読み上げ）。

切り方:
  1 前後の無音を切るだけで 12 秒に収まるなら、そのまま使う
  2 収まらなければ、公開の IndicConformer（ネパール語, MIT）に聞かせて、語ごとの時刻を得る。認識した文と正しい文が
    「切れ目の両側で」同じ所だけを候補にし、その間のいちばん長い無音の真ん中で切る（どの語までがどちら側かを、取り違えないため）
  3 切った後のそれぞれで、認識と正しい文の違いが大きいものは捨てる（文と声が合っていない録音）
出力（--out）: shards/*.bin（FLAC の塊）、manifests/train_extra.jsonl（train_real.jsonl と同じ形）、extra_report.json

使い方: python asr/long_clips.py --out OUT --model DIR [--split train] [--limit N]
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import sys
import tarfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import augment, prep_data as pd, textnorm  # noqa: E402

SR = 16000
LONGEST = 11.6      # 切った後の上限（秒）。学習側で前後に余白が付くので、12 秒より少し短く
SHORTEST = 1.5
PAUSES = (0.12, 0.07)  # 切ってよい間（ま）の長さの下限（秒）。長い間で切れないときだけ、短い間も使う
MAX_CER = 0.5       # 認識と正しい文がこれより違う部分は、文と声が合っていないとみて捨てる


def words_of(tokens: list[str], times: list[float]) -> list[tuple[str, float, float]]:
    """音節片とその時刻 → 語ごとの (文字, 始めの片の時刻, 終わりの片の時刻)。空白で始まる片が語の始まり。"""
    out: list[list] = []
    for tok, t in zip(tokens, times):
        if tok.startswith((' ', '▁')) or not out:
            out.append(['', float(t), float(t)])
        out[-1][0] += tok.strip(' ▁')
        out[-1][2] = float(t)
    return [(w, a, b) for w, a, b in out if w]


def pauses(x: np.ndarray, frame: float = 0.01) -> np.ndarray:
    """10 ミリ秒ごとに、静かかどうか。しきい値は、その録音の雑音の大きさと声の大きさの間に置く（雑音のある録音でも間を見つける）。
    ただし、声より 15dB 以上小さくなければ、間とは言わない。"""
    n = int(SR * frame)
    e = np.sqrt(np.mean(x[:len(x) // n * n].reshape(-1, n) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(np.convolve(e, np.ones(3) / 3, mode='same') + 1e-9)
    low, high = np.percentile(db, 5), np.percentile(db, 95)
    return db < min(low + 0.35 * (high - low), high - 15)


def same_places(words: list[str], ref: list[str], near: int = 3) -> list[tuple[int, int]]:
    """認識した文と正しい文で、同じ語の切れ目 [(認識した語の数, 正しい文の語の数)]。切れ目の前後 near 文字（短い語はその語の全部）が
    どちらの文でも同じ所だけ（語の遠い側が少し違っていてもよい）。"""
    h, r, out = ' '.join(words), ' '.join(ref), []
    for i0, j0, n in difflib.SequenceMatcher(None, h, r, autojunk=False).get_matching_blocks():
        for k in range(n):
            if h[i0 + k] == ' ':
                left = min(near, max(len(h[:i0 + k].rsplit(' ', 1)[-1]), len(r[:j0 + k].rsplit(' ', 1)[-1])))
                right = min(near, max(len(h[i0 + k + 1:].split(' ', 1)[0]), len(r[j0 + k + 1:].split(' ', 1)[0])))
                if k >= left and k + right < n:
                    out.append((h[:i0 + k].count(' ') + 1, r[:j0 + k].count(' ') + 1))
    return out


def cut_points(x: np.ndarray, words: list[tuple[str, float, float]], ref: list[str]) -> list[tuple[float, int, int, float]]:
    """切ってよい所 [(時刻, 認識した語の数, 正しい文の語の数, 間の長さ)]。両側が正しい文と同じで、間に無音がある所だけ。"""
    quiet, out = pauses(x), []
    for i, j in same_places([w for w, _, _ in words], ref):
        best, run = (0, 0), 0
        for t in range(int(words[i - 1][2] / 0.01), min(int(words[i][1] / 0.01) + 1, len(quiet))):
            run = run + 1 if quiet[t] else 0
            best = max(best, (run, t + 1))
        out.append(((best[1] - best[0] / 2) * 0.01, i, j, best[0] * 0.01))
    return out


def choose(points: list[tuple[float, int, int, float]], total: float) -> list[tuple[float, int, int, float]] | None:
    """全部の部分が SHORTEST〜LONGEST 秒になる切り方のうち、切る回数がいちばん少なく、いちばん短い間ができるだけ長いもの。"""
    pts = [(0.0, 0, 0, 9.0)] + sorted(points) + [(total, 0, 0, 9.0)]
    best: list = [None] * len(pts)  # (切る回数, −いちばん短い間, 前の番号)
    best[0] = (0, -9.0, -1)
    for j in range(1, len(pts)):
        for i in range(j):
            if best[i] and SHORTEST <= pts[j][0] - pts[i][0] <= LONGEST:
                c = (best[i][0] + 1, max(best[i][1], -min(pts[j][3], 0.5)), i)
                if best[j] is None or c < best[j]:
                    best[j] = c
    if best[-1] is None:
        return None
    path, j = [], best[-1][2]
    while j > 0:
        path.append(pts[j])
        j = best[j][2]
    return path[::-1]


def split(x: np.ndarray, words: list[tuple[str, float, float]], ref: list[str]) -> list[tuple[np.ndarray, str, float]]:
    """1 本の録音 → [(音, 正しい文, 認識との違いの割合)]。安全に切れる所が無ければ空。"""
    points = cut_points(x, words, ref)
    for shortest in PAUSES:
        cuts = choose([p for p in points if p[3] >= shortest], len(x) / SR)
        if cuts is not None:
            break
    else:
        return []
    edges = [(0.0, 0, 0)] + [c[:3] for c in cuts] + [(len(x) / SR, len(words), len(ref))]
    out = []
    for (t0, i0, j0), (t1, i1, j1) in zip(edges, edges[1:]):
        text = ' '.join(ref[j0:j1])
        err, n = textnorm.cer_counts(text, ' '.join(w for w, _, _ in words[i0:i1]))
        out.append((x[int(t0 * SR):int(t1 * SR)], text, err / max(1, n)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', required=True, help='IndicConformer（config.json, vocab.txt, model.int8.onnx）のフォルダ')
    ap.add_argument('--tmp', default='/tmp/asr_extra_src')
    ap.add_argument('--split', default='train', choices=['train', 'dev'], help='dev は手元の確認用（学習には使わない）')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    import onnx_asr
    os.makedirs(a.tmp, exist_ok=True)
    os.makedirs(f'{a.out}/manifests', exist_ok=True)
    asr = onnx_asr.load_model('nemo-conformer-ctc', a.model, quantization='int8').with_timestamps()
    tsv = pd.download(f'{pd.FLEURS}/{a.split}.tsv', f'{a.tmp}/{a.split}.tsv')
    tgz = pd.download(f'{pd.FLEURS}/audio/{a.split}.tar.gz', f'{a.tmp}/{a.split}.tar.gz')
    info = {}
    with open(tsv, encoding='utf-8') as f:
        for p in (line.rstrip('\n').split('\t') for line in f):
            if len(p) >= 3:
                info[p[1]] = (textnorm.normalize(p[2]), p[0])
    sw, rows, t0 = pd.ShardWriter(a.out), [], time.time()
    n = dict(long=0, trimmed=0, cut=0, no_safe_cut=0, too_long=0, bad_part=0)
    src_s = 0.0
    with tarfile.open(tgz) as t:
        for m in t:
            fn = os.path.basename(m.name)
            if not m.isfile() or not info.get(fn, ('',))[0]:
                continue
            x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')
            x = pd.to16k(x, sr)
            if len(x) <= pd.MAX_S * SR:
                continue  # もう学習に入っている
            n['long'] += 1
            src_s += len(x) / SR
            x, (text, sid) = augment.trim_silence(x), info[fn]
            if len(x) > 40 * SR:
                n['too_long'] += 1  # 数本だけ。1 本 4 分の録音もある
                continue
            r = asr.recognize(x, sample_rate=SR)
            words = [(textnorm.normalize(w), s, e) for w, s, e in words_of(r.tokens or [], r.timestamps or [])]
            if len(x) <= LONGEST * SR:
                err, ln = textnorm.cer_counts(text, ' '.join(w for w, _, _ in words))
                parts, kind = [(x, text, err / max(1, ln))], 'trimmed'
            else:
                parts, kind = split(x, words, text.split()), 'cut'
            n[kind if parts else 'no_safe_cut'] += 1
            for i, (y, tx, cer) in enumerate(parts):
                if cer > MAX_CER or not tx:
                    n['bad_part'] += 1
                    continue
                e = sw.add_array(y)
                e.update(dur=round(len(y) / SR, 3), text=tx, src=f'fleurs_{a.split}', sid=sid, trim=True, part=i, cer=round(cer, 3))
                rows.append(e)
            if n['long'] % 100 == 0:
                pd.log(f'{n["long"]} 本を処理 → {len(rows)} 本 / {time.time() - t0:.0f} 秒', n)
            if a.limit and n['long'] >= a.limit:
                break
    with open(f'{a.out}/manifests/train_extra.jsonl', 'w', encoding='utf-8') as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'source_hours': round(src_s / 3600, 2), 'clips': len(rows), **n,
           'hours': round(sum(e['dur'] for e in rows) / 3600, 2), 'sentences': len({e['sid'] for e in rows}),
           'median_s': round(float(np.median([e['dur'] for e in rows])), 1) if rows else 0,
           'cer_mean': round(float(np.mean([e['cer'] for e in rows])), 3) if rows else 1.0}
    json.dump(rep, open(f'{a.out}/extra_report.json', 'w'), ensure_ascii=False)
    pd.log('できあがり', json.dumps(rep, ensure_ascii=False))
    if not rows:
        raise SystemExit('1 本も作れませんでした')


if __name__ == '__main__':
    main()
