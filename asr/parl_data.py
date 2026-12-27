"""ネパールの国会の声（WorldSpeech の ne_np。人の書き起こし）から、声と文が合う所だけを 12 秒までに切り出して、学習データにする。

  python -m asr.parl_data OUT --model DIR [--shard 0/8] [--per-file 40] [--count]     --count: 切り出せる長さを数えるだけ（音は書かない）
  python -m asr.parl_data total x.json ...                                              数えたものを合わせる

なぜ: 58 時間のうち、12 秒までの声は 1.1 時間しか無く、記録の文は、言い直しを整えたり、前後がずれたりしている（いまのモデルの答えとの語の食い違いは
59%。asr/open_ne.py、12-27）。そこで、公開の IndicConformer が書いた文と、人の文が同じ語になる間（ま）だけを切れ目にし（long_clips.cut_points）、
その間の文の食い違いが小さい所だけを残す。残した所の正解文は、人の文にする。残せる長さがいちばん長くなるように選ぶ。
音も文も配らない（CC BY-NC 4.0。非公開のノートブックの出力に置くだけ）。記録に出すのは数字だけ。

出力: 話し声のデータ（talk_data.py）と同じ形。src は 'talk'、video は元の記録。
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import os
import subprocess
import time

import numpy as np

from asr import augment, prep_data as pd, textnorm
from asr.long_clips import LONGEST, SHORTEST, cut_points, words_of
from asr.ne_real import distance
from asr.open_ne import HUB, SET, files

PAUSE = 0.07       # 切ってよい間（ま）の長さの下限（秒）
FAR = 0.3          # 残す所の、語の食い違いの上限（会話の録音で、モデルの多数決の正解文に残る誤り 19% より、人の文のほうが正しいとみなせる線）
STEPS = (0.0, 0.1, 0.2, 0.3)
HELD = 16          # 元の記録 256 本に 16 本の割合で、学習に使わず、確かめるために残す


def best(points: list[tuple[float, int, int]], heard: list[str], ref: list[str], far: float = FAR) -> list[tuple[int, int, float]]:
    """切れ目の番号の組 [(始め, 終わり, 食い違い)]。重ならず、残る長さの合計がいちばん長いもの。points は時刻の順。"""
    ts, top = [p[0] for p in points], [(0.0, None)] * len(points)       # top[j] = 切れ目 j までで残せる長さと、その最後の部分
    for j in range(1, len(points)):
        top[j] = (top[j - 1][0], None)
        for i in range(bisect.bisect_left(ts, ts[j] - LONGEST), j):
            sec, (_, a0, b0), (_, a1, b1) = ts[j] - ts[i], points[i], points[j]
            if sec < SHORTEST or b1 <= b0 or top[i][0] + sec <= top[j][0]:
                continue
            err = distance(ref[b0:b1], heard[a0:a1]) / (b1 - b0)
            if err <= far:
                top[j] = (top[i][0] + sec, (i, j, err))
    out, j = [], len(points) - 1
    while j > 0:
        if top[j][1]:
            out.append(top[j][1])
            j = top[j][1][0]
        else:
            j -= 1
    return out[::-1]


def parts(x: np.ndarray, words: list[tuple[str, float, float]], ref: list[str]) -> list[tuple[np.ndarray, str, float]]:
    """1 本の録音 → [(音, 人の文, 食い違い)]。録音の端は、端の語が同じときだけ切れ目に使う。"""
    if not words or not ref:
        return []
    heard = [w for w, _, _ in words]
    pts = [(t, i, j) for t, i, j, quiet in cut_points(x, words, ref) if quiet >= PAUSE]
    if heard[0] == ref[0]:
        pts.append((0.0, 0, 0))
    if heard[-1] == ref[-1]:
        pts.append((len(x) / pd.SR, len(heard), len(ref)))
    pts.sort()
    return [(x[int(pts[i][0] * pd.SR):int(pts[j][0] * pd.SR)], ' '.join(ref[pts[i][2]:pts[j][2]]), e) for i, j, e in best(pts, heard, ref)]


def clips(shard: int, of: int, per_file: int):
    """(音, 人の文, 元の記録) を順に。"""
    import pyarrow.parquet as pq
    import soundfile as sf
    for n in files()[shard::of]:
        subprocess.run(['curl', '-fsSL', '--retry', '5', '-o', '/tmp/parl.parquet', f'{HUB}/datasets/{SET}/resolve/main/{n}'], check=True)
        t, at = pq.ParquetFile('/tmp/parl.parquet'), 0
        want = set(np.linspace(0, t.metadata.num_rows - 1, min(per_file or t.metadata.num_rows, t.metadata.num_rows)).astype(int).tolist())
        for b in t.iter_batches(batch_size=32, columns=['audio', 'human_transcript', 'source_url']):
            for r in (r for i, r in enumerate(b.to_pylist(), at) if i in want):
                x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
                yield pd.to16k(x.mean(axis=1), sr), r['human_transcript'] or '', r['source_url'] or ''
            at += b.num_rows


def build(out: str, model: str, shard: int, of: int, per_file: int, count: bool) -> dict:
    import onnx_asr
    asr = onnx_asr.load_model('nemo-conformer-ctc', model, quantization='int8').with_timestamps()
    os.makedirs(f'{out}/manifests', exist_ok=True)
    sw = None if count else pd.ShardWriter(out)
    rows, t0, seen, n = {'train': [], 'eval': []}, time.time(), 0.0, 0
    for x, text, src in clips(shard, of, per_file):
        n, seen = n + 1, seen + len(x) / pd.SR
        r = asr.recognize(x, sample_rate=pd.SR)
        words = [(v, a, b) for w, a, b in words_of(r.tokens or [], r.timestamps or []) for v in textnorm.label(textnorm.normalize(w)).split()]
        key = hashlib.md5(src.encode())
        for y, said, err in parts(x, words, textnorm.label(textnorm.normalize(text)).split()):
            y = augment.trim_silence(y)
            e = {} if count else sw.add_array(y)
            rows['eval' if key.digest()[0] < HELD else 'train'].append(e | {'dur': round(len(y) / pd.SR, 3), 'text': said, 'src': 'talk', 'video': key.hexdigest()[:8], 'trim': False,
                                                                           'piece': False, 'err': round(err, 3)})
        if n % 100 == 0:
            print(f'{n} 本 {time.time() - t0:.0f} 秒、残した所 {sum(map(len, rows.values()))} 本', flush=True)
    if sw:
        sw.close()
        for k, v in rows.items():
            pd.write_jsonl(f'{out}/manifests/{k}_talk.jsonl', v)
    every = rows['train'] + rows['eval']
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'heard': n, 'heard_h': seen / 3600, 'train': len(rows['train']), 'eval': len(rows['eval']), 'pieces': 0,
           'hours': sum(e['dur'] for e in every) / 3600, 'videos': len({e['video'] for e in every}), 'words': sum(len(e['text'].split()) for e in every),
           'err_words': sum(e['err'] * len(e['text'].split()) for e in every), 'by_far': {str(f): sum(e['dur'] for e in every if e['err'] <= f) / 3600 for f in STEPS},
           'minutes': (time.time() - t0) / 60}
    json.dump(rep, open(f'{out}/talk_report.json', 'w'), ensure_ascii=False)
    print('国会の声:', json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


def total(names: list[str]) -> None:
    reps = [json.load(open(f)) for f in names]
    s = lambda k: sum(r[k] for r in reps)
    print(f'聞いた {s("heard")} 本 {s("heard_h"):.1f} 時間 → 残した所 {s("train") + s("eval")} 本 {s("hours"):.2f} 時間（{s("hours") / s("heard_h"):.0%}）、語の食い違い {s("err_words") / max(1, s("words")):.1%}')
    for f in map(str, STEPS):
        print(f'  食い違い {float(f):.0%} まで: {sum(r["by_far"][f] for r in reps) / s("heard_h"):.0%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', help='出力の置き場、または total')
    ap.add_argument('files', nargs='*')
    ap.add_argument('--model', default='')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--per-file', type=int, default=0)
    ap.add_argument('--count', action='store_true')
    a = ap.parse_args()
    if a.out == 'total':
        total(a.files)
    else:
        build(a.out, a.model, *map(int, a.shard.split('/')), a.per_file, a.count)
