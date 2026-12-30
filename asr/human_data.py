"""人が書き起こした、公開のネパール語の声から、学習データを作る。Kaggle の CPU ノートブック（magi-asr-ne-human）で動かす。GPU 枠は使わない。

  python -m asr.human_data make OUT --set lecture --model DIR [--shard 0/4] [--limit N] [--minutes M]     学習データ（1 つの分担。M 分たったら、そこまでで終える）
  python -m asr.human_data join OUT --talk 話し声のデータ 分担 ...                             分担と、多数決の話し声（vote_data.py）を 1 つにする

なぜ: ふだんの会話の正解文は、モデルが書いたもの（語の約 2 割が誤り）しか無く、これまでの学習は、会話が良くなると介護の言葉が減って不合格だった。
持ち主が 12-27 に、非営利の条件の声も使うと決めた（できたモデルは公開しない）。測った結果（open_ne.py、12-27）と、使い方:
  lecture     講義の声。12 秒までの 1 本は、まるごと使う。公開のモデルの答えと語が WHOLE より多く違うものは、文と声が合っていないとみて捨てる。
              もっと長いものは、下の国会の声と同じように切り出す。英語の語は、ネパール文字にした文のほうを使う（アプリのモデルは英字を書けない）
  parliament  国会の声。1 本 15〜30 秒で、記録の文は言い直しを整えたり、前後がずれたりしている（いまのモデルの答えとの語の食い違い 59%）。公開の
              IndicConformer が書いた文と、人の文が同じ語になる間（ま）だけを切れ目にし（long_clips.cut_points）、その間の食い違いが FAR までの所だけを残す。
              試しでは 4.8 時間から 0.83 時間（17%）が残った。配布元の字の食い違いが MAX_CER より大きいものは、残りにくいので、始めから聞かない
  voices      ふだんの話と会話（IndicVoices、AI4Bharat、CC BY 4.0、話し言葉のまま書き起こした verbatim の列）。申し込みの要る配布元なので、持ち主が自分で受け取って
              非公開の置き場（magi-asr-ne-voices）に入れたファイルだけを読む。ここから取りには行かない。12 秒までの 1 本はまるごと、長いものは切り出す
残した所の正解文は、人の文にする。配布元の組分けの train だけを使う。
音も文も配らない（講義と国会は CC BY-NC 4.0。非公開のノートブックの出力に置くだけ）。記録に出すのは数字だけ。

出力: 話し声のデータ（talk_data.py）と同じ形。src は 'talk'、video は元の記録、set は声の種類。
"""
from __future__ import annotations

import argparse
import bisect
import collections
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np

from asr import augment, prep_data as pd, textnorm
from asr.long_clips import LONGEST, SHORTEST, cut_points, words_of
from asr.ne_real import distance
from asr.open_ne import HUB, SETS, files

PAUSE = 0.07       # 切ってよい間（ま）の長さの下限（秒）
FAR = 0.3          # 残す所の、語の食い違いの上限
WHOLE = 0.6        # 講義の声をまるごと使うときの上限（英語の多い声では、公開のモデルの間違いが多い）
PLACED = {'voices': ('/kaggle/input/**/train-*-of-*.parquet', 'audio_filepath', 'verbatim', 'speaker_id')}     # 持ち主が置いたファイル: (場所, 音の列, 正解文の列, 話す人の列)
MAX_CER = 0.2      # 国会の声の、配布元の字の食い違いの上限
MARKED = re.compile(r'[\[\]<>{}()]')     # 書き起こしの印（笑い声、聞き取れない所）
HELD = 5           # 元の記録 256 本に 5 本の割合で、学習に使わず、確かめるために残す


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


def placed(name: str, shard: int, of: int):
    """持ち主が置いたファイルから、(音, 人の文, 話す人) を順に。笑い声などの印が付いた文は使わない。"""
    import pyarrow.parquet as pq
    import soundfile as sf
    where, audio, text, who = PLACED[name]
    n = 0
    for path in sorted(glob.glob(where, recursive=True)):
        for b in pq.ParquetFile(path).iter_batches(batch_size=32, columns=[audio, text, who]):
            for r in b.to_pylist():
                n += 1
                if n % of == shard and r[text] and not MARKED.search(r[text]):
                    x, sr = sf.read(io.BytesIO(r[audio]['bytes']), dtype='float32', always_2d=True)
                    yield augment.trim_silence(pd.to16k(x.mean(axis=1), sr)), r[text], r[who] or ''


def clips(name: str, shard: int, of: int):
    """(音, 人の文, 元の記録) を順に。"""
    if name in PLACED:
        yield from placed(name, shard, of)
        return
    import pyarrow.parquet as pq
    import soundfile as sf
    repo, part, text, src, _ = SETS[name]
    raw = f'/tmp/human_{name}_{shard}.parquet'
    for n in [n for n in files(repo, part) if 'augment' not in n and n.rsplit('/', 1)[-1].startswith('train')][shard::of]:
        subprocess.run(['curl', '-fsSL', '--retry', '5', '-o', raw, f'{HUB}/datasets/{repo}/resolve/main/{n}'], check=True)
        more = ['cer'] if name == 'parliament' else []
        for b in pq.ParquetFile(raw).iter_batches(batch_size=32, columns=['audio', text, src, *more]):
            for r in b.to_pylist():
                if r[text] and (r.get('cer') or 0) <= MAX_CER:
                    x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
                    yield augment.trim_silence(pd.to16k(x.mean(axis=1), sr)), r[text], r[src] or ''
    os.remove(raw)


def make(out: str, name: str, model: str, shard: int, of: int, limit: int, minutes: float = 0) -> None:
    import onnx_asr
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = max(1, (os.cpu_count() or 4) // of)
    asr = onnx_asr.load_model('nemo-conformer-ctc', model, quantization='int8', sess_options=opt).with_timestamps()
    letters = {c for line in open(f'{model}/vocab.txt', encoding='utf-8') for c in line.rsplit(' ', 1)[0]} | {' '}
    os.makedirs(f'{out}/manifests', exist_ok=True)
    sw, rows, why = pd.ShardWriter(out), {'train': [], 'eval': []}, collections.Counter()
    t0, seen, n = time.time(), 0.0, 0
    for x, text, src in clips(name, shard, of):
        n, seen = n + 1, seen + len(x) / pd.SR
        ref = textnorm.label(textnorm.normalize(text)).split()
        r = asr.recognize(x, sample_rate=pd.SR)
        words = [(v, a, b) for w, a, b in words_of(r.tokens or [], r.timestamps or []) for v in textnorm.label(textnorm.normalize(w)).split()]
        if not ref or not words:
            got, why['文なし'] = [], why['文なし'] + 1
        elif name in ('lecture', *PLACED) and len(x) <= LONGEST * pd.SR:
            far = distance(ref, [w for w, _, _ in words]) / len(ref)
            got = [(x, ' '.join(ref), far)] if far <= WHOLE else []
        else:
            got = [(augment.trim_silence(y), t, e) for y, t, e in parts(x, words, ref)]
        why['残した' if got else '残らない'] += 1
        key = hashlib.md5(src.encode())
        for y, said, err in got:
            if set(said) - letters:
                why['書けない文字'] += 1
                continue
            rows['eval' if key.digest()[0] < HELD else 'train'].append(sw.add_array(y) | {
                'dur': round(len(y) / pd.SR, 3), 'text': said, 'src': 'talk', 'set': name, 'video': key.hexdigest()[:8], 'trim': False, 'piece': False, 'err': round(err, 3)})
        if n % 200 == 0:
            print(f'{name} {shard}: {n} 本 {seen / 3600:.1f} 時間を {time.time() - t0:.0f} 秒で', dict(why), flush=True)
        if n == limit or minutes and time.time() - t0 > 60 * minutes:
            break
    sw.close()
    for k, v in rows.items():
        pd.write_jsonl(f'{out}/manifests/{k}_talk.jsonl', v)
    json.dump({'set': name, 'heard': n, 'heard_h': round(seen / 3600, 2), 'why': dict(why), 'minutes': round((time.time() - t0) / 60, 1)}, open(f'{out}/part.json', 'w'), ensure_ascii=False)


def join(out: str, talk: str, made: list[str]) -> dict:
    """分担と、多数決の話し声を 1 つにする。塊の名前の前に番号を付けて、重ならないようにする。"""
    rows, sets = {'train': [], 'eval': []}, collections.Counter()
    for d in ('shards', 'manifests'):
        os.makedirs(f'{out}/{d}', exist_ok=True)
    for i, src in enumerate([talk, *made] if talk else made):
        for f in os.listdir(f'{src}/shards'):
            (shutil.copy if src == talk else shutil.move)(f'{src}/shards/{f}', f'{out}/shards/h{i}_{f}')
        for k, v in rows.items():
            with open(f'{src}/manifests/{k}_talk.jsonl', encoding='utf-8') as f:
                for e in map(json.loads, f):
                    v.append(e | {'shard': f'h{i}_{e["shard"]}', 'set': e.get('set', 'vote')})
    for k, v in rows.items():
        pd.write_jsonl(f'{out}/manifests/{k}_talk.jsonl', v)
    for e in rows['train']:
        sets[e['set']] += e['dur'] / 3600
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'train': len(rows['train']), 'eval': len(rows['eval']), 'pieces': sum(e['piece'] for e in rows['train']),
           'hours': round(sum(sets.values()), 2), 'sets': {k: round(v, 2) for k, v in sets.items()}, 'videos': len({e['video'] for e in rows['train']}),
           'parts': [json.load(open(f'{d}/part.json')) for d in made]}
    json.dump(rep, open(f'{out}/talk_report.json', 'w'), ensure_ascii=False)
    print('人の書き起こしを足した話し声:', json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['make', 'join'])
    ap.add_argument('out')
    ap.add_argument('parts', nargs='*')
    ap.add_argument('--set', choices=[*SETS, *PLACED])
    ap.add_argument('--model')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=0)
    ap.add_argument('--talk', default='')
    a = ap.parse_args()
    if a.what == 'join':
        join(a.out, a.talk, a.parts)
    else:
        make(a.out, a.set, a.model, *map(int, a.shard.split('/')), a.limit, a.minutes)
