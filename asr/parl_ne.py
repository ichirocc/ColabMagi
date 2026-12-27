"""ネパールの国会の声と人の書き起こし（WorldSpeech の ne_np）が、学習の正解文に使えるかを測る。文は出さない。数字だけ。

  python -m asr.parl_ne hear --shard 0/4 --out x.json   PER 本を均等に選び、いまのモデルの答えとの食い違いを測る
  python -m asr.parl_ne report x.json ...

なぜ: 学習に使える、人が書き起こした自由な話し声が無かった。持ち主が 12-27 に、非営利の条件の声も使うと決めた（できたモデルは公開しない）。
国会の記録は、言いよどみを消したり言い直したりした文のことがあるので、声と合う割合を先に見る。学習は 12 秒までなので、長さも数える。
音声: WorldSpeech（disco-eth、CC BY-NC 4.0、arXiv 2605.09167）。音も文も配らない。ログインが要る形なら、そこで止まる（回り道はしない）。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import subprocess

import numpy as np

from asr import textnorm
from asr.ne_real import distance
from asr.web_ne import MODEL, SR, curl

HUB = 'https://huggingface.co'
SET, CONFIG = 'disco-eth/WorldSpeech', 'ne_np'
PER = 150                                        # 1 つの機械が聞く数
LIMIT = 20                                       # モデルに聞かせる長さ（これより長い声は、モデルが受け取れないことがある）
LONGEST = 11.6                                   # 学習に使える長さ（talk_data.py と同じ）
EDGES = (0, .1, .2, .3, .5, 1e9)


def files() -> list[str]:
    seen, todo = [], ['']
    while todo:
        for x in json.loads(curl(f'{HUB}/api/datasets/{SET}/tree/main/{todo.pop()}')):
            if x['type'] == 'directory' and (CONFIG in x['path'] or '/' not in x['path']):
                todo.append(x['path'])
            elif x['path'].endswith('.parquet') and CONFIG in x['path']:
                seen.append(x['path'])
    return sorted(seen)


def hear(shard: int, of: int, out: str) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    from asr.ja_compare import Parakeet
    names = files()
    print('ファイル', len(names), names[:3])
    if not names:
        raise SystemExit('ne_np のファイルが見つかりません')
    m, res, rows = Parakeet('ne_model', MODEL), [], []
    mine = names[shard::of]
    for n in mine:
        subprocess.run(['curl', '-fsSL', '--retry', '5', '-o', 'x.parquet', f'{HUB}/datasets/{SET}/resolve/main/{n}'], check=True)
        t = pq.ParquetFile('x.parquet')
        meta = t.read(columns=['duration', 'cer', 'snr', 'source_url', 'human_transcript']).to_pylist()
        rows += [{'file': n, 'dur': r['duration'], 'cer': r['cer'], 'snr': r['snr'], 'src': r['source_url'], 'words': len((r['human_transcript'] or '').split())} for r in meta]
        fit = [i for i, r in enumerate(meta) if r['duration'] <= LIMIT]
        want = set(fit[i] for i in np.linspace(0, len(fit) - 1, min(len(fit), PER // len(mine) + 1)).astype(int)) if fit else set()
        at = 0
        for b in t.iter_batches(batch_size=64, columns=['audio', 'human_transcript', 'asr_transcript', 'duration', 'cer']):
            for r in (r for i, r in enumerate(b.to_pylist(), at) if i in want):
                x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
                g = math.gcd(sr, SR)
                x = resample_poly(x.mean(axis=1), SR // g, sr // g).astype(np.float32)
                hyp = m.text(i for i, _ in m.decode(m.encode(m.mel(np.concatenate([x, np.zeros(SR // 2, np.float32)])))))
                ref, got, other = (textnorm.label(textnorm.normalize(s or '')).split() for s in (r['human_transcript'], hyp, r['asr_transcript']))
                if ref:
                    res.append({'dur': r['duration'], 'cer': r['cer'], 'words': len(ref), 'err': distance(ref, got), 'other': distance(ref, other), 'between': distance(other, got),
                                'got': len(got), 'theirs': len(other)})
            at += b.num_rows
    json.dump({'rows': rows, 'heard': res}, open(out, 'w'))
    print(len(rows), '本のうち、聞いた', len(res), '本')


def rate(rs: list[dict], k: str, n: str = 'words') -> str:
    return f'{sum(r[k] for r in rs) / max(1, sum(r[n] for r in rs)):.1%}'


def report(names: list[str]) -> None:
    data = [json.load(open(f)) for f in names]
    rows, heard = ([r for d in data for r in d[k]] for k in ('rows', 'heard'))
    hours = lambda rs: sum(r['dur'] for r in rs) / 3600
    print(f'全部で {len(rows)} 本、{hours(rows):.1f} 時間、元の記録 {len({r["src"] for r in rows})} 本。{LONGEST} 秒まで {hours([r for r in rows if r["dur"] <= LONGEST]):.1f} 時間')
    d = np.array([r['dur'] for r in rows])
    print('長さ（秒）10・50・90% 点', np.percentile(d, [10, 50, 90]).round(1), ' 雑音との差（dB）', np.percentile([r['snr'] for r in rows if r['snr'] is not None], [10, 50, 90]).round(1))
    big = collections.Counter()
    for r in rows:
        big[r['src']] += r['dur']
    print(f'長い記録 10 本が占める割合 {sum(v for _, v in big.most_common(10)) / d.sum():.0%}')
    print(f'聞いた {len(heard)} 本: 人の文といまのモデルの食い違い {rate(heard, "err")}、人の文と配布元のモデル {rate(heard, "other")}')
    for lo, hi in zip(EDGES, EDGES[1:]):
        rs = [r for r in heard if lo <= r['err'] / r['words'] < hi]
        print(f'  食い違い {lo:.0%} から{"" if hi > 1 else f" {hi:.0%}"}: {len(rs)} 本、{hours(rs) / max(1e-9, hours(heard)):.0%}')
    for lo, hi in ((0, .05), (.05, .1), (.1, .15), (.15, .3)):
        all_, rs = [r for r in rows if lo <= r['cer'] < hi], [r for r in heard if lo <= r['cer'] < hi]
        print(f'  配布元の字の食い違い {lo:.0%} から {hi:.0%}: {hours(all_):.1f} 時間、いまのモデルとの語の食い違い {rate(rs, "err") if rs else "なし"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['hear', 'report'])
    ap.add_argument('files', nargs='*')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.what == 'report':
        report(a.files)
    else:
        hear(*map(int, a.shard.split('/')), a.out)
