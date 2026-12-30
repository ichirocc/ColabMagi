"""公開されている、人の書き起こしつきのネパール語の声が、学習の正解文に使えるかを測る。文は出さない。数字だけ。

  python -m asr.open_ne hear --set lecture --shard 0/2 --out x.json   PER 本を均等に選び、いまのモデルの答えとの食い違いを測る
  python -m asr.open_ne report x.json ...

なぜ: 学習に使える、人が書き起こした自由な話し声が無かった。持ち主が 12-27 に、非営利の条件の声も使うと決めた（できたモデルは公開しない）。
  parliament  国会の声（WorldSpeech の ne_np。disco-eth、CC BY-NC 4.0、arXiv 2605.09167）。12-27 に測った: 58.0 時間のうち 12 秒までは 1.1 時間、
              人の文といまのモデルの語の食い違いは 59%。記録の文は言い直しを整えたものなので、合う所だけを切り出す（asr/human_data.py）
  lecture     講義の声（saileshbro/nepali-cs-asr。YouTube の理工系の講義、CC BY-NC 4.0）。1 本 3〜14 秒で、英語の語をネパール文字にした文も付いている
モデルの答えとの食い違いには、モデルの間違いも入る（会話の録音では、正しい文との食い違いが 24%）。音も文も配らない。
申し込みが要る形なら、そこで止まる（回り道はしない）。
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
SET, CONFIG = 'disco-eth/WorldSpeech', 'ne_np'   # human_data.py も使う
SETS = {      # 名前: (置き場, ファイル名に含まれる字, 正解文の列, 元の記録の列, 長さの列)
    'parliament': (SET, CONFIG, 'human_transcript', 'source_url', 'duration'),
    'lecture': ('saileshbro/nepali-cs-asr', '', 'transcription_devanagari', 'video_id', 'duration_s'),
}
PER = 100                                        # 1 つの機械が聞く数
LIMIT = 20                                       # モデルに聞かせる長さ（これより長い声は、モデルが受け取れないことがある）
LONGEST = 11.6                                   # 学習に使える長さ（talk_data.py と同じ）
EDGES = (0, .1, .2, .3, .5, 1e9)


def files(repo: str = SET, part: str = CONFIG) -> list[str]:
    info = json.loads(curl(f'{HUB}/api/datasets/{repo}'))
    if info.get('gated') or info.get('private'):
        raise SystemExit(f'{repo}: 申し込みが要るので、使いません')
    seen, todo = [], ['']
    while todo:
        for x in json.loads(curl(f'{HUB}/api/datasets/{repo}/tree/main/{todo.pop()}')):
            if x['type'] == 'directory' and (part in x['path'] or '/' not in x['path']):
                todo.append(x['path'])
            elif x['path'].endswith('.parquet') and part in x['path']:
                seen.append(x['path'])
    return sorted(seen)


def hear(name: str, shard: int, of: int, out: str) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    from asr.ja_compare import Parakeet
    repo, part, text, src, dur = SETS[name]
    names = [n for n in files(repo, part) if 'augment' not in n]
    print(repo, 'ファイル', len(names), names[:3])
    if not names:
        raise SystemExit('ファイルが見つかりません')
    m, res, rows = Parakeet('ne_model', MODEL), [], []
    mine = names[shard::of]
    for n in mine:
        subprocess.run(['curl', '-fsSL', '--retry', '5', '-o', 'x.parquet', f'{HUB}/datasets/{repo}/resolve/main/{n}'], check=True)
        t = pq.ParquetFile('x.parquet')
        meta = t.read(columns=[text, src, dur]).to_pylist()
        rows += [{'dur': r[dur], 'src': r[src], 'words': len((r[text] or '').split()), 'split': n.rsplit('/', 1)[-1].split('-')[0]} for r in meta]
        fit = [i for i, r in enumerate(meta) if r[dur] <= LIMIT]
        want = set(fit[i] for i in np.linspace(0, len(fit) - 1, min(len(fit), PER // len(mine) + 1)).astype(int)) if fit else set()
        at = 0
        for b in t.iter_batches(batch_size=64, columns=['audio', text, src, dur]):
            for r in (r for i, r in enumerate(b.to_pylist(), at) if i in want):
                x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
                g = math.gcd(sr, SR)
                x = resample_poly(x.mean(axis=1), SR // g, sr // g).astype(np.float32)
                hyp = m.text(i for i, _ in m.decode(m.encode(m.mel(np.concatenate([x, np.zeros(SR // 2, np.float32)])))))
                ref, got = (textnorm.label(textnorm.normalize(s or '')).split() for s in (r[text], hyp))
                if ref:
                    res.append({'dur': r[dur], 'src': r[src], 'words': len(ref), 'err': distance(ref, got), 'got': len(got)})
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
    print('組ごとの時間', {k: round(hours([r for r in rows if r['split'] == k]), 1) for k in sorted({r['split'] for r in rows})})
    d, big = np.array([r['dur'] for r in rows]), collections.Counter()
    print('長さ（秒）10・50・90% 点', np.percentile(d, [10, 50, 90]).round(1))
    for r in rows:
        big[r['src']] += r['dur']
    print(f'長い記録 10 本が占める割合 {sum(v for _, v in big.most_common(10)) / d.sum():.0%}')
    print(f'聞いた {len(heard)} 本: 人の文といまのモデルの語の食い違い {rate(heard, "err")}、何も書かなかった {sum(not r["got"] for r in heard)} 本')
    for lo, hi in zip(EDGES, EDGES[1:]):
        rs = [r for r in heard if lo <= r['err'] / r['words'] < hi]
        print(f'  食い違い {lo:.0%} から{"" if hi > 1 else f" {hi:.0%}"}: {len(rs)} 本、{hours(rs) / max(1e-9, hours(heard)):.0%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['hear', 'report'])
    ap.add_argument('files', nargs='*')
    ap.add_argument('--set', default='lecture', choices=SETS)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.what == 'report':
        report(a.files)
    else:
        hear(a.set, *map(int, a.shard.split('/')), a.out)
