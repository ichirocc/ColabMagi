"""web のネパール語の動画と人の字幕（YODAS2 の ne000）が、会話の学習の正解文に使えるかを測る。文は出さない。数字だけ。

  python -m asr.web_ne count                                    字幕だけを数える（音は取らない）
  python -m asr.web_ne hear --shard 0/4 --out x.json   字幕と、アプリのモデルの答えの食い違いを測る
  python -m asr.web_ne report x.json ...

なぜ: ふだんの会話の学習の正解文は、モデルが書いたもの（語の約 2 割が誤り）しか無く、12-27 の学習は不合格だった。人が付けた字幕なら、その誤りが無い。
ただし字幕は、別の言葉への訳、要約、時刻のずれ、歌のことがある。モデルの答えと近い字幕（NEAR 以内）は、声と合っているとみなせる。
モデルの答えだけで選ぶと、モデルが間違える声ほど捨てるので、動画ごとの食い違いの真ん中の値で、動画をまるごと選ぶ形も数える。
音声: CC BY で公開された YouTube の動画（YODAS2、CC BY 3.0）。音も文も配らない。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import re
import statistics
import subprocess
import tarfile

import numpy as np

from asr import textnorm
from asr.ne_real import distance

SET = 'yodas2'
BASE, API = (f'https://huggingface.co/{a}datasets/espnet/{SET}/{b}/main/data/ne000{c}' for a, b, c in (('', 'resolve', ''), ('api/', 'tree', '/text')))
MODEL = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ne-v2/Parakeet_ne_v2.zip'      # いまアプリに入っているモデル
SR, PER, NEAR, VIDEO = 16000, 12, 0.3, 0.45      # 1 本の動画から測る数、1 文として合う線、動画として合う線（語の食い違い）


def curl(url: str) -> bytes:
    return subprocess.run(['curl', '-fsSL', '--retry', '5', '--retry-all-errors', url], capture_output=True, check=True).stdout


def names() -> list[str]:
    return sorted(x['path'].rsplit('/', 1)[1][:-5] for x in json.loads(curl(API)))


def times(key: str) -> tuple[float, float] | None:
    """「動画-番号-始め-終わり」（1/100 秒）。"""
    m = re.search(r'-(\d+)-(\d+)$', key)
    return (int(m[1]) / 100, int(m[2]) / 100) if m else None


def reason(text: str, sec: float) -> str:
    """使えない理由。空なら使える: 1〜15 秒、ほとんどがデーバナーガリー、注釈でない、話す速さ。"""
    letters = re.findall(r'[^\W\d_]', text)
    if not letters:
        return '文字なし'
    if sum('\u0900' <= c <= '\u097f' for c in letters) < 0.8 * len(letters):
        return '別の文字'
    if re.search(r'[\[\]()♪【】<>]', text):
        return '注釈や歌'
    if not 1 <= sec <= 15:
        return '長さ'
    return '' if 0.7 <= len(text.split()) / sec <= 5 else '速さ'


def count() -> None:
    why, videos, short, seen, odd = collections.Counter(), collections.Counter(), 0, 0, 0
    print('data の下', [(x['path'], x['type']) for x in json.loads(curl(API.rsplit('/', 1)[0]))])
    for n in names():
        rows = json.loads(curl(f'{BASE}/text/{n}.json'))
        seen += len(rows)
        for r in rows:
            for k, v in r['text'].items():
                if not (t := times(k)):
                    odd += 1
                    continue
                w = reason(v.strip(), t[1] - t[0])
                why[w or '使える'] += t[1] - t[0]
                if not w:
                    videos[r['audio_id']] += t[1] - t[0]
                    short += len(v.split()) <= 3
    print('塊', len(names()), '字幕のある動画', seen, '使える字幕のある動画', len(videos), '時刻の読めない字幕', odd)
    print('音の長さ', sum(float(x.split()[-1]) for n in names() for x in curl(f'{BASE}/duration/{n}.txt').decode().splitlines() if x.strip()) / 3600, '時間')
    for k, v in why.most_common():
        print(f'{k}: {v / 3600:.1f} 時間')
    top = [v for _, v in videos.most_common()]
    print(f'使える分の中で、長い動画 10 本が占める割合 {sum(top[:10]) / max(1, sum(top)):.0%}、3 語までの文 {short} 本')


def fetch(shard: int, of: int):
    """(音, 文, 動画, 使える秒) を順に。動画ごとに PER 本まで、始めから終わりまで均等に。"""
    import soundfile as sf
    from scipy.signal import resample_poly
    for n in names()[shard::of]:
        rows = {}
        for r in json.loads(curl(f'{BASE}/text/{n}.json')):
            got = [(*t, v.strip()) for k, v in sorted(r['text'].items()) if (t := times(k)) and not reason(v.strip(), t[1] - t[0])]
            if got:
                step = max(1, len(got) // PER)
                rows[r['audio_id']] = (got[step // 2::step][:PER], sum(b - a for a, b, _ in got))
        p = subprocess.Popen(['curl', '-fsSL', '--retry', '5', f'{BASE}/audio/{n}.tar.gz'], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode='r|gz') as t:
            for m in t:
                v = m.name.rsplit('/', 1)[-1].rsplit('.', 1)[0]
                if not m.isfile() or v not in rows:
                    continue
                with sf.SoundFile(io.BytesIO(t.extractfile(m).read())) as f:
                    g = math.gcd(f.samplerate, SR)
                    for a, b, text in rows[v][0]:
                        if b * f.samplerate > f.frames:
                            continue
                        f.seek(int(a * f.samplerate))
                        x = f.read(int((b - a) * f.samplerate), dtype='float32', always_2d=True).mean(axis=1)
                        yield resample_poly(x, SR // g, f.samplerate // g).astype(np.float32), text, v, rows[v][1]
        p.wait()


def hear(shard: int, of: int, out: str) -> None:
    from asr.ja_compare import Parakeet
    m, res = Parakeet('ne_model', MODEL), []
    for x, text, video, sec in fetch(shard, of):
        hyp = m.text(i for i, _ in m.decode(m.encode(m.mel(np.concatenate([x, np.zeros(SR // 2, np.float32)])))))
        a, b = (textnorm.label(textnorm.normalize(s)).split() for s in (text, hyp))
        if a:
            res.append({'video': video, 'hours': sec / 3600, 'dur': len(x) / SR, 'words': len(a), 'err': distance(a, b), 'empty': not b})
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def report(files: list[str]) -> None:
    rows = [r for f in files for r in json.load(open(f))]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['video']].append(r)
    far = {v: statistics.median(r['err'] / r['words'] for r in rs) for v, rs in by.items()}
    print(f'測った字幕 {len(rows)} 本、動画 {len(by)} 本、何も書かなかった {sum(r["empty"] for r in rows)} 本')
    for lo, hi in ((0, .15), (.15, .3), (.3, .45), (.45, .7), (.7, 1e9)):
        vs = [v for v in by if lo <= far[v] < hi]
        print(f'食い違いの真ん中の値 {lo:.0%} から {"" if hi > 1 else f"{hi:.0%}"}: 動画 {len(vs)} 本、使える字幕 {sum(by[v][0]["hours"] for v in vs):.1f} 時間')
    ok = [r for v in by if far[v] < VIDEO for r in by[v]]
    if ok:
        print(f'{VIDEO:.0%} より近い動画の字幕 {len(ok)} 本: 語の食い違い {sum(r["err"] for r in ok) / sum(r["words"] for r in ok):.1%}、'
              f'{NEAR:.0%} 以内の字幕 {sum(r["err"] <= NEAR * r["words"] for r in ok) / len(ok):.0%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['count', 'hear', 'report'])
    ap.add_argument('files', nargs='*')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.what == 'count':
        count()
    elif a.what == 'report':
        report(a.files)
    else:
        hear(*map(int, a.shard.split('/')), a.out)
