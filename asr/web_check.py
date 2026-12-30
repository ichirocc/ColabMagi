"""web の日本語の声で、アプリの日本語のモデルの正しさを測る。文は出さない。数字だけ。

  python -m asr.web_check hear --shard 0/4 --out x.json
  python -m asr.web_check report x.json ...

音声: YODAS2 の ja000（CC BY で公開された YouTube の動画と、人が付けた字幕。CC BY 3.0）から、1 本の動画につき PER 本まで。
字幕は話した言葉そのままとは限らない（要約、時刻のずれ、音楽）。字幕が合っていない動画は、字幕と声が合うかをモデルの答えを使わずには
見分けられないので、捨てずに、誤りの割合ごとの本数もいっしょに出す。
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

BASE = 'https://huggingface.co/datasets/espnet/yodas2/resolve/main/data/ja000'
API = 'https://huggingface.co/api/datasets/espnet/yodas2/tree/main/data/ja000/text'
V4 = 'https://github.com/ichirocc/MagiTranslator/releases/download/models-v1/Parakeet_ja_v4.zip'
V5 = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
SR, PER, CLIPS = 16000, 4, 250


def usable(text: str, sec: float) -> bool:
    """話した言葉の字幕らしいもの: 2〜15 秒、かなを含む、注釈・英字・数字が無い、1 秒に 3〜12 文字。"""
    n = len(re.sub(r'[\s。、！？!?…・「」『』]', '', text))
    return 2 <= sec <= 15 and 3 <= n / sec <= 12 and bool(re.search('[ぁ-ん]', text)) and not re.search(r'[A-Za-zＡ-Ｚａ-ｚ0-9０-９\[\]（）()♪【】＊*:：/／]', text)


def times(key: str) -> tuple[float, float] | None:
    """「動画-番号-始め-終わり」（1/100 秒）。"""
    m = re.search(r'-(\d{8})-(\d{8})$', key)
    return (int(m[1]) / 100, int(m[2]) / 100) if m else None


def pick(text: dict[str, str]) -> list[tuple[float, float, str]]:
    """動画の中から、離れた所を PER 本。"""
    got = [(*t, v.strip()) for k, v in sorted(text.items()) if (t := times(k)) and usable(v.strip(), t[1] - t[0])]
    step = max(1, len(got) // PER)
    return got[step // 2::step][:PER]


def fetch(shard: int, of: int):
    """(音, 文, 動画) を順に。大きいファイルは、要る所まで流して読む。"""
    import soundfile as sf
    from scipy.signal import resample_poly
    def curl(url):
        return subprocess.run(['curl', '-fsSL', '--retry', '5', url], capture_output=True, check=True).stdout
    names = sorted(x['path'].rsplit('/', 1)[1][:-5] for x in json.loads(curl(API)))
    name = names[len(names) * shard // of]
    rows = json.loads(curl(f'{BASE}/text/{name}.json'))
    texts = {r['audio_id']: pick(r['text']) for r in rows}
    print(name, '動画', len(rows), '使える', sum(bool(v) for v in texts.values()), flush=True)
    p = subprocess.Popen(['curl', '-fsSL', '--retry', '5', f'{BASE}/audio/{name}.tar.gz'], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdout, mode='r|gz') as t:
        for m in t:
            v = m.name.rsplit('/', 1)[-1].rsplit('.', 1)[0]
            if not m.isfile() or not texts.get(v):
                continue
            with sf.SoundFile(io.BytesIO(t.extractfile(m).read())) as f:
                g = math.gcd(f.samplerate, SR)
                for a, b, text in texts[v]:
                    if b * f.samplerate > f.frames:
                        continue
                    f.seek(int(a * f.samplerate))
                    x = f.read(int((b - a) * f.samplerate), dtype='float32', always_2d=True).mean(axis=1)
                    yield resample_poly(x, SR // g, f.samplerate // g).astype(np.float32), text, v
    p.kill()


def hear(shard: int, of: int, out: str) -> None:
    import jacer
    import soundfile as sf
    from asr.ja_compare import Parakeet
    ms, got = {'v4': Parakeet('m4', V4), 'v5': Parakeet('m5', V5)}, []
    for x, text, v in fetch(shard, of):
        row = {'video': f'{shard}-{v}', 'sec': len(x) / SR}
        for k, m in ms.items():
            f = io.BytesIO()
            sf.write(f, x, SR, format='WAV', subtype='PCM_16')
            f.seek(0)
            h = m(f)
            e = jacer.error_counts(text, h, 'cer_kana')
            row[k] = [int(e.errors), int(e.reference_chars), bool(h.strip())]
        got.append(row)
        if len(got) >= CLIPS:
            break
    json.dump(got, open(out, 'w'))
    print(len(got), '本')


def report(files: list[str]) -> None:
    rows = [r for f in files for r in json.load(open(f))]
    print(len(rows), '本', len({r['video'] for r in rows}), '動画', round(sum(r['sec'] for r in rows) / 60, 1), '分')
    for k in ('v4', 'v5'):
        rate = [100 * r[k][0] / max(1, r[k][1]) for r in rows]
        c = collections.Counter('0' if x == 0 else '5 まで' if x <= 5 else '20 まで' if x <= 20 else '50 まで' if x <= 50 else '50 より多い' for x in rate)
        good = [r[k] for r, x in zip(rows, rate) if x <= 50]
        print(k, '読みの誤り 全部 %.2f%%' % (100 * sum(r[k][0] for r in rows) / sum(r[k][1] for r in rows)), '50%% より多い本を除く %.2f%%' % (100 * sum(g[0] for g in good) / sum(g[1] for g in good)),
              '真ん中の値 %.2f%%' % statistics.median(rate), '誤りの割合ごとの本数', dict(c), '何も書かない', sum(not r[k][2] for r in rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('hear')
    p1.add_argument('--shard', required=True)
    p1.add_argument('--out', required=True)
    sub.add_parser('report').add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'hear':
        hear(*map(int, a.shard.split('/')), a.out)
    else:
        report(a.files)
