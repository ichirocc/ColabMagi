"""日本語のモデルが、ほかの言語の声を聞いたときに書く字の点を測る（「点の低い聞き取りを使わない線」を決めるため）。

  python -m asr.ja_other_lang --langs vi_vn ne_np ja_jp --count 200

声は FLEURS の dev（Google、CC BY 4.0、ログイン不要）。出すのは、言語ごとの点の分布と、線ごとに落ちる本数だけ。書いた字は出さない。
点 = 書いた字の対数確率の平均（アプリが文を使うかどうかを決める数字と同じ。asr/ja_compare.py の Parakeet.score）。
"""
from __future__ import annotations

import argparse
import io
import tarfile

import numpy as np

from asr.ja_compare import HF, SR, TAIL, Parakeet, get

FLEURS = HF + '/datasets/google/fleurs/resolve/main/data/%s/audio/dev.tar.gz'
MODEL = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
LINES = (-0.6, -0.8, -1.0, -1.2, -1.5, -2.0)


def clips(lang: str, count: int, longest: float = 15.0):
    """その言語の dev から、longest 秒までの声を count 本。"""
    import soundfile as sf
    n = 0
    with tarfile.open(fileobj=io.BytesIO(get(FLEURS % lang)), mode='r:gz') as tar:
        for m in tar:
            if n >= count:
                break
            if m.name.endswith('.wav'):
                x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype='float32')
                if sr == SR and x.ndim == 1 and len(x) <= longest * SR:
                    n += 1
                    yield x


def summary(scores: list[float], empty: int) -> str:
    """点の分布と、線ごとに落ちる本数。"""
    if not scores:
        return f'字を書いた 0 本、空 {empty} 本'
    p = np.percentile(scores, [5, 25, 50, 75, 95])
    drop = '、'.join(f'{line}: {sum(s < line for s in scores)}' for line in LINES)
    return (f'字を書いた {len(scores)} 本、空 {empty} 本。点の 5/25/50/75/95%: ' + ' / '.join(f'{v:.2f}' for v in p)
            + f'。線より下の本数 {drop}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--langs', nargs='+', default=['vi_vn', 'ne_np', 'ja_jp'])
    p.add_argument('--count', type=int, default=200)
    a = p.parse_args()
    model = Parakeet('ja_v5', MODEL)
    for lang in a.langs:
        scores, empty = [], 0
        for x in clips(lang, a.count):
            toks = model.decode(model.encode(model.mel(np.concatenate([x, TAIL]))))
            if toks:
                scores.append(model.score)
            else:
                empty += 1
        print(f'RESULT {lang}: {summary(scores, empty)}', flush=True)


if __name__ == '__main__':
    main()
