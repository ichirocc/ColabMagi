"""いまのアプリの Whisper（small）が書くベトナム語の文を、VietASR の文と同じ音で作る。モデルを替える前に、翻訳の担当が 2 つの文の訳を比べるため。

  python -m asr.vi_texts prep --shard 0/4 --out d                                 FLEURS vi_vn の test の音
  （アプリの Whisper は asr/app_whisper/whisper_ne_clips.rs で d/list.txt を聞かせ、d/raw.tsv に書く）
  python -m asr.vi_texts table --data d --tokenizer tokenizer.json --out t0.tsv   列は sentence、clip、whisper_text

音は FLEURS（CC BY 4.0）だけなので、書いた文を成果物に残してよい。ほかの音を足すときは、残してよいかを先に確かめる。
"""
from __future__ import annotations

import argparse
import io
import os
import tarfile

import numpy as np

SR = 16000


def prep(shard: str, out: str):
    import soundfile as sf

    from asr.prep_data import FLEURS, download, to16k
    k, n = map(int, shard.split('/'))
    base = FLEURS.replace('ne_np', 'vi_vn')
    os.makedirs(out, exist_ok=True)
    rows = [x.split('\t') for x in open(download(base + '/test.tsv', out + '/test.tsv'), encoding='utf-8')]
    sentence, files = {x[1]: x[0] for x in rows}, []
    with tarfile.open(download(base + '/audio/test.tar.gz', out + '/test.tar.gz')) as t:
        for i, m in enumerate(m for m in t if m.isfile() and os.path.basename(m.name) in sentence):
            if i % n != k:
                continue
            x = to16k(*sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32'))
            if len(x) >= 29 * SR:                                                             # Whisper が 1 回で聞ける長さまで
                continue
            clip = os.path.basename(m.name)
            files.append(os.path.abspath(f'{out}/{sentence[clip]}_{clip[:-4]}.f32'))
            np.clip(x, -1, 1).astype('<f4').tofile(files[-1])
    open(out + '/list.txt', 'w').write('\n'.join(files) + '\n')
    print(len(files), '本')


def table(data: str, tokenizer: str, out: str):
    from asr.whisper_app import Detokenizer, final_text
    tok, rows = Detokenizer(tokenizer), [x.rstrip('\n').split('\t') for x in open(data + '/raw.tsv', encoding='utf-8')]
    files = open(data + '/list.txt').read().split()
    if [x[0] for x in rows] != files:
        raise SystemExit(f'聞かせた {len(files)} 本と、書いた {len(rows)} 本が合いません')
    with open(out, 'w', encoding='utf-8') as f:
        for x in rows:
            sentence, clip = os.path.basename(x[0])[:-4].split('_')
            print(sentence, clip + '.wav', ' '.join(final_text(tok, x).split()), sep='\t', file=f)
    print(len(rows), '本')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep')
    for x in ('--shard', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('table')
    for x in ('--data', '--tokenizer', '--out'):
        p.add_argument(x, required=True)
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.shard, a.out)
    else:
        table(a.data, a.tokenizer, a.out)


if __name__ == '__main__':
    main()
