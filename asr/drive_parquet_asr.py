"""ドライブの parquet（Hugging Face 形式の音声データ）を、Colab の GPU で Whisper にかけて文字にする。

  python -m asr.drive_parquet_asr --src /content/drive/MyDrive/.../train-00000-of-00073.parquet --out /content/drive/MyDrive/MagiASR/x.tsv

音声の列（{'bytes','path'} か {'array','sampling_rate'}）を自動で探す。言語は 1 件ずつ Whisper が判定する（--lang で固定も可）。
結果は利用者のドライブの TSV にだけ書く。画面に出すのは件数と列の名前だけ。途中で切れても、もう一度動かすと残りだけを文字にする。
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import os
import subprocess
import sys
import time

import numpy as np

SR = 16000


def decode(cell):
    if isinstance(cell, dict):
        if cell.get('array') is not None:
            x = np.asarray(cell['array'], dtype=np.float32)
            sr = int(cell.get('sampling_rate') or SR)
            if x.ndim > 1:
                x = x.mean(axis=-1)
            if sr != SR:
                import scipy.signal as ss
                x = ss.resample_poly(x, SR, sr).astype(np.float32)
            return x
        cell = cell.get('bytes')
    if not cell:
        return None
    p = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', 'pipe:0', '-ac', '1', '-ar', str(SR), '-f', 'f32le', 'pipe:1'],
                       input=cell, capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.float32) if p.stdout else None


def audio_column(schema):
    import pyarrow as pa
    for f in schema:
        t = f.type
        if pa.types.is_struct(t) and ({'bytes', 'array'} & {c.name for c in t}):
            return f.name
    for f in schema:
        if pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type):
            return f.name
    raise SystemExit('音声の列が見つかりません: ' + ', '.join(f.name for f in schema))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='large-v3')
    ap.add_argument('--lang', default=None)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--beam', type=int, default=5)
    ap.add_argument('--max-hours', type=float, default=5.0)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    pf = pq.ParquetFile(a.src)
    acol = audio_column(pf.schema_arrow)
    others = [f.name for f in pf.schema_arrow if f.name != acol]
    print(f'件数 {pf.metadata.num_rows}、音声の列 {acol}、ほかの列 {others}', flush=True)

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            for r in csv.reader(f, delimiter='\t'):
                if r and r[0].isdigit():
                    done.add(int(r[0]))
    new = not os.path.exists(a.out) or not done
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fo = open(a.out, 'a', encoding='utf-8', newline='')
    w = csv.writer(fo, delimiter='\t')
    if new:
        w.writerow(['行', '秒', '言語', '言語の確かさ', '文字起こし'] + others)

    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = WhisperModel(a.model, device=dev, compute_type='float16' if dev == 'cuda' else 'int8')
    pipe = BatchedInferencePipeline(model=m)
    print(f'モデル {a.model}（{dev}）。前回までに {len(done)} 件', flush=True)

    t0, i, n_new, secs, langs = time.time(), 0, 0, 0.0, collections.Counter()
    for batch in pf.iter_batches(batch_size=8, columns=[acol] + others):
        for row in batch.to_pylist():
            idx, i = i, i + 1
            if idx in done:
                continue
            if time.time() - t0 > a.max_hours * 3600:
                print('時間の上限で止めました。もう一度動かすと残りを続けます', flush=True)
                fo.close()
                return 2
            x = decode(row[acol])
            extra = [str(row[c])[:1000].replace('\t', ' ').replace('\n', ' ') for c in others]
            if x is None or len(x) < SR // 10:
                w.writerow([idx, 0, '', '', '（音声を読めません）'] + extra)
                continue
            dur = len(x) / SR
            segs, info = pipe.transcribe(x, language=a.lang, batch_size=a.batch, beam_size=a.beam,
                                         vad_filter=dur > 30, without_timestamps=dur <= 30)
            text = ' '.join(s.text.strip() for s in segs).replace('\t', ' ').replace('\n', ' ')
            w.writerow([idx, f'{dur:.1f}', info.language, f'{info.language_probability:.2f}', text] + extra)
            n_new += 1
            secs += dur
            langs[info.language] += 1
            if n_new in (10, 50) or n_new % 100 == 0:
                fo.flush()
                el = time.time() - t0
                print(f'{idx + 1}/{pf.metadata.num_rows} 件目、音声 {secs / 3600:.2f} 時間を {el / 60:.0f} 分で（{secs / max(el, 1):.0f} 倍速、残り約 {el / max(n_new, 1) * (pf.metadata.num_rows - idx - 1) / 60:.0f} 分）、言語 {dict(langs.most_common(3))}', flush=True)
    fo.close()
    print(f'終わり: 今回 {n_new} 件、音声 {secs / 3600:.2f} 時間、{(time.time() - t0) / 60:.0f} 分、言語 {dict(langs.most_common(5))}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
