"""数字を 1 桁ずつ読む所（電話番号など）で、桁を落とすのは元のモデルからか、こちらの学習からかを比べる。学習はしない。

  python -m asr.ne_digits --src '/kaggle/input/**/train-*.parquet' --base base --out "$OUT"
  python -m asr.ne_digits --src 'voices/train-*.parquet' --model s3k=cand --out out   # 候補を v2 と比べる（.github/workflows/asr-ne-digits.yml）

IndicVoices（利用者が受け取って非公開で置いたもの）の text の列から、数の語や数字が 4 つ以上続く所を持つ声だけを選び、
元の IndicConformer（--base = asr/export_onnx.py で書き出した、アプリと同じ形のフォルダ）と、アプリの v2 で同じ手順で聞く
（asr/ja_compare.Parakeet、後ろに 0.5 秒の無音）。数えるのは、続く数字の並びが、書いた文の数字の中にそのまま現れるか。
出力: summary.json（数だけ）と rows.tsv（声ごとの正解と 2 つの文。音も文も配らない。受け取る側で暗号化する）。
"""
from __future__ import annotations

import argparse
import collections
import difflib
import glob
import json
import os
import re
import subprocess

import numpy as np

SR, LONGEST = 16000, 30.0
V2 = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ne-v2/Parakeet_ne_v2.zip'   # いまアプリに入っているモデル
WORDS = {'शून्य': '0', 'सुन्य': '0', 'शुन्य': '0', 'एक': '1', 'दुई': '2', 'तीन': '3', 'तिन': '3', 'चार': '4', 'पाँच': '5', 'पांच': '5',
         'छ': '6', 'सात': '7', 'आठ': '8', 'नौ': '9', 'नो': '9'}
DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')


def digit_runs(s: str, least: int = 4) -> list:
    """数の語と数字を 1 字ずつの数字にし、ほかの語で区切った並びのうち least 字以上のもの。"""
    out = []
    for w in s.split():
        w = w.translate(DIGITS).strip('।,.?!-')
        out.append(WORDS.get(w) or (w if w.isdigit() else ' '))
    return re.findall(r'\d{%d,}' % least, ''.join(out))


def all_digits(s: str) -> str:
    return ''.join(digit_runs(s, 1))


def score(runs: list, hyp: str) -> dict:
    """runs の並びごとに、書いた文の数字にそのまま入っているか。外れたものは、抜け・置き換え・余分の字数。"""
    h, c = all_digits(hyp), collections.Counter()
    for r in runs:
        c['runs'] += 1
        c['digits'] += len(r)
        if r in h:
            c['exact'] += 1
            continue
        for op, a, b, x, y in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
            if op == 'delete':
                c['dropped'] += b - a
            elif op == 'replace':
                c['replaced'] += max(b - a, y - x)
    return c


def decode(cell):
    if isinstance(cell, dict):
        if cell.get('array') is not None:
            x, sr = np.asarray(cell['array'], np.float32), int(cell.get('sampling_rate') or SR)
            x = x.mean(-1) if x.ndim > 1 else x
            if sr != SR:
                import scipy.signal as ss
                x = ss.resample_poly(x, SR, sr).astype(np.float32)
            return x
        cell = cell.get('bytes')
    if not cell:
        return None
    p = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', 'pipe:0', '-ac', '1', '-ar', str(SR), '-f', 'f32le', 'pipe:1'], input=cell, capture_output=True)
    return np.frombuffer(p.stdout, np.float32) if p.stdout else None


def clips(pattern: str):
    """(行の番号, 音, text, scenario) を、数字の並びがある声だけ。"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(pattern, recursive=True)):
        f = pq.ParquetFile(path)
        audio = next(x.name for x in f.schema_arrow if pa.types.is_struct(x.type) and {'bytes', 'array'} & {c.name for c in x.type})
        for b in f.iter_batches(batch_size=64, columns=[audio, 'text', 'scenario']):
            for i, r in enumerate(b.to_pylist()):
                if digit_runs(r['text'] or ''):
                    yield f'{os.path.basename(path)}:{i}', r[audio], r['text'], r.get('scenario') or ''


def main() -> None:
    from asr.ja_compare import Parakeet
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', required=True)
    ap.add_argument('--base', help='元のモデル（無ければ測らない）')
    ap.add_argument('--model', action='append', default=[], help='名前=アプリと同じ形のフォルダ（候補。何度でも）')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    models = {**({'base': Parakeet(a.base)} if a.base else {}), 'v2': Parakeet('v2_model', V2),
              **{k: Parakeet(v) for k, v in (m.split('=', 1) for m in a.model)}}
    total, too_long, rows = {k: collections.Counter() for k in models}, 0, []
    for name, cell, text, scene in clips(a.src):
        x = decode(cell)
        if x is None or len(x) > LONGEST * SR:
            too_long += 1
            continue
        runs, x = digit_runs(text), np.concatenate([x, np.zeros(SR // 2, np.float32)])
        row = [name, scene, text]
        for k, m in models.items():
            hyp = m.text(i for i, _ in m.decode(m.encode(m.mel(x))))
            total[k].update(score(runs, hyp))
            row.append(hyp)
        rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'rows.tsv'), 'w', encoding='utf-8') as f:
        f.write('\t'.join(['声', '場面', '正解', *models]) + '\n')
        for r in rows:
            f.write('\t'.join(' '.join(str(v).split()) for v in r) + '\n')
    summary = {'clips': len(rows), 'skipped_long_or_empty': too_long, **{k: dict(v) for k, v in total.items()}}
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
