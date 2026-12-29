"""持ち主が置いた IndicVoices のネパール語（非公開のデータセット magi-asr-ne-voices）の 1 本を、アプリのモデル parakeet-ne-v2 で文字にする。CPU だけで動く。

  python asr/colab_voices.py run --max-hours 1.5     # Colab の中で（asr/colab_cell.py が呼ぶ）
  python asr/colab_voices.py open LOG OUT.tsv        # 復号した記録から、書き起こしの表を取り出す

ドライブは読まないので、▶ を押さなくても動く。公開の記録には何も出さない。表は、暗号化して渡す記録にだけ、🔎 で始まる行で載せる
（colab_cell.py は、この印の行を 300 字まで残す）。話す人の番号・年齢・地域の列は写さない。学習はしない。
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import gzip
import hashlib
import io
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOP, NAME, BYTES = '/content/voices', 'train-00000-of-00073.parquet', 472996710
AUDIO, KEEP = 'audio_filepath', ('verbatim', 'text', 'normalized', 'scenario', 'task_name')
HEAD = ['行', '秒', '語の誤り', '正解の語', 'アプリの点数', '文字起こし']
MARK, WIDE = '🔎', 280


def fetch() -> str:
    from asr import kaggle_asr as ka
    rc, out = ka._kaggle('datasets', 'download', f'{ka._user()}/magi-asr-ne-voices', '-p', TOP, '--unzip', '-o', '-q', timeout=1800)
    got = glob.glob(f'{TOP}/**/{NAME}', recursive=True)
    if rc or not got:
        raise SystemExit(f'{NAME} を取れません（終了コード {rc}）: {out[-300:]}')
    if os.path.getsize(got[0]) != BYTES:
        raise SystemExit(f'大きさが違います: {os.path.getsize(got[0])}')
    return got[0]


def work(a: tuple) -> list:
    src, shard, of, end = a
    import pyarrow.parquet as pq
    from asr import textnorm
    from asr.drive_parquet_asr import NE_V2, SR, decode, hear_ne
    from asr.human_data import MARKED
    from asr.ja_compare import Parakeet
    from asr.ne_real import distance
    m, rows, n, f = Parakeet(f'{TOP}/ne_model', NE_V2), [], -1, pq.ParquetFile(src)
    keep = [c for c in KEEP if c in f.schema_arrow.names]
    for b in f.iter_batches(batch_size=16, columns=[AUDIO, *keep]):
        for r in b.to_pylist():
            n += 1
            if n % of != shard:
                continue
            if time.time() > end:
                return rows
            x, more = decode(r[AUDIO]), [' '.join(str(r[c] or '').split()) for c in keep]
            if x is None or len(x) < SR // 10:
                rows.append([n, 0, '', '', '', '（音声を読めません）', *more])
                continue
            text, score = hear_ne(m, x)
            ref = r.get('verbatim') or r.get('text') or ''
            p, q = (textnorm.label(textnorm.normalize(s)).split() for s in (ref, text))
            marked = not p or MARKED.search(ref)     # 笑い声などの印がある文は、誤りの計算に入れない
            rows.append([n, f'{len(x) / SR:.1f}', '' if marked else distance(p, q), '' if marked else len(p), f'{score:.2f}', text, *more])
            if len(rows) % 100 == 0:
                print(f'分担 {shard}: {len(rows)} 本', flush=True)
    return rows


def run(hours: float, src: str = '') -> None:
    import pyarrow.parquet as pq
    os.makedirs(TOP, exist_ok=True)
    t0, src = time.time(), src or fetch()
    f = pq.ParquetFile(src)
    from asr.drive_parquet_asr import NE_V2
    from asr.ja_compare import Parakeet
    Parakeet(f'{TOP}/ne_model', NE_V2)      # 分担が同時に取りに行かないように、先に 1 回だけ取る
    of = max(1, min(8, (os.cpu_count() or 2) // 2))
    print(f'{f.metadata.num_rows} 本、{of} つに分ける、列 {f.schema_arrow.names}', flush=True)
    with mp.get_context('spawn').Pool(of) as pool:
        rows = sorted(sum(pool.map(work, [(src, k, of, t0 + hours * 3600 - 300) for k in range(of)]), []))
    s = io.StringIO()
    w = csv.writer(s, delimiter='\t', lineterminator='\n')
    w.writerow(HEAD + [c for c in KEEP if c in f.schema_arrow.names])
    w.writerows(rows)
    z = gzip.compress(s.getvalue().encode())
    b = base64.b64encode(z).decode()
    parts = [b[i:i + WIDE] for i in range(0, len(b), WIDE)]
    for i, p in enumerate(parts):
        print(f'{MARK}{i} {p}')
    print(f'{MARK}end {len(parts)} {hashlib.sha256(z).hexdigest()}')
    print(('-' * 99 + '\n') * 220)      # 記録の終わり 2 万字は切れ目なしで写されるので、表の行がその境目にかからないようにする
    used = [r for r in rows if r[3]]
    print(f'書いた {len(rows)} / {f.metadata.num_rows} 本、音声 {sum(float(r[1]) for r in rows) / 3600:.2f} 時間、'
          f'語の誤り {sum(r[2] for r in used) / max(1, sum(r[3] for r in used)):.1%}（{len(used)} 本）、{(time.time() - t0) / 60:.0f} 分', flush=True)
    open('/content/asr_saved', 'w').close()


def unpack(log: str, out: str) -> None:
    s = open(log, encoding='utf-8').read()
    parts = {int(i): p for i, p in re.findall(MARK + r'(\d+) ([A-Za-z0-9+/=]+)', s)}
    n, sha = re.search(MARK + r'end (\d+) ([0-9a-f]{64})', s).groups()
    z = base64.b64decode(''.join(parts[i] for i in range(int(n))))
    assert hashlib.sha256(z).hexdigest() == sha, '表が欠けています'
    open(out, 'wb').write(gzip.decompress(z))


if __name__ == '__main__':
    if sys.argv[1] == 'open':
        unpack(*sys.argv[2:4])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('what', choices=['run'])
        ap.add_argument('--max-hours', type=float, default=1.5)
        ap.add_argument('--src', default='', help='手元で試すときの parquet')
        a = ap.parse_args()
        if not a.src:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyarrow', 'soundfile', 'onnxruntime'], check=True)
        run(a.max_hours, a.src)
