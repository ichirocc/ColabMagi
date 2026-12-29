"""ネパール語の会話の声（1 発話ずつ、非公開のデータセット magi-asr-ne-voices）を混ぜて、声の重なりを確かめる。CPU だけ。学習はしない。

  python -m asr.overlap_pairs_run --src '/kaggle/input/**/train-00000-*.parquet' --kit KIT --key KEY --out "$OUT"

KIT = 混ぜる道具 pairs.py と検出器 det.onnx の tar を、鍵 KEY（32 バイト）で暗号化したもの。中身は公開しない。
1. 場面が Conversation の声を 16 kHz の wav にする（正しい文字の代わりに、行の番号を渡す）。
2. pairs.py を動かす（元の声に初めから 2 人いる所、3 人が順に話す場面、重なり 0〜2 秒の 2 人）。
3. pairs.py が切り出した声と元の声を、アプリの v2 で聞いて、文を hyp.tsv に書く。誤りは手元で数える。
音は出力に入れない。出力は受け取る側の鍵で暗号化される（cpu/kernel.py）。
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import multiprocessing as mp
import os
import subprocess
import sys
import tarfile

AUDIO, SCENE, MODEL = 'audio_filepath', 'Conversation', 'v2_model'


def open_kit(kit: str, key: str, to: str) -> None:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    b = open(kit, 'rb').read()
    os.makedirs(to, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(AESGCM(open(key, 'rb').read()).decrypt(b[:12], b[12:], b'overlap-kit'))) as t:
        t.extractall(to, filter='data')


def wavs(src: str, to: str) -> list:
    """[wav, 話す人, 行の番号]"""
    import pyarrow.parquet as pq
    import soundfile as sf
    from asr.drive_parquet_asr import SR, decode
    os.makedirs(to, exist_ok=True)
    out, n = [], -1
    for b in pq.ParquetFile(src).iter_batches(batch_size=32, columns=[AUDIO, 'scenario', 'speaker_id']):
        for r in b.to_pylist():
            n += 1
            if r['scenario'] != SCENE:
                continue
            x = decode(r[AUDIO])
            if x is None or len(x) < SR // 10:
                continue
            p = f'{to}/{n}.wav'
            sf.write(p, x, SR, subtype='PCM_16')
            out.append([p, str(r['speaker_id']), str(n)])
    return out


def hear(a: tuple) -> list:
    import soundfile as sf
    from asr.drive_parquet_asr import NE_V2, hear_ne
    from asr.ja_compare import Parakeet
    rows, k, of = a
    m = Parakeet(MODEL, NE_V2)
    return [[*r[1:], hear_ne(m, sf.read(r[0], dtype='float32')[0])[0]] for r in rows[k::of]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for x in ('src', 'kit', 'key', 'out'):
        ap.add_argument('--' + x, required=True)
    ap.add_argument('--each', default='40', help='重なりの長さごとの場面の数')
    a = ap.parse_args()
    work = '/tmp/pairs'
    open_kit(a.kit, a.key, work)
    rows = wavs(sorted(glob.glob(a.src, recursive=True))[0], work + '/orig')
    print(len(rows), '本、話す人', len({r[1] for r in rows}), flush=True)
    with open(work + '/list.tsv', 'w', encoding='utf-8') as f:
        f.writelines('\t'.join(r) + '\n' for r in rows)
    os.makedirs(a.out, exist_ok=True)
    p = subprocess.run([sys.executable, work + '/pairs.py', work + '/det.onnx', work + '/list.tsv', work + '/o', a.each], capture_output=True, text=True)
    open(a.out + '/pairs.txt', 'w').write(p.stdout + p.stderr[-3000:])
    print(p.stdout, p.stderr[-3000:], flush=True)
    if os.path.exists(work + '/o/originals_with_two.tsv'):
        os.replace(work + '/o/originals_with_two.tsv', a.out + '/originals_with_two.tsv')
    jobs = [[r[0], os.path.basename(r[0]), 'orig', '', r[2]] for r in rows]
    if p.returncode == 0:
        jobs += [[j[0], os.path.basename(j[0]), *j[1:]] for j in csv.reader(open(work + '/o/jobs.tsv'), delimiter='\t')]
    from asr.drive_parquet_asr import NE_V2
    from asr.ja_compare import Parakeet
    Parakeet(MODEL, NE_V2)      # 分担が同時に取りに行かないように、先に 1 回だけ取る
    of = max(1, (os.cpu_count() or 2) // 2)
    with mp.get_context('spawn').Pool(of) as pool:
        heard = sorted(sum(pool.map(hear, [(jobs, k, of) for k in range(of)]), []))
    with open(a.out + '/hyp.tsv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['wav', 'method', 'overlap', 'row', 'heard'])
        w.writerows(heard)
    print('聞いた', len(heard), '本', flush=True)
    sys.exit(p.returncode)


if __name__ == '__main__':
    main()
