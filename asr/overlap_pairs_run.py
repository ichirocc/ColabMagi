"""ネパール語の会話の声（1 発話ずつ、非公開のデータセット magi-asr-ne-voices）を混ぜて、声の重なりを確かめる。CPU だけ。学習はしない。

  python -m asr.overlap_pairs_run --src '/kaggle/input/**/train-00000-*.parquet' --kit KIT --key KEY --out "$OUT"

KIT = 混ぜる道具 pairs.py と検出器 det.onnx の tar を、鍵 KEY（32 バイト）で暗号化したもの。中身は公開しない。
1. 場面が Conversation の声を 16 kHz の wav にする（正しい文字の代わりに、行の番号を渡す）。
2. pairs.py を動かす（元の声に初めから 2 人いる所、3 人が順に話す場面、重なり 0〜2 秒の 2 人）。
3. pairs.py が切り出した声と元の声を、アプリの v2 で聞いて、誤りを数える（綴りの違いと数字は除く。元の声のままの時との差も出す）。
出力は数だけ（summary.json）。音・文・行の一覧・モデルは、出力にも記録にも入れない。
"""
from __future__ import annotations

import argparse
import csv
import difflib
import glob
import io
import json
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
import tarfile
import unicodedata

AUDIO, SCENE, MODEL = 'audio_filepath', 'Conversation', 'v2_model'
TEXTS = ('verbatim', 'text', 'normalized')      # 人が書いた文の 3 つの書き方。いちばん近いものと比べる
SAME = str.maketrans({'ी': 'ि', 'ू': 'ु', 'ँ': 'ं', 'ऊ': 'उ', 'ई': 'इ', 'व': 'ब', 'ष': 'स', 'श': 'स', 'ण': 'न', 'ञ': 'न', 'ङ': 'ं'})
NUMBERS = set(      # छ（6）は「です」の छ と同じ字なので入れない
    'शून्य एक दुई तीन तिन चार पाँच पांच सात आठ नौ दस सय सौ हजार लाख करोड बिस तीस'.split())


def open_kit(kit: str, key: str, to: str) -> None:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    b = open(kit, 'rb').read()
    os.makedirs(to, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(AESGCM(open(key, 'rb').read()).decrypt(b[:12], b[12:], b'overlap-kit'))) as t:
        t.extractall(to, filter='data')


def wavs(src: str, to: str) -> tuple:
    """[wav, 話す人, 行の番号] と、行の番号ごとの正しい文"""
    import pyarrow.parquet as pq
    import soundfile as sf
    from asr.drive_parquet_asr import SR, decode
    os.makedirs(to, exist_ok=True)
    out, refs, n = [], {}, -1
    for b in pq.ParquetFile(src).iter_batches(batch_size=32, columns=[AUDIO, 'scenario', 'speaker_id', *TEXTS]):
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
            refs[str(n)] = [r[c] for c in TEXTS]
    return out, refs


def words(s: str) -> list:
    s = unicodedata.normalize('NFC', s or '')
    return re.sub(r'[^\w\u0900-\u097F ]', ' ', s).replace('\u200d', '').replace('\u200c', '').split()


def sound(w: str) -> str:
    """読みが同じ綴りを 1 つにそろえる"""
    w = re.sub('[नम]्(?=[क-ह])', 'ं', w.translate(SAME))
    return re.sub('्$', '', w)


def errors(refs: list, hyp: str) -> list:
    """[違う語, 抜け, 余分, 正しい語の数]。綴りと分かち書きの違い、数字は誤りにしない。"""
    def plain(s):
        return [w for w in words(s) if w not in NUMBERS and not re.search('[0-9०-९]', w)]
    h, best = plain(hyp), None
    for t in filter(None, map(plain, refs)):
        e = [0, 0, 0, len(t)]
        for o, a, b, x, y in difflib.SequenceMatcher(None, [sound(w) for w in t], [sound(w) for w in h], autojunk=False).get_opcodes():
            p, q = t[a:b], h[x:y]
            if o == 'equal' or sound(''.join(p)) == sound(''.join(q)):
                continue
            e[0] += min(len(p), len(q))
            e[1] += max(0, len(p) - len(q))
            e[2] += max(0, len(q) - len(p))
        if best is None or sum(e[:3]) < sum(best[:3]):
            best = e
    return best or [0, 0, 0, 0]


def rate(rows: list) -> dict:
    """rows = [(場面, 混ぜた声の誤り, 元の声のままの誤り)]。幅は場面を引き直した 95%。"""
    def both(r):
        n = max(1, sum(x[1][3] for x in r))
        return 100 * sum(sum(x[1][:3]) for x in r) / n, 100 * sum(sum(x[2][:3]) for x in r) / n
    by, rng = {}, random.Random(1)
    for r in rows:
        by.setdefault(r[0], []).append(r)
    k = list(by)
    d = sorted((lambda v: v[0] - v[1])(both([r for s in rng.choices(k, k=len(k)) for r in by[s]])) for _ in range(1000)) if k else [0]
    n, (now, alone) = max(1, sum(r[1][3] for r in rows)), both(rows)
    return {'声': len(rows), '語': n, '誤り%': round(now, 1), '元の声のまま%': round(alone, 1), '増えた分': round(now - alone, 1),
            '95%': [round(d[len(d) * 25 // 1000], 1), round(d[len(d) * 974 // 1000], 1)],
            **{x: round(100 * sum(r[1][i] for r in rows) / n, 1) for i, x in enumerate(('違う語%', '抜け%', '余分%'))}}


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
    rows, refs = wavs(sorted(glob.glob(a.src, recursive=True))[0], work + '/orig')
    print(len(rows), '本、話す人', len({r[1] for r in rows}), flush=True)
    with open(work + '/list.tsv', 'w', encoding='utf-8') as f:
        f.writelines('\t'.join(r) + '\n' for r in rows)
    p = subprocess.run([sys.executable, work + '/pairs.py', work + '/det.onnx', work + '/list.tsv', work + '/o', a.each], capture_output=True, text=True)
    print(p.stdout, '' if p.returncode == 0 else p.stderr[-2000:], flush=True)
    done = work + '/o/originals_with_two.tsv'
    two = {os.path.basename(r[0])[:-4] for r in csv.reader(open(done), delimiter='\t') if r and r[0].strip()} if os.path.exists(done) else set()
    jobs = [[r[0], os.path.basename(r[0]), 'orig', '', r[2]] for r in rows]
    if p.returncode == 0:
        jobs += [[j[0], os.path.basename(j[0]), *j[1:]] for j in csv.reader(open(work + '/o/jobs.tsv'), delimiter='\t')]
    from asr.drive_parquet_asr import NE_V2
    from asr.ja_compare import Parakeet
    Parakeet(MODEL, NE_V2)      # 分担が同時に取りに行かないように、先に 1 回だけ取る
    of = max(1, (os.cpu_count() or 2) // 2)
    with mp.get_context('spawn').Pool(of) as pool:
        heard = sorted(sum(pool.map(hear, [(jobs, k, of) for k in range(of)]), []))
    alone = {r[3]: errors(refs[r[3]], r[4]) for r in heard if r[1] == 'orig'}
    cells = {}
    for wav, how, ov, row, text in heard:
        if how != 'orig':
            cells.setdefault(f'重なり {ov} 秒 {how}', []).append((wav.split('_')[0], errors(refs[row], text), alone[row]))
    out = {'声': len(rows), '話す人': len({r[1] for r in rows}), '検出器': p.stdout, '元の声に 2 人': len(two),
           '元の声の誤り': {k: rate([(n, e, e) for n, e in alone.items() if (n in two) == v]) for k, v in (('2 人と出た声', True), ('ほかの声', False))},
           '混ぜた声の誤り': {k: rate(v) for k, v in sorted(cells.items())}}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(a.out + '/summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('聞いた', len(heard), '本', flush=True)
    sys.exit(p.returncode)


if __name__ == '__main__':
    main()
