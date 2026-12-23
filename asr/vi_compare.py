"""ベトナム語の音声モデルを、同じ音・同じ数え方で比べる: いまのアプリが使う Whisper（small、アプリの実行部のまま）と、公開のモデル 5 つ。

  python -m asr.vi_compare prep --shard 0/8 --out d                                  その機械の分の音を作る
  （アプリの Whisper は asr/app_whisper/whisper_ne_clips.rs で d/list.txt を聞かせ、raw.tsv に書く）
  python -m asr.vi_compare hear --data d --raw raw.tsv --tokenizer tokenizer.json --out v0.json
  python -m asr.vi_compare report v*.json

音（どれも評価にだけ使い、配らない）:
  read     読み上げ。FLEURS vi_vn の test 857 本（CC BY 4.0）
  care     医療の本物の話し言葉。VietMed の test を 3 本おきに（ニュース・相談・講義など）
  dialect  方言。ViMD の test（63 の省、CC BY-NC-ND 4.0）を 3 本おきに
  silence  声の無い音 200 本（asr/augment.py が作る部屋・扇風機・物音）。書いたら誤り
数え方は asr/vi_text.py（数は言葉に開き、句読点と大文字小文字は見ない。声調だけの違いも誤りに数え、別に出す）。記録に出すのは数字だけ。
公開のモデルは sherpa-onnx の貪欲法で聞かせる（アプリに入れるときと同じ、いちばん軽い読み方）。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import tarfile
import time

import numpy as np

from asr import vi_text

SR, VI = 16000, 50278                                                                         # <|vi|>
HF = 'https://huggingface.co/'
MODELS = {   # 名前: (説明, 置き場所, encoder, decoder, joiner, tokens)
    'zza': ('VietASR 68M（zzasdf、Apache-2.0）', 'zzasdf/viet_iter3_pseudo_label/resolve/main/',
            'exp/encoder-epoch-12-avg-8.int8.onnx', 'exp/decoder-epoch-12-avg-8.int8.onnx', 'exp/joiner-epoch-12-avg-8.int8.onnx', 'data/Vietnam_bpe_2000_new/tokens.txt'),
    'va': ('viet-asr（dangvansam、Apache-2.0）', 'dangvansam/viet-asr/resolve/main/int8/', 'encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt'),
    'gip': ('Gipformer1.5 68M（CC BY-NC 4.0）', 'g-group-ai-lab/gipformer1.5-68M-rnnt/resolve/main/', 'encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt'),
    'hyn': ('Zipformer 30M（hynt、CC BY-NC-ND 4.0）', 'hynt/Zipformer-30M-RNNT-6000h/resolve/main/',
            'encoder-epoch-20-avg-10.int8.onnx', 'decoder-epoch-20-avg-10.int8.onnx', 'joiner-epoch-20-avg-10.int8.onnx', 'config.json'),
    'vnt': ('VietNote 78M（CC BY-NC-SA 4.0）', 'Kaisye/VietNote-Zipformer-78M-Streaming/resolve/main/offline/int8/', 'encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')}
NAMES = {'app': 'いまのアプリの Whisper（small）', **{k: v[0] for k, v in MODELS.items()}}
SETS = {'read': '読み上げ（FLEURS）', 'care': '医療の話し言葉（VietMed）', 'dialect': '方言（ViMD）'}


def prep(shard: str, out: str):
    import pyarrow.parquet as pq
    import soundfile as sf

    from asr import augment
    from asr.prep_data import FLEURS, download, to16k
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rows = []

    def add(kind, name, x, ref, **more):
        if len(x) >= 29 * SR:                                                                 # Whisper が 1 回で聞ける長さまで
            return
        f = os.path.abspath(f'{out}/{kind}_{name}.f32')
        np.clip(x, -1, 1).astype('<f4').tofile(f)
        rows.append({'file': f, 'id': f'{kind}_{name}', 'set': kind, 'ref': ref, 'dur': round(len(x) / SR, 2), **more})

    def sound(b):
        x, sr = sf.read(io.BytesIO(b), dtype='float32')
        return to16k(x.mean(axis=1) if x.ndim > 1 else x, sr)

    def table(path, cols):
        f = pq.ParquetFile(download(HF + 'datasets/' + path, out + '/t.parquet'))
        for g in range(f.num_row_groups):
            yield from f.read_row_group(g, columns=cols).to_pylist()
        os.remove(out + '/t.parquet')

    base = FLEURS.replace('ne_np', 'vi_vn')
    text = {}
    for line in open(download(base + '/test.tsv', out + '/test.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3:
            text[p[1]] = p[2]
    i, tgz = 0, download(base + '/audio/test.tar.gz', out + '/test.tar.gz')
    with tarfile.open(tgz) as t:
        for m in t:
            name = os.path.basename(m.name)
            if m.isfile() and name in text:
                if i % n == k:
                    add('read', name[:-4], sound(t.extractfile(m).read()), text[name])
                i += 1
    os.remove(tgz)
    cols = ['audio', 'text', 'accent', 'rec_condition']
    for i, r in enumerate(table('leduckhai/VietMed/resolve/main/data/test-00000-of-00001.parquet', cols)):
        if i % 3 == 0 and i // 3 % n == k:
            add('care', i, sound(r['audio']['bytes']), r['text'], part=r['rec_condition'])
    for j in range(k, 14, n):                                                                 # 1 つ 400MB 台のファイルが 14 個。機械ごとに別のファイルを読む
        for i, r in enumerate(table(f'nguyendv02/ViMD_Dataset/resolve/main/data/test-{j:05d}-of-00014.parquet', ['audio', 'text', 'region'])):
            if i % 3 == 0:
                add('dialect', f'{j}_{i}', sound(r['audio']['bytes']), r['text'], part=r['region'])
    rng = np.random.default_rng(99)
    for j in range(200):
        y = augment.silence_chunk(rng)
        if j % n == k:
            add('silence', j, y, '')
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    open(out + '/list.txt', 'w').write('\n'.join(r['file'] for r in rows) + '\n')
    for s, c in collections.Counter(r['set'] for r in rows).items():
        print(s, c, '本 %.1f 分' % (sum(r['dur'] for r in rows if r['set'] == s) / 60))


def transducer(key: str, work: str):
    """sherpa-onnx の形で公開されているモデル。文を返す関数にする。"""
    import sherpa_onnx

    from asr.prep_data import download
    _, where, *files = MODELS[key]
    f = [download(HF + where + x, f'{work}/{key}_{i}{os.path.splitext(x)[1]}') for i, x in enumerate(files)]
    r = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f[0], decoder=f[1], joiner=f[2], tokens=f[3], num_threads=4, decoding_method='greedy_search')

    def hear(x):
        s = r.create_stream()
        s.accept_waveform(SR, x)
        r.decode_stream(s)
        return s.result.text
    return hear


def score(ref: str, hyp: str) -> dict:
    """1 本ごとの誤りの数（文は残さない）。"""
    want, got = vi_text.numbers(ref), collections.Counter(vi_text.numbers(hyp))
    return {**vi_text.errors(ref, hyp), 'wrote': int(bool(vi_text.norm(hyp))), 'numbers': len(want), 'numbers_ok': sum(min(c, got[x]) for x, c in collections.Counter(want).items())}


def hear(data: str, raw: str, tokenizer: str, out: str):
    from asr.whisper_app import Detokenizer, final_text
    rows, tok = json.load(open(data + '/list.json', encoding='utf-8')), Detokenizer(tokenizer)
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))}
    for r in rows:
        x = got[r['file']]
        r['got'] = {'app': {**score(r['ref'], final_text(tok, x)), 'ms': sum(int(v) for v in x[6].split(','))}}
    for key in MODELS:
        m, t0 = transducer(key, data), time.time()
        for r in rows:
            x, t = np.fromfile(r['file'], '<f4'), time.time()
            h = m(x)
            r['got'][key] = {**score(r['ref'], h), 'ms': round(1000 * (time.time() - t))}
        print(key, len(rows), '本', f'{time.time() - t0:.0f} 秒', flush=True)
    json.dump([{k: v for k, v in r.items() if k not in ('ref', 'file')} for r in rows], open(out, 'w'))


def report(files: list[str]):
    rows = [r for f in files for r in json.load(open(f))]
    rng = np.random.default_rng(0)

    def line(rs: list[dict], key: str) -> str:
        c = collections.Counter()
        for r in rs:
            c.update(r['got'][key])
        n, bad = c['n'], ('wrong', 'marks', 'tone', 'missing', 'extra')
        v = np.array([[sum(r['got'][key][b] for b in bad), r['got'][key]['n']] for r in rs], float)
        s = v[rng.integers(0, len(v), (1000, len(v)))].sum(1)
        lo, hi = np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5])
        return (f"語の誤り {100 * sum(c[b] for b in bad) / n:5.2f}%（{lo:.1f}〜{hi:.1f}）  別の語 {100 * c['wrong'] / n:.2f} 抜け {100 * c['missing'] / n:.2f} 余り {100 * c['extra'] / n:.2f} "
                f"字の記号だけ {100 * c['marks'] / n:.2f} 声調だけ {100 * c['tone'] / n:.2f}  数 {c['numbers_ok']}/{c['numbers']}  空 {len(rs) - c['wrote']}  1 本 {c['ms'] / len(rs):.0f} ms")

    for kind, name in SETS.items():
        rs = [r for r in rows if r['set'] == kind]
        print(f'== {name} {len(rs)} 本、{sum(r["dur"] for r in rs) / 60:.0f} 分')
        for k, v in NAMES.items():
            print(f'{v}: {line(rs, k)}')
        for part in sorted({r['part'] for r in rs if r.get('part')}):
            ps = [r for r in rs if r.get('part') == part]
            print(f'  {part} {len(ps)} 本: ' + ' / '.join(f"{k} {line(ps, k).split('（')[0].split()[-1]}" for k in NAMES))
    rs = [r for r in rows if r['set'] == 'silence']
    print(f'== 声の無い音 {len(rs)} 本に書いた本数: ' + ' / '.join(f"{v} {sum(r['got'][k]['wrote'] for r in rs)}" for k, v in NAMES.items()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep')
    for x in ('--shard', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('hear')
    for x in ('--data', '--raw', '--tokenizer', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.shard, a.out)
    elif a.cmd == 'hear':
        hear(a.data, a.raw, a.tokenizer, a.out)
    else:
        report(a.files)


if __name__ == '__main__':
    main()
