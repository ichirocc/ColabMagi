"""アプリが今使っているネパール語の Whisper（Whisper_ne_v3）を、アプリの実行部のまま、学習の採否と同じ試験の音声で測る。

  python -m asr.whisper_app prep --shard 0/8 --out d          FLEURS test（採否の CER と同じ 726 本）と無音 400 本の、自分の分を作る
         --rl 場所  Stage 3 用データ（magi-asr-ne-rl の出力。非公開）があれば、介護の文・短い言葉・本物の環境音・日本語の声の試験も足す
  python -m asr.whisper_app run  --data d --bin 実行ファイル --model Whisper_ne --init Whisper_initializer.onnx --out d/raw.tsv
  python -m asr.whisper_app score --data d --raw d/raw.tsv --out s0.json    文に戻し、アプリの決まり（無音・壊れた字・長すぎ）を当てて数える
  python -m asr.whisper_app report s*.json --out whisper_ne_app.json        まとめ

発話ごとの文は出さない（確認用の試験は、見て直すと判定が甘くなる）。書き出すのは、発話ごとの誤りの数と字数だけ（後で新しいモデルと対で比べるため）。
アプリと違う所: 録音の区切り（VAD）を通さず 1 本を丸ごと渡す（29 秒を超える録音だけ、アプリの上限と同じ 29 秒までの、いちばん静かな所で切って渡し、
文をつなぐ）。同じ文の繰り返しを 1 つにする後段は通さない。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import subprocess
import sys
import tarfile

import numpy as np

from asr import augment, ne_numbers, prep_data as pd, textnorm

SR, NE = 16000, 50313            # <|ne|>
SILENT, UNSURE = 0.6, -1.0       # Recognizer.NO_SPEECH_THRESHOLD / LOGPROB_THRESHOLD


def parts(x: np.ndarray, longest: int = 29 * SR, step: int = SR * 3 // 10) -> list[np.ndarray]:
    """長い録音を、上限までの後ろ 1/3 でいちばん静かな所で切る（Whisper は 30 秒までしか聞けない）。"""
    out = []
    while len(x) > longest:
        a = longest * 2 // 3
        e = [float(np.mean(x[i:i + step] ** 2)) for i in range(a, longest - step, step // 3)]
        k = a + int(np.argmin(e)) * (step // 3) + step // 2
        out.append(x[:k])
        x = x[k:]
    return out + [x]


def prep(shard: str, out: str, rl: str = ''):
    import soundfile as sf
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    text = {}
    for line in open(pd.download(f'{pd.FLEURS}/test.tsv', out + '/test.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3:
            text[p[1]] = textnorm.normalize(p[2])
    tgz, rows, i = pd.download(f'{pd.FLEURS}/audio/test.tar.gz', out + '/test.tar.gz'), [], 0

    def add(name, x, ref, kind, **more):
        files = []
        for j, y in enumerate(parts(np.clip(x, -1, 1).astype('<f4'))):
            files.append(os.path.abspath(f'{out}/{kind}_{name}_{j}.f32'))
            y.tofile(files[-1])
        rows.append({'files': files, 'id': name, 'set': kind, 'ref': ref, 'dur': round(len(x) / SR, 3), **more})

    with tarfile.open(tgz) as t:             # prep_data.fleurs と同じ選び方（wav で、文があるもの）
        for m in t:
            name = os.path.basename(m.name)
            if m.isfile() and name.endswith('.wav') and text.get(name):
                if i % n == k:
                    x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')
                    add(name[:-4], pd.to16k(x, sr), text[name], 'fleurs')
                i += 1
    os.remove(tgz)
    rng = np.random.default_rng(99)          # prep_data.build_eval_silence と同じ 400 本
    for j in range(400):
        y = augment.silence_chunk(rng)
        if j % n == k:
            add(f'{j:03d}', y, '', 'silence')
    for kind, f in (('care', 'eval_care2'), ('short', 'eval_short'), ('noise', 'eval_noise'), ('foreign', 'eval_foreign')) if rl else ():
        for j, line in enumerate(open(f'{rl}/manifests/{f}.jsonl', encoding='utf-8')):
            if j % n == k:
                e = json.loads(line)
                with open(f"{rl}/shards/{e['shard']}", 'rb') as g:
                    g.seek(e['off'])
                    x, sr = sf.read(io.BytesIO(g.read(e['len'])), dtype='float32')
                add(f'{j:04d}', pd.to16k(x, sr), textnorm.repair(e.get('text') or ''), kind, side=e['side'])
    if not k:                                # 使用メモリを見るための 5・10・29 秒の声
        v = np.concatenate([np.fromfile(f, '<f4') for r in rows if r['set'] == 'fleurs' for f in r['files']][:12])
        for sec in (5, 10, 29):
            v[:sec * SR].tofile(f'{out}/mem_{sec}.f32')
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    open(out + '/list.txt', 'w').write('\n'.join(f for r in rows for f in r['files']) + '\n')
    print('FLEURS test', i, '本のうち', {kind: sum(r['set'] == kind for r in rows) for kind in ('fleurs', 'silence', 'care', 'short', 'noise', 'foreign')}, '本')


class Detokenizer:
    """番号の並びを文に戻す（Whisper の語彙はバイトの切れ端。1 バイトを 1 文字に置き換えて書いてある）。"""

    def __init__(self, path: str):
        shown = [*range(33, 127), *range(161, 173), *range(174, 256)]        # そのままの字で書いてあるバイト。残りは 256 から順に
        self.byte = {chr(b): b for b in shown} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in shown)}
        self.piece = {i: p for p, i in json.load(open(path, encoding='utf-8'))['model']['vocab'].items() if i < 50257}    # 50257 から先は印

    def __call__(self, ids: list[int]) -> str:
        return bytes(self.byte[c] for i in ids for c in self.piece.get(i, '')).decode('utf-8', errors='replace')


def final_text(tok, x: list[str]) -> str:
    """Recognizer の、ネパール語 1 言語のときの決まり。"""
    ids = [int(t) for t in x[1].split(',') if t]
    score, no_speech, hit = float(x[2]) / max(1, int(x[3])), float(x[4]), x[5] == '1'
    s = tok(ids).strip()
    if (no_speech > SILENT and score < UNSURE) or hit or '\ufffd' in s:
        return ''
    return s.replace('...', '')


def score(data: str, raw: str, out: str, tokenizer: str):
    tok = Detokenizer(tokenizer)
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))}
    res = []
    for r in json.load(open(data + '/list.json', encoding='utf-8')):
        xs = [got[f] for f in r['files']]
        hyp = textnorm.normalize(' '.join(final_text(tok, x) for x in xs))
        d, n = textnorm.cer_counts(r['ref'], hyp)
        da, na = textnorm.cer_counts(ne_numbers.normalize(r['ref']), ne_numbers.normalize(hyp))
        hits = [h for _, h in textnorm.term_hits_v2(r['ref'], hyp)] if r['set'] == 'care' else []
        res.append({'id': r['id'], 'set': r['set'], 'side': r.get('side', ''), 'dur': r['dur'], 'd': d, 'n': n, 'da': da, 'na': na, 'chars': len(hyp),
                    'terms': [sum(hits), len(hits)], 'exact': int(hyp == r['ref']),
                    'hit': max(int(x[5]) for x in xs), 'ms': [sum(int(x[6].split(',')[i]) for x in xs) for i in range(4)]})
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def report(files: list[str], out: str):
    rows = sorted((r for f in files for r in json.load(open(f))), key=lambda r: (r['set'], r['id']))
    fl, sil = [r for r in rows if r['set'] == 'fleurs'], [r for r in rows if r['set'] == 'silence']
    print('本数', len(fl), len(sil))
    cer = lambda rs, a='d', b='n': 100 * sum(r[a] for r in rs) / max(1, sum(r[b] for r in rs))  # noqa: E731
    rng = np.random.default_rng(0)
    for name, a, b in (('文字の誤り率（学習の採否と同じ数え方）', 'd', 'n'), ('文字の誤り率（アプリで見える形、数字はアラビア数字）', 'da', 'na')):
        v = np.array([[r[a], r[b]] for r in fl], float)
        i = rng.integers(0, len(fl), (2000, len(fl)))
        q = 100 * v[i, 0].sum(1) / v[i, 1].sum(1)
        print(f'{name}: {cer(fl, a, b):.2f}%（95% の幅 {np.percentile(q, 2.5):.2f}〜{np.percentile(q, 97.5):.2f}）')
    for lo, hi in ((0, 8), (8, 12), (12, 20), (20, 29), (29, 1e9)):
        rs = [r for r in fl if lo <= r['dur'] < hi]
        if rs:
            print(f'  {lo}〜{hi if hi < 1e8 else ""} 秒 {len(rs)} 本: {cer(rs):.2f}%')
    print('何も書かなかった FLEURS', sum(not r['chars'] for r in fl), '本、上限まで書いた', sum(r['hit'] for r in fl), '本')
    print(f"無音・雑音だけの音に何か書いた: {sum(r['chars'] > 0 for r in sil)} / {len(sil)}（{100 * sum(r['chars'] > 0 for r in sil) / max(1, len(sil)):.1f}%）")
    # 採否と同じく、確認側の数字で比べる（探索側は対策を考えるときに中身を見てよい側）。誤り率は、アプリで見える形で数える
    for side, name in (('confirm', '確認側'), ('explore', '探索側')):
        care, short, noise, foreign = ([r for r in rows if r['set'] == x and r['side'] == side] for x in ('care', 'short', 'noise', 'foreign'))
        if care:
            t = np.array([r['terms'] for r in care], float)
            q = t[rng.integers(0, len(t), (2000, len(t)))].sum(1)
            print(f'{name}: 介護の用語が正しい {100 * t[:, 0].sum() / t[:, 1].sum():.1f}%（{t[:, 1].sum():.0f} 語、95% の幅 '
                  f'{np.percentile(100 * q[:, 0] / q[:, 1], 2.5):.1f}〜{np.percentile(100 * q[:, 0] / q[:, 1], 97.5):.1f}）、介護の文の誤り率 {cer(care, "da", "na"):.1f}%（{len(care)} 本）')
            print(f'{name}: 短い言葉をそのまま書けた {100 * sum(r["exact"] for r in short) / len(short):.1f}%（{len(short)} 本）、誤り率 {cer(short, "da", "na"):.1f}%')
            print(f'{name}: 本物の環境音だけに何か書いた', f'{100 * sum(r["chars"] > 0 for r in noise) / len(noise):.1f}%（{len(noise)} 本）' if noise else '測れません（試験の音が 0 本）')
            if foreign:      # 2 言語で聞くとき、日本語の声をネパール語の文にしないか（置き換えの線には入れていない）
                print(f'{name}: 日本語の声に何か書いた {100 * sum(r["chars"] > 0 for r in foreign) / len(foreign):.1f}%（{len(foreign)} 本）')
    for lo, hi in ((4, 6), (9, 11), (18, 22)):
        ms = [r['ms'] for r in fl if lo <= r['dur'] < hi]
        if ms:
            print(f'  {lo}〜{hi} 秒の声 {len(ms)} 本、かかった時間の中央 {statistics.median(sum(m) for m in ms):.0f} ms'
                  f'（音の特徴 {statistics.median(m[0] for m in ms):.0f}、encoder {statistics.median(m[1] for m in ms):.0f}、準備 {statistics.median(m[2] for m in ms):.0f}、文字 {statistics.median(m[3] for m in ms):.0f}）')
    json.dump(rows, open(out, 'w'))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True); p.add_argument('--rl', default='')
    p = sub.add_parser('run')
    for x in ('--data', '--bin', '--model', '--init', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('score')
    for x in ('--data', '--raw', '--out', '--tokenizer'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+'); p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.shard, a.out, a.rl)
    elif a.cmd == 'run':
        sys.exit(subprocess.run([a.bin, a.model, a.init, str(NE), a.data + '/list.txt', a.out]).returncode)
    elif a.cmd == 'score':
        score(a.data, a.raw, a.out, a.tokenizer)
    else:
        report(a.files, a.out)


if __name__ == '__main__':
    main()
