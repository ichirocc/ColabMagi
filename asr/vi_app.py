"""VietASR（ベトナム語）を、アプリの実行部（asr/app_patches/for_app_vi を当てた rtranslator-native）で動かして確かめる: 元のプログラム（sherpa-onnx）と同じ文か、かかる時間、声の無い音に書かないか。

  python -m asr.vi_compare prep --shard 0/8 --out d          話し声（読み上げ・医療・方言）と、作った雑音
  python -m asr.vi_app sounds --shard 0/4 --out s             本物の物音
  （アプリの examples/zipformer_check が d と s の list.txt を聞いて app.tsv に、examples/whisper_ne_clips.rs が s/list.txt を聞いて s/whisper.tsv に書く）
  python -m asr.vi_app check --speech d --sounds s --tokenizer tokenizer.json --out r.json
  python -m asr.vi_app report r*.json

音はどれも評価にだけ使い、配らない（非商用のものがある）。記録に出すのは数字だけ。
物音は ESC-50・UrbanSound8K・WHAM!（喫茶店など。遠くの人の声が混じる）。アプリの「声があるか」の規則（zipformer.rs の voice）の重みを決めるのに使った音は外す。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import time

import numpy as np

from asr import vi_text
from asr.vi_compare import HF, SETS, SR, score, transducer

BENCH = HF + 'datasets/third-intelligence/asr-ja-noise-bench/resolve/v1.0/'
SOUNDS = {'esc50': '生活音・動物・機械など（ESC-50）', 'urbansound8k': '街の音（UrbanSound8K）', 'wham': '喫茶店など（WHAM!）', 'silence': '作った雑音'}
LENGTHS = (2, 4, 8, 15, 29)


def choose(rows: list[dict]) -> list[str]:
    """規則の重みを決めるのに使っていない物音。街の音からは、人の声が入る 2 種類（遊ぶ子ども・街角の音楽）も外す。"""
    by = collections.defaultdict(list)
    for r in rows:
        by[r['source']].append(r['file'])
    g = random.Random(3)
    used = {f for s, n in (('UrbanSound8K', 300), ('WHAM! noise', 150)) for f in g.sample(by[s], n)}
    home = [f for f in by['ESC-50'] if int(hashlib.md5(os.path.basename(f).split('-')[1].encode()).hexdigest(), 16) % 2]
    street = [f for f in by['UrbanSound8K'] if f not in used and os.path.basename(f).split('-')[1] not in ('2', '9')]
    cafe = [f for f in by['WHAM! noise'] if f not in used]
    g = random.Random(11)
    return home + g.sample(street, 400) + g.sample(cafe, 200)


def sounds(shard: str, out: str):
    import soundfile as sf

    from asr.prep_data import download
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in choose([json.loads(x) for x in open(download(BENCH + 'data/noise.jsonl', out + '/noise.jsonl'), encoding='utf-8')])[k::n]:
        x, sr = sf.read(download(BENCH + f, out + '/t.flac'), dtype='float32')
        os.remove(out + '/t.flac')
        assert sr == SR, (f, sr)
        name = os.path.abspath(f'{out}/{len(rows)}.f32')
        x[:8 * SR].astype('<f4').tofile(name)
        rows.append({'file': name, 'set': f.split('/')[1], 'dur': round(min(len(x), 8 * SR) / SR, 2)})
    json.dump(rows, open(out + '/list.json', 'w'))
    open(out + '/list.txt', 'w').write('\n'.join(r['file'] for r in rows) + '\n')
    print(collections.Counter(r['set'] for r in rows))


def table(path: str) -> dict[str, list[str]]:
    return {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(path, encoding='utf-8'))}


def check(speech: str, noise: str, tokenizer: str, out: str):
    from asr.whisper_app import Detokenizer, final_text
    tok, whisper, hear, res = Detokenizer(tokenizer), table(noise + '/whisper.tsv'), transducer('zza', speech), []
    for d in (speech, noise):
        app = table(d + '/app.tsv')
        for r in json.load(open(d + '/list.json', encoding='utf-8')):
            _, text, _, ms, dropped = app[r['file']]
            t = time.time()
            ref = hear(np.fromfile(r['file'], '<f4'))
            x = {'set': r['set'], 'dur': r['dur'], 'ms': int(ms), 'ref_ms': round(1000 * (time.time() - t)), 'same': int((text or dropped).upper() == ref.upper()),
                 'wrote': int(bool(vi_text.norm(text))), 'dropped': int(bool(dropped))}
            if r['set'] in SETS:
                x.update(app=score(r['ref'], text), org=score(r['ref'], ref))
            if r['file'] in whisper:
                w = whisper[r['file']]
                x.update(whisper=int(bool(vi_text.norm(final_text(tok, w)))), whisper_ms=sum(int(v) for v in w[6].split(',')))
            res.append(x)
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def report(files: list[str]):
    rows = [r for f in files for r in json.load(open(f))]
    print(f"元のプログラムと同じ文: {sum(r['same'] for r in rows)}/{len(rows)} 本")
    wrong = lambda rs, k: 100 * sum(r[k][b] for r in rs for b in ('wrong', 'marks', 'tone', 'missing', 'extra')) / sum(r[k]['n'] for r in rs)
    for s, name in SETS.items():
        rs = [r for r in rows if r['set'] == s]
        if not rs:
            continue
        print(f"{name} {len(rs)} 本: 語の誤り アプリの実行部 {wrong(rs, 'app'):.2f}%、元のプログラム {wrong(rs, 'org'):.2f}%、声が無いとして消した {sum(r['dropped'] for r in rs)} 本")
    print('1 本にかかる時間（ms）: 声の長さ / 本数 / アプリの実行部 / 元のプログラム')
    for a, b in zip((0,) + LENGTHS, LENGTHS):
        rs = [r for r in rows if a <= r['dur'] < b]
        if rs:
            print(f"  {a}〜{b} 秒  {len(rs)}  {np.mean([r['ms'] for r in rs]):.0f}  {np.mean([r['ref_ms'] for r in rs]):.0f}")
    print('声の無い音に書いた本数: 規則を入れる前 / 後 / いまのアプリの Whisper（同じ音）')
    for s, name in SOUNDS.items():
        rs = [r for r in rows if r['set'] == s]
        w = [r for r in rs if 'whisper' in r]
        print(f"  {name} {len(rs)} 本: {sum(r['wrote'] or r['dropped'] for r in rs)} / {sum(r['wrote'] for r in rs)} / "
              + (f"{sum(r['whisper'] for r in w)}   時間 {np.mean([r['ms'] for r in w]):.0f} ms、Whisper {np.mean([r['whisper_ms'] for r in w]):.0f} ms" if w else '—'))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('sounds')
    for x in ('--shard', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('check')
    for x in ('--speech', '--sounds', '--tokenizer', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'sounds':
        sounds(a.shard, a.out)
    elif a.cmd == 'check':
        check(a.speech, a.sounds, a.tokenizer, a.out)
    else:
        report(a.files)


if __name__ == '__main__':
    main()
