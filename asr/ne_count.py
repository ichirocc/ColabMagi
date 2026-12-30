"""血圧・体温・時刻・量など、ネパール語の数を、音声モデルが正しく書けるかを数える（前のモデル = アプリの Whisper と、公開した新しいモデルを、同じ音で）。

これまでの試験の音（asr/whisper_app.py の prep）には、数の言葉がほとんど無かった。数は、まちがえても文として読めてしまうので、ほかの誤りより危ない。
  合成の声   say() の文（一般的な言い方。個人のものは入れない）を、無料の声 2 種（Piper）で。学習に使っていない話者と、使った話者を 1 本ずつ
  本物の声   公開の読み上げ（FLEURS dev・test）のうち、数が出てくる録音
どちらも、前 1 秒・後ろ 0.7 秒の静かな間を付ける（アプリの切り出しに近い形）。比べるのは、アプリが翻訳に渡す形（数の言葉 → アラビア数字）にした後の数の並び。

  python -m asr.ne_count prep --shard 0/8 --out d
  python -m asr.ne_count hear --data d --raw d/raw.tsv --tokenizer tokenizer.json --out n0.json     raw.tsv = whisper_ne_clips の出力
  python -m asr.ne_count hear --data d --new 候補のモデルの場所 --out n0.json      まだ公開していない候補を、いまアプリに入っているモデルと比べる（asr-parakeet-app.yml）
  python -m asr.ne_count report n*.json
"""
from __future__ import annotations

import argparse
import io
import json
import re
import tarfile

import numpy as np

from asr import ne_numbers as nn

SR = 16000
WORD = {0: 'शून्य'}
for _w, _v in nn.SMALL + nn.WORDS:
    WORD.setdefault(_v, _w)
VALUE = {w: str(v) for w, v in nn.SMALL + nn.WORDS + nn.FORMS} | {'सय': '100', 'हजार': '1000', 'लाख': '100000', 'शून्य': '0'}
SMALL_UNIT = re.compile(r'^(एक|दुई|दुइ|तीन|तिन|चार|पाँच|सात|आठ|नौ|दस|दश)(वटा|ओटा|जना|पटक|वर्ष|औँ|औं|दिन)')
HOW = {'whisper': '前のモデル（Whisper）', 'ne': '新しいモデル', 'ctc': '新しいモデルのもう 1 つの出力（CTC）', 'new': '候補'}


def words(n: int) -> str:
    """数を、ふつうの言い方で。"""
    out = []
    for size, name in ((1000, 'हजार'), (100, 'सय')):
        if n >= size:
            out += [WORD[n // size], name]
            n %= size
    return ' '.join(out + ([WORD[n]] if n or not out else []))


def say() -> list[tuple[str, str]]:
    """(種類, 文)。介護でよく言う形。"""
    w, p = words, []
    for a in range(90, 181, 2):
        p.append(('血圧', f'रक्तचाप {w(a)} र {w(a // 2 + 7)} छ'))
    for t in range(350, 405):
        p.append(('体温（小数あり）', f'ज्वरो {w(t // 10)} दशमलव {w(t % 10)} डिग्री छ'))
    p += [('体温（小数なし）', f'ज्वरो {w(n)} डिग्री छ') for n in range(35, 42)]
    p += [('酸素', f'अक्सिजन {w(n)} प्रतिशत छ') for n in range(80, 100)]
    p += [('脈', f'नाडी {w(n)} छ') for n in range(50, 121)]
    p += [('体重', f'तौल {w(n)} किलो छ') for n in range(30, 100)]
    p += [('体重（小数あり）', f'तौल {w(n)} दशमलव {w(n % 9 + 1)} किलो छ') for n in range(35, 90, 2)]
    for n in (5, 10, 20, 25, 50, 75, 100, 120, 150, 200, 250, 300, 400, 500, 600, 750, 1000, 1200, 1500, 2000):
        p += [('量', f'{w(n)} मिलिग्राम दिनुहोस्'), ('量', f'{w(n)} मिलिलिटर पानी पिउनुभयो')]
    no6 = lambda *a: [n for n in range(*a) if n != 6]  # noqa: E731  6（छ）は「です」と同じ字で、アプリも数字に直さない
    p += [('時刻', f'बिहान {w(n)} बजे आउनुहोस्') for n in no6(1, 13)]
    p += [('時刻', f'{w(h)} बजेर {w(m)} मिनेट भयो') for h in no6(1, 13) for m in (5, 20, 45)]
    p += [('回数・個数', f'{w(n)} पटक') for n in no6(1, 31)] + [('回数・個数', f'{w(n)} वटा चक्की दिनुहोस्') for n in no6(1, 21)]
    p += [('日付', f'{w(n)} गते आउनुहोस्') for n in no6(1, 33)]
    p += [('部屋の番号', f'कोठा नम्बर {w(n)}') for n in (*range(101, 121), *range(201, 221), *range(301, 311))]
    return p + [('数だけ', w(n)) for n in no6(1, 101)]


def numbers(text: str) -> list[str]:
    """アプリが翻訳に渡す形にして、数だけを順に取り出す。「130/80」は 2 つの数として見る。文の終わりの छ（です）は数えない。"""
    out = []
    for x in re.split(r'[\s।?!/]+', nn.normalize(re.sub(r'(?<=\d),(?=\d)', '', text))):
        x = x.strip(',')
        m = re.match(r'\d+(?:[.:]\d+)?', x) or SMALL_UNIT.match(x)
        if m:
            out.append(VALUE.get(m[1], m[1]) if m.re is SMALL_UNIT else m[0])
        elif x in VALUE and x != 'छ':
            out.append(VALUE[x])
    return out


def prep(shard: str, out: str):
    import os
    import random
    import tempfile

    import soundfile as sf

    from asr import augment, prep_data as pd
    from asr.ne_input import room
    pd.PIPER_VOICES = {k: v for k, v in pd.PIPER_VOICES.items() if k != 'google-x_low'}     # 息を伴う音が出ない声は使わない
    k, n = map(int, shard.split('/'))
    rows, tmp = [], tempfile.mkdtemp()
    voices = pd.piper_voices(tmp)

    def add(x, kind, ref, **more):
        f = f'{out}/{k}_{len(rows)}.f32'
        room(np.asarray(x, np.float32), len(rows)).astype('<f4').tofile(f)
        rows.append({'file': f, 'kind': kind, 'ref': ref, 'dur': round(len(x) / SR, 2), **more})

    os.makedirs(out, exist_ok=True)
    for i, (kind, text) in enumerate(say()):
        r = random.Random(i)                                                                # どの機械でも同じ声と言い方になるように
        for name, spk in (('google-medium', r.choice(sorted(pd.HELDOUT_TTS_SPEAKERS))), r.choice([('google-medium', r.randrange(16)), ('chitwan-medium', None)])):
            style = r.choice(['natural', 'busy_fast', 'gentle', 'slightly_hurried'])
            if i % n == k:
                add(augment.trim_silence(pd.tts_one(voices[name][0], spk, text, pd.STYLES[style])), kind, text, new=spk in pd.HELDOUT_TTS_SPEAKERS)
    j = 0
    for split in ('dev', 'test'):
        want = {}
        for line in open(pd.download(f'{pd.FLEURS}/{split}.tsv', f'{tmp}/{split}.tsv'), encoding='utf-8'):
            p = line.rstrip('\n').split('\t')
            if numbers(p[2]):
                want[p[1]] = p[2]
        with tarfile.open(pd.download(f'{pd.FLEURS}/audio/{split}.tar.gz', f'{tmp}/{split}.tar.gz')) as t:
            for m in t:
                name = m.name.split('/')[-1]
                if name in want:
                    j += 1
                    if j % n == k:
                        x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')
                        if len(x) < 27 * sr:                                                # Whisper が 1 回で聞ける長さ
                            add(pd.to16k(x, sr), '読み上げ（本物の声）', want[name], new=True)
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    open(out + '/list.txt', 'w').write('\n'.join(r['file'] for r in rows) + '\n')
    print(len(rows), '本')


def hear(data: str, out: str, raw: str = '', tokenizer: str = '', new: str = ''):
    from asr.ja_compare import NE_MODEL, Parakeet
    from asr.whisper_app import Detokenizer, final_text
    m, tok, cand = Parakeet('ne_model', NE_MODEL), Detokenizer(tokenizer) if raw else None, Parakeet(new) if new else None
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))} if raw else {}
    rows, blank = json.load(open(data + '/list.json', encoding='utf-8')), m.c['blank']
    for r in rows:
        f = r.pop('file')
        x = np.concatenate([np.fromfile(f, '<f4'), np.zeros(SR // 2, np.float32)])                      # アプリと同じく、後ろに 0.5 秒足す
        if raw:
            r['whisper'] = final_text(tok, got[f])
        if cand:
            r['new'] = cand.text(i for i, _ in cand.decode(cand.encode(cand.mel(x))))
        e = m.encode(m.mel(x))
        r['ne'], r['score'] = m.text(i for i, _ in m.decode(e)), round(m.score, 3)
        k = m.ctc(e[0].T).argmax(1)
        r['ctc'] = m.text(int(k[j]) for j in range(len(k)) if k[j] != blank and (not j or k[j] != k[j - 1]))
    json.dump(rows, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本')


def report(files: list[str]):
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    print(len(rows), '本。数の並びがぜんぶ正しい割合（ちがう数になった / 数が消えた・言葉がくずれた）')
    ref = [numbers(r['ref']) for r in rows]
    how = {h: n for h, n in HOW.items() if rows and all(h in r for r in rows)}

    def line(name, pick):
        t = [f'{name}（{len(pick)} 本）']
        for h in how:
            g = [(numbers(rows[i][h]), ref[i]) for i in pick]
            bad = [x for x, y in g if x != y]
            t.append(f'{100 - 100 * len(bad) / max(1, len(g)):5.1f}%（{sum(map(bool, bad))} / {sum(not x for x in bad)}）')
        print(' | '.join(t))
    print('種類 | ' + ' | '.join(how.values()))
    for kind in dict.fromkeys(r['kind'] for r in rows):
        line(kind, [i for i, r in enumerate(rows) if r['kind'] == kind])
    line('合成の声 全部', [i for i, r in enumerate(rows) if '本物' not in r['kind']])
    line('合成の声 学習に使っていない話者', [i for i, r in enumerate(rows) if '本物' not in r['kind'] and r['new']])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True)
    p = sub.add_parser('hear')
    for x in ('--data', '--out'):
        p.add_argument(x, required=True)
    for x in ('--raw', '--tokenizer', '--new'):
        p.add_argument(x, default='')
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.shard, a.out)
    elif a.cmd == 'hear':
        hear(a.data, a.out, a.raw, a.tokenizer, a.new)
    else:
        report(a.files)


if __name__ == '__main__':
    main()
