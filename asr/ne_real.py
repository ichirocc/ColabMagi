"""ネパール語の音声モデルを、本物の声だけで比べる: アプリの前のモデル（Whisper）、公開した新しいモデル、学習する前の IndicConformer と、外の公開モデルの結果。

これまでの試験は、読み上げ（FLEURS）と合成の声だけで、ふだんの会話が無かった。次の公開の録音を足す。
  read     読み上げ。FLEURS test のうち数字の無い 586 本。AI Lab（ネパール）が、同じ音での 7 つのモデルの結果を公開しているので、それも同じ数え方で並べる
  talk     本物の会話。Indic DiarBench のネパール語（CC BY 4.0、人が直した文）を、話者の区切りで切ったもの。声の重なりが 3 割を超える所と、聞き取れない印のある所は除く。
           英単語は「डेली(daily)」のように両方の字で書いてあるので、英語まじりの言葉をデーヴァナーガリーで正しく書けるかも数えられる
  number   0〜100 の数を 11 人が 1 つずつ言ったもの（Bibek1129/nepali-number-speech-to-text、Apache-2.0。音を変えて増やした分は使わない）

  python -m asr.ne_real prep --out ev
  python -m asr.ne_real shard --ev ev --shard 0/4 --out d                   その機械の分を、アプリの実行部が読む形にする
  python -m asr.ne_real hear --data d --raw d/raw.tsv --tokenizer tokenizer.json --base 学習前のモデルの場所 --out n0.json
  python -m asr.ne_real hear --data d --new 候補のモデルの場所 --out n0.json      まだ公開していない候補を、いまアプリに入っているモデルと比べる（asr-parakeet-app.yml）
  python -m asr.ne_real report --ev ev n*.json

記録に出すのは数字だけ。音は、次のジョブへ渡すだけで配らない。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re

import numpy as np

from asr import ne_numbers, textnorm

SR = 16000
HF = 'https://huggingface.co/datasets/'
MINE = {'whisper': 'アプリの前のモデル（Whisper_ne_v3）', 'ne': 'いまアプリに入っているモデル', 'base': '学習する前の IndicConformer', 'new': '候補'}
OTHERS = {'sravaani_zeroshot': 'SraVaani-1.0（4.5 億）', 'sravaani_finetuned_12ep': 'SraVaani 英語まじり版', 'whisper_zeroshot': 'Whisper large-v3-turbo（8.1 億）',
          'whisper_finetuned': 'Whisper turbo 英語まじり版', 'indicconformer_zeroshot': 'IndicConformer（AI Lab の計測）', 'indicconformer_finetuned': 'IndicConformer 英語まじり版'}
SHORT = (0, 1), (1, 1.5), (1.5, 2)         # 短い返事を分ける長さ（秒）
ENGLISH = re.compile(r'([\u0900-\u097f]+)\s*\(\s*([A-Za-z][A-Za-z \'-]*)\)')


def clean(s: str) -> str:
    """DiarBench の文から、英語のつづりと、笑い声などの印を外す。英語から来た言葉の語尾は、2 とおりに書いてある。
      अर्थ(Earth)-मा       語尾はかっこのうしろだけ → 付ける（अर्थमा。12-24 まで 2 語に割れていた）
      पार्टीहरू(parties)-हरू   語尾はもう付いていて、かっこのうしろは繰り返し → 1 回にする（12-27 まで「पार्टीहरू हरू」になり、正しく書いた所を 173 か所
                          誤りに数えていた。どのモデルの会話の誤りも、1 点あまり多く出ていた）"""
    s = re.sub(r'([\u0900-\u097f]+)\s*\([^)]*\)\s*-\s*([\u0900-\u097f]+)', lambda m: m[1] if m[1].endswith(m[2]) else m[1] + m[2], s)
    s = re.sub(r'\([^)]*\)\s*-\s*(?=[\u0900-\u097f])', '', s)
    return ' '.join(re.sub(r'<[^>]*>', ' ', re.sub(r'\([^)]*\)', ' ', s)).split())


def turns(rec: list[dict]):
    """(始め, 終わり, 文, 英語から来た言葉)。ほかの人の声が 3 割を超えて重なる所は、だれの言葉を書くべきか決まらないので使わない。"""
    for i, s in enumerate(rec):
        a, b, t = s['start_time'], s['end_time'], s['transcript']
        over = sum(max(0, min(x['end_time'], b) - max(x['start_time'], a)) for j, x in enumerate(rec) if j != i)
        if 0.7 <= b - a <= 28 and over <= 0.3 * (b - a) + 0.05 and '<unint' not in t and clean(t):
            yield a, b, clean(t), [m[0] for m in ENGLISH.findall(t)]


def prep(out: str):
    import pyarrow.parquet as pq
    import soundfile as sf

    from asr.prep_data import download, to16k
    os.makedirs(out + '/wav', exist_ok=True)
    rows = []

    def add(kind, x, ref, **more):
        f = f'{out}/wav/{kind}_{len(rows)}.s16'
        (np.clip(x, -1, 1) * 32767).astype('<i2').tofile(f)
        rows.append({'file': f[len(out) + 1:], 'kind': kind, 'ref': ref, 'dur': round(len(x) / SR, 2), **more})

    def sound(b):
        x, sr = sf.read(io.BytesIO(b), dtype='float32')
        return to16k(x, sr)

    def table(url, name):
        f = pq.ParquetFile(download(HF + url, f'{out}/{name}.parquet'))
        for i in range(f.num_row_groups):
            yield from f.read_row_group(i).to_pylist()
        os.remove(f'{out}/{name}.parquet')

    for r in table('ailabpvtltd/nepali-english-codemix-asr-test-outputs/resolve/main/data/fleurs.parquet', 'fleurs'):
        add('read', sound(r['audio']['bytes']), r['reference'], others={k: r[k] for k in OTHERS})
    for r in table('sarvamai/indic-diarbench/resolve/main/Nepali/test-00000-of-00001.parquet', 'diar'):
        x, rec = sound(r['audio']['bytes']), r['annotated_transcript']
        for a, b, t, eng in turns(json.loads(rec) if isinstance(rec, str) else rec):
            add('talk', x[int(a * SR):int(b * SR)], t, english=eng, rec=r['sample_id'])
    for r in table('Bibek1129/nepali-number-speech-to-text/resolve/main/data/train-00000-of-00001.parquet', 'number'):
        m = re.fullmatch(r'data/(\d+)_(\d+)\.mp3', r['file_name'])
        if m and int(m[1]) <= 10:
            add('number', sound(r['audio']['bytes']), r['transcript'], who=int(m[1]))
    # 本物の電話の会話（NepTel 0.2、8 kHz、Ampixa Labs と InfoBayAI、CC BY 4.0。測るだけで、学習には使わない決まりのもの）
    refs = json.load(open(download('https://raw.githubusercontent.com/Ampixa/rani-asr/HEAD/benchmark/references.json', f'{out}/neptel.json'), encoding='utf-8'))
    for r in refs['segments']:
        with open(download(f"{HF}ampixa/neptel/resolve/main/v0.2/audio/{r['seg']}", f'{out}/x.wav'), 'rb') as f:
            add('phone', sound(f.read()), r['reference'], call=r['stratum'])
        os.remove(f'{out}/x.wav')
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    for k, v in collections.Counter(r['kind'] for r in rows).items():
        print(k, v, '本 %.1f 分' % (sum(r['dur'] for r in rows if r['kind'] == k) / 60))


def shard(ev: str, part: str, out: str):
    from asr.ne_input import room
    k, n = map(int, part.split('/'))
    os.makedirs(out, exist_ok=True)
    rows = json.load(open(ev + '/list.json', encoding='utf-8'))
    mine = []
    for i, r in enumerate(rows):
        if i % n == k and r['dur'] < 27:                          # Whisper が 1 回で聞ける長さ
            f = f'{out}/{i}.f32'
            room(np.fromfile(f"{ev}/{r['file']}", '<i2').astype(np.float32) / 32768, i).astype('<f4').tofile(f)      # 前後の静かな間（アプリの切り出しに近い形）
            mine.append({'i': i, 'file': f})
    json.dump(mine, open(out + '/list.json', 'w'))
    open(out + '/list.txt', 'w').write('\n'.join(r['file'] for r in mine) + '\n')
    print(len(mine), '本')


def hear(data: str, out: str, raw: str = '', tokenizer: str = '', base: str = '', new: str = ''):
    from asr.ja_compare import NE_MODEL, Parakeet
    from asr.whisper_app import Detokenizer, final_text
    tok, got = Detokenizer(tokenizer) if raw else None, {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))} if raw else {}
    m = {'ne': Parakeet('ne_model', NE_MODEL), **{k: Parakeet(d) for k, d in (('base', base), ('new', new)) if d}}
    res = []
    for r in json.load(open(data + '/list.json')):
        x = np.concatenate([np.fromfile(r['file'], '<f4'), np.zeros(SR // 2, np.float32)])      # アプリと同じく、後ろに 0.5 秒足す
        h = {'whisper': final_text(tok, got[r['file']])} if raw else {}
        for k, v in m.items():
            h[k] = v.text(i for i, _ in v.decode(v.encode(v.mel(x))))
        res.append({'i': r['i'], **h})
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(res), '本')


# ---- report ----
def form(s: str) -> str:
    """比べる形: 数はアラビア数字（アプリが翻訳に渡す形）、句読点なし。"""
    return ne_numbers.comparable(textnorm.normalize(s))


def said(s: str) -> str:
    """数を 1 つだけ言った録音の比べる形。100 は सय だけ、0 は सुन्ने と言う人が多い。"""
    same = {'सय': '100', 'एकसय': '100', **dict.fromkeys(('शून्य', 'शुन्य', 'सुन्य', 'सुन्ने', 'सून्य', 'जिरो', '0'), '0')}
    s = form(s).replace(' ', '')
    return same.get(s, s)


def distance(a, b) -> int:
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def report(ev: str, files: list[str]):
    rows = json.load(open(ev + '/list.json', encoding='utf-8'))
    for f in files:
        for r in json.load(open(f, encoding='utf-8')):
            rows[r['i']].update({k: r[k] for k in MINE if k in r})
    rows = [r for r in rows if 'ne' in r]
    mine = {k: n for k, n in MINE.items() if rows and all(k in r for r in rows)}
    rng = np.random.default_rng(0)

    def rate(rs, pick):
        """語の誤り率、文字の誤り率、何も書かなかった本数、語の誤り率の 95% の幅。"""
        w, c, empty = [], [], 0
        if not rs:
            return '—'
        for r in rs:
            a, b = form(r['ref']), form(pick(r))
            w.append((distance(a.split(), b.split()), len(a.split())))
            a, b = a.replace(' ', ''), b.replace(' ', '')
            c.append((distance(a, b), len(a)))
            empty += not b
        w, c = np.array(w, float), np.array(c, float)
        i = rng.integers(0, len(rs), (1000, len(rs)))
        q = 100 * w[i, 0].sum(1) / w[i, 1].sum(1)
        return f'語 {100 * w[:, 0].sum() / w[:, 1].sum():5.1f}%（{np.percentile(q, 2.5):.1f}〜{np.percentile(q, 97.5):.1f}） 文字 {100 * c[:, 0].sum() / c[:, 1].sum():5.1f}%  空 {empty}'

    for kind, name in (('read', '読み上げ（数字の無い FLEURS）'), ('talk', '本物の会話（DiarBench）')):
        rs = [r for r in rows if r['kind'] == kind]
        print(f'== {name} {len(rs)} 本、{sum(r["dur"] for r in rs) / 60:.0f} 分')
        for k, n in mine.items():
            print(f'{n}: {rate(rs, lambda r: r[k])}')
        if 'new' in mine:
            v = []
            for r in rs:
                a = form(r['ref']).split()
                v.append((distance(a, form(r['new']).split()) - distance(a, form(r['ne']).split()), len(a)))
            v = np.array(v, float)
            q = v[rng.integers(0, len(v), (4000, len(v)))].sum(1)
            q = np.percentile(100 * q[:, 0] / q[:, 1], [2.5, 97.5])
            print(f'候補といまのモデルの差: {100 * v[:, 0].sum() / v[:, 1].sum():+.1f} 点（95% の幅 {q[0]:+.1f}〜{q[1]:+.1f}）')
        for k, n in OTHERS.items() if kind == 'read' else ():
            print(f'  {n}: {rate(rs, lambda r: r["others"][k])}')
    talk = [r for r in rows if r['kind'] == 'talk']
    for name, pick in (('英語から来た言葉がある', lambda r: r['english']), ('英語から来た言葉が無い', lambda r: not r['english']),
                       ('3 秒より短い', lambda r: r['dur'] < 3), ('3〜8 秒', lambda r: 3 <= r['dur'] < 8), ('8 秒以上', lambda r: r['dur'] >= 8)):
        rs = [r for r in talk if pick(r)]
        print(f'会話のうち、{name} {len(rs)} 本: ' + ' / '.join(f"{k} {rate(rs, lambda r: r[k])}" for k in mine))
    for lo, hi in SHORT:                                          # हो、हजुर などの短い返事。何も書かないことが多い
        rs = [r for r in talk if lo <= r['dur'] < hi]
        print(f'短い会話 {lo:g}〜{hi:g} 秒 {len(rs)} 本: ' + ' / '.join(f"{k} 何か書けた {sum(bool(form(r[k])) for r in rs)}、正しい {sum(form(r[k]) == form(r['ref']) for r in rs)}" for k in mine))
    eng = [(w, r) for r in talk for w in map(textnorm.normalize, r['english'])]
    words = sum(len(form(r['ref']).split()) for r in talk)
    print(f'会話の {words} 語のうち、英語から来た言葉は {len(eng)}（{100 * len(eng) / max(1, words):.1f}%）')
    for k, n in mine.items():
        near = lambda w, r: min((distance(w, x[:len(w) + 2]) for x in textnorm.normalize(r[k]).split()), default=99)  # noqa: E731
        print(f'  {n}: そのまま書けた {100 * sum(w in textnorm.normalize(r[k]) for w, r in eng) / max(1, len(eng)):.1f}%、'
              f'3 字に 1 字までの違いを許すと {100 * sum(near(w, r) <= max(1, len(w) // 3) for w, r in eng) / max(1, len(eng)):.1f}%')
    num = [r for r in rows if r['kind'] == 'number']
    print(f'== 本物の声の数（0〜100、{len(num)} 本）')
    for k, n in mine.items():
        by = collections.defaultdict(list)
        for r in num:
            by[r['who']].append(said(r[k]) == said(r['ref']))
        print(f"{n}: 正しい {100 * np.mean([x for v in by.values() for x in v]):.1f}%  人ごと {' '.join(f'{100 * np.mean(v):.0f}' for _, v in sorted(by.items()))}  空 {sum(not r[k].strip() for r in num)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--out', required=True)
    p = sub.add_parser('shard')
    for x in ('--ev', '--shard', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('hear')
    for x in ('--data', '--out'):
        p.add_argument(x, required=True)
    for x in ('--raw', '--tokenizer', '--base', '--new'):
        p.add_argument(x, default='')
    p = sub.add_parser('report'); p.add_argument('--ev', required=True); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.out)
    elif a.cmd == 'shard':
        shard(a.ev, a.shard, a.out)
    elif a.cmd == 'hear':
        hear(a.data, a.out, a.raw, a.tokenizer, a.base, a.new)
    else:
        report(a.ev, a.files)


if __name__ == '__main__':
    main()
