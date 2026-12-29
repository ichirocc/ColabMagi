"""数の言葉を増やす学習データ（血圧・体温・量・時刻など）と、数の正しさを測る評価セットを作る。Kaggle の CPU ノートブック（magi-asr-ne-extra）で、
long_clips.py の後に動かす。GPU 枠は使わない。

なぜ（12-23 に分かったこと。asr/ne_count.py）: 公開したモデルは、体温の小数を落とし（35.4 → 35）、100 を 10、40,000 を 4000 と書く。原因は 2 つ。
  1 正解文の数が、声と合っていなかった。小数点と桁区切りを空白にしていたので、「37.5」は「37 5」、「6,500」は「6 500」で学んでいた
    → textnorm.label で直す（保存済みの正解文は、読むときに直る）
  2 介護で言う数（血圧・体温・量）が、学習の声にほとんど無かった → ここで、無料の声に言わせて足す
正解文は「1 つの言葉に 1 つの数字」: एक सय बीस → १ सय २०、सैँतीस दशमलव पाँच → ३७ दशमलव ५。アプリの数の直し（NeNumberNormalizer）が 120、37.5 にする。

評価セット eval_count は ne_count.say() の文。学習の文とは言い回しが違い、学習に使っていない話者（16・17 番）が言う。
出力（--out に足す）: count/shards/*.bin、count/manifests/train_count.jsonl・eval_count.jsonl、count/count_report.json

  python asr/num_data.py --out OUT [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import ne_count, ne_numbers, textnorm  # noqa: E402

# 言い方が 2 つ以上ある数（表の綴りのほかに、ふだんの言い方）。声に渡す綴りなので、書き言葉として正しいかは問わない
ALSO = {10: 'दश', 20: 'बीस', 29: 'उनन्तिस', 39: 'उनन्चालिस', 40: 'चालीस', 41: 'एकचालिस', 42: 'बयालिस', 43: 'त्रिचालिस', 44: 'चौवालिस', 45: 'पैंतालिस',
        46: 'छयालिस', 47: 'सतचालिस', 48: 'अठचालिस', 53: 'त्रिपन', 54: 'चवन्न', 55: 'पचपन', 57: 'सत्ताउन्न', 58: 'अट्ठाउन्न', 59: 'उनान्साठी',
        62: 'बासट्ठी', 69: 'उनान्सत्तरी', 76: 'छिहत्तर', 80: 'अस्सी', 89: 'उनानब्बे', 91: 'एकानब्बे', 92: 'बयानब्बे', 93: 'त्रियानब्बे', 94: 'चौरानब्बे',
        95: 'पन्चान्नब्बे', 96: 'छयानब्बे', 97: 'सन्तानब्बे', 98: 'अन्ठानब्बे', 99: 'उनन्सय'}
WAYS = {0: ['शून्य']}
for _w, _v in ne_numbers.SMALL + ne_numbers.WORDS:
    WAYS.setdefault(_v, []).append(_w)
for _v, _w in ALSO.items():
    if _w not in WAYS[_v]:
        WAYS[_v].append(_w)

# {a} {b} = 数。種類ごとに (文, 数の選び方)
PRESSURE = ['ब्लड प्रेसर {a} बाई {b} छ', 'उहाँको प्रेसर {a} {b} आयो', 'माथिको प्रेसर {a} तलको {b}', 'आज बिहानको रक्तचाप {a} बाई {b} थियो', 'बीपी {a} र {b} रहेको छ',
            'प्रेसर {a} माथि गयो', 'रक्तचाप नाप्दा {a} आयो', 'तलको प्रेसर {b} मात्र छ', 'बीपी {a} {b}', 'प्रेसर अलि बढी छ {a} र {b}']
HEAT = ['उहाँको तापक्रम {a} छ', 'शरीरको तापक्रम {a} डिग्री पुग्यो', 'बिहान {a} डिग्री थियो', '{a} डिग्री ज्वरो आएको छ', 'ज्वरो नाप्दा {a} आयो', 'अहिले तापक्रम {a} डिग्री छ',
        'हिजो राति {a} सम्म पुगेको थियो', 'ज्वरो घटेर {a} डिग्री भयो', '{a} डिग्री', 'थर्मोमिटरमा {a} देखायो']
PART = {'{a} मिलिग्रामको औषधि': 20, '{a} लिटर पानी': 5, 'सुगर {a} आएको छ': 30, '{a} किलो घट्यो': 10, 'जम्मा {a} लिटर पिसाब भयो': 4, '{a} प्रतिशत': 100, 'अक्सिजन {a} लिटर दिनुहोस्': 12,
        'तौल {a} केजी भयो': 100, 'अहिलेको तौल {a}': 100, 'एचबी {a} छ': 17, 'बीएमआई {a}': 35}         # 数の上限
AMOUNT = ['{a} मिलिग्राम खुवाउनुहोस्', '{a} एमएल पिउनुभयो', 'पानी {a} मिलिलिटर दिनुभयो', '{a} मिली सुप खानुभयो', 'पिसाब {a} मिलिलिटर भयो', 'सुगर {a} छ', '{a} ग्राम भात खानुभयो',
          'इन्सुलिन {a} युनिट दिनुहोस्', '{a} क्यालोरी', '{a} मिटर हिँड्नुभयो', '{a} रुपैयाँ लाग्छ', 'जम्मा {a} जना छन्', '{a} पाइला हिँड्नुभयो', '{a} एमएल बाँकी छ']
BODY = ['उहाँ {a} वर्षको हुनुहुन्छ', 'उमेर {a} वर्ष', 'पल्स {a} छ', 'मुटुको चाल {a} छ', 'अक्सिजन {a} छ', 'एसपीओटू {a} प्रतिशत', 'तौल {a} किलो भयो', 'उचाइ {a} सेन्टिमिटर',
        '{a} प्रतिशत खानुभयो', 'सास एक मिनेटमा {a} पटक फेर्नुभयो', '{a} नम्बर कोठामा जानुहोस्', 'नम्बर {a}', '{a} नम्बर बेडको बिरामी']
CLOCK = ['{a} बजे उठ्नुभयो', 'राति {a} बजे औषधि दिनुहोस्', '{a} बजेर {b} मिनेटमा खाना', 'दिउँसो {a} बजेतिर आउँछु', '{b} मिनेट पर्खनुहोस्', '{a} घण्टा सुत्नुभयो', 'साढे {a} बजे', '{a} बजेदेखि काम सुरु हुन्छ']
COUNT = ['दिनको {a} पटक', '{a} वटा औषधि खानुभयो', '{a} दिनदेखि दिसा भएको छैन', '{a} चोटि उठ्नुभयो', '{a} हप्तापछि', '{a} महिना भयो', '{a} चम्चा खानुभयो', '{a} जना आउनुभयो',
         'शौचालय {a} पटक जानुभयो', '{a} चक्की', '{a} कप चिया', '{a} तारिखमा भेटौँ', 'पुस {a} गते', '{a} तला माथि']
BIG = ['{a} येन', 'महिनाको {a} येन', '{a} जना मानिस', 'मूल्य {a} रुपैयाँ', '{a} मिटर माथि', 'जम्मा {a}']
YEAR = ['सन् {a} मा', 'जन्म {a} साल', '{a} सालदेखि', '{a} सालमा आउनुभएको', 'सन् {a} देखि']
# 1 桁ずつ読む数（電話番号・番号）。12-29 に v2 が桁を落とすと分かった（IndicVoices の 252 か所で、全部の桁が合ったのは 81。元のモデルは 243。asr/ne_digits.py）。
# 正解文は 1 桁を 1 つの数字にし、空けて書く（९ ८ ३ ६）。アプリの数の直しが 9836 にまとめる
DIGITS = ['मेरो मोबाइल नम्बर {a} हो', 'फोन नम्बर {a}', 'उहाँको छोराको नम्बर {a} हो', 'यो नम्बरमा फोन गर्नुहोस् {a}', 'मेरो नम्बर {a} मा सम्पर्क गर्नुहोस्',
          'आइडी {a} हो', 'पिन {a}', 'खाता नम्बर {a}', 'कोड {a} राख्नुहोस्', 'बिरामीको नम्बर {a}', 'कार्ड नम्बर {a} हो', 'घरको फोन {a}',
          '{a} मा फोन गर्नुहोला', 'नम्बर {a} लेख्नुहोस्', 'परिवारको नम्बर {a} हो']


def spoken(n: int, r: random.Random, year: bool = False) -> tuple[str, str]:
    """(声に言わせる言葉, 正解の書き方)。year: 1900 年代は「उन्नाइस सय」（19 सय）と読む。"""
    say, label = [], []
    for size, name in ((100_000, 'लाख'), (1000, 'हजार'), (100, 'सय')):
        if n >= size and not (year and n < 2000 and size > 100):
            k, n = n // size, n % size
            say += [r.choice(WAYS[k]), name]
            label += [str(k), name]
    if n or not say:
        say.append(r.choice(WAYS[n]))
        label.append('एक' if n == 1 and not label else str(n))       # एक（1・ある）は、ふつうの文と同じく言葉のまま
    return ' '.join(say), ' '.join(label)


def decimal(a: int, b: int, r: random.Random) -> tuple[str, str]:
    s, t = spoken(a, r)
    return f'{s} दशमलव {r.choice(WAYS[b])}', f'{t.replace("एक", "1")} दशमलव {b}'


def texts(seed: int = 11) -> list[tuple[str, str, str]]:
    """(種類, 声に言わせる文, 正解の文)。評価の文（ne_count.say）と同じ文は入れない。"""
    r, out = random.Random(seed), {}
    test = {textnorm.normalize(t) for _, t in ne_count.say()}

    def add(kind, frame, a, b=('', '')):
        say, label = frame.format(a=a[0], b=b[0]), textnorm.normalize(frame.format(a=a[1], b=b[1]))
        if textnorm.normalize(say) not in test:
            out[say] = (kind, label)
    for _ in range(700):
        a = r.randrange(80, 200)
        add('血圧', r.choice(PRESSURE), spoken(a, r), spoken(r.randrange(40, min(120, a)), r))
    for t in range(340, 420):
        for f in r.sample(HEAT, 7):
            add('体温', f, decimal(t // 10, t % 10, r) if t % 10 or r.random() < .5 else spoken(t // 10, r))
    for f, top in PART.items():
        for _ in range(45):
            add('小数', f, decimal(r.randrange(top), r.randrange(1, 10), r))
    round_ = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 125, 150, 180, 200, 250, 300, 350, 400, 450, 500, 600, 650, 700, 750, 800, 850, 900, 1000, 1200, 1500, 1800, 2000, 2500, 3000]
    for f in AMOUNT:
        for n in r.sample(round_, 22) + [r.randrange(1, 1000) for _ in range(18)]:
            add('量', f, spoken(n, r))
    for f in BODY:
        for n in r.sample(range(1, 100), 34) + [r.randrange(100, 200) for _ in range(14)] + ([r.randrange(200, 1000) for _ in range(8)] if 'नम्बर' in f else []):
            add('体・部屋', f, spoken(n, r))
    for f in CLOCK:
        for a in [*range(1, 13)] * (4 if '{b}' in f else 1):
            add('時刻', f, spoken(a, r), spoken(r.randrange(1, 60), r))
    for f in COUNT:
        for n in [*range(1, 13), *r.sample(range(13, 33), 12)]:
            add('回数・日付', f, spoken(n, r))
    for f in BIG:
        for n in [r.randrange(1, 100) * 1000 for _ in range(12)] + [r.randrange(1, 100) * 100 for _ in range(10)] + [r.randrange(1000, 100_000) for _ in range(12)] + [r.randrange(1, 50) * 100_000 for _ in range(6)]:
            add('大きな数', f, spoken(n, r))
    for f in YEAR:
        for n in r.sample(range(1920, 2087), 30):
            add('年', f, spoken(n, r, year=True))
    for f in DIGITS:
        for _ in range(110):
            k = r.choice([4, 4, 5, 6, 7, 8, 10, 10, 10])
            ds = [r.randrange(10) for _ in range(k)]
            if k == 10 and r.random() < .7:
                ds[0] = 9
            add('桁読み', f, (' '.join(r.choice(WAYS[d]) if d else 'शून्य' for d in ds), ' '.join(map(str, ds))))
    for n in [*range(0, 200), *range(200, 1000, 7)]:
        for _ in range(2 if n < 100 else 1):
            add('数だけ', '{a}', spoken(n, r))
    return [(k, say, label) for say, (k, label) in out.items()]


def build(out: str, limit: int = 0, renders: int = 3) -> dict:
    from asr import augment, prep_data as pd
    from asr.ne_input import room
    pd.PIPER_VOICES = {k: v for k, v in pd.PIPER_VOICES.items() if k != 'google-x_low'}         # 息を伴う音と鼻母音が出ない声は使わない
    t0, root = time.time(), os.path.join(out, 'count')
    voices, sw = pd.piper_voices(tempfile.mkdtemp()), pd.ShardWriter(root)
    r, train, ev = random.Random(12), [], []

    def render(say, voice, spk, quiet):
        style = r.choice(['natural', 'natural', 'busy_fast', 'gentle', 'slightly_hurried', 'quiet_whisper'])
        x = augment.trim_silence(pd.tts_one(voices[voice][0], spk, say, pd.STYLES[style]))
        if not 0.25 <= len(x) / pd.SR <= 11:
            return None
        if quiet:
            x = room(x, r.randrange(1 << 30))
        return sw.add_array(x) | {'dur': round(len(x) / pd.SR, 3), 'voice': voice, 'spk': spk, 'style': style, 'trim': False}
    rows, asks = texts(), ne_count.say()
    if limit:   # 種類がかたよらないように選ぶ
        rows, asks = (random.Random(5).sample(x, min(limit, len(x))) for x in (rows, asks))
    for kind, say, label in rows:
        for _ in range(renders):
            voice, spk = ('chitwan-medium', None) if r.random() < .25 else ('google-medium', r.choice([s for s in range(18) if s not in pd.HELDOUT_TTS_SPEAKERS]))
            e = render(say, voice, spk, r.random() < .3)
            if e:
                train.append(e | {'text': label, 'src': 'tts_count', 'kind': kind})
    for kind, text in asks:
        e = render(text, 'google-medium', r.choice(sorted(pd.HELDOUT_TTS_SPEAKERS)), True)
        if e:
            side = ('explore', 'confirm')[hashlib.md5(text.encode()).digest()[0] & 1]
            ev.append(e | {'text': textnorm.normalize(text), 'src': 'tts_count', 'kind': kind, 'side': side})
    sw.close()
    for name, v in (('train_count', train), ('eval_count', ev)):
        pd.write_jsonl(f'{root}/manifests/{name}.jsonl', v)
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'train': len(train), 'eval': len(ev), 'hours': round(sum(e['dur'] for e in train) / 3600, 2), 'minutes': round((time.time() - t0) / 60, 1),
           'kinds': {k: sum(e['kind'] == k for e in train) for k in dict.fromkeys(e['kind'] for e in train)}}
    json.dump(rep, open(f'{root}/count_report.json', 'w'), ensure_ascii=False)
    print('数の声:', json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0, help='試し用')
    a = ap.parse_args()
    build(a.out, a.limit)
