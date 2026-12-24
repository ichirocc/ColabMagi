"""実際の人の声で、介護の用語の聞き取りを確かめるための文（asr/app_context/read_aloud.tsv）を扱う。

  python -m asr.ja_read voice --out v --shard 0/2     同じ文を機械の声（VOICEVOX、asr/ja_terms.py の E と同じ 12 人と速さ）にする。人の声と比べるため
  python -m asr.ja_read hear  --voice v --out h0.json --reader r.npz --statistics u30.bin --ev ev --shard 0/4
                                                      アプリの日本語のモデルに、静かなままと、雑音（声より 5 dB 小さい）を重ねて聞かせ、いまの直し方と新しい直し方をかける
  python -m asr.ja_read report h*.json                正しく書けた割合。聞きまちがえた文は、合わせるために使う半分（tune）だけを見せる
  python -m asr.ja_read policies                      使っている機械の声の利用規約（VOICEVOX が声といっしょに持っている文）を並べる

人が読んだ録音は、このリポジトリにも、だれでも見られる計算機にも置かない。hear と report は手元だけで動かす。
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import urllib.request

import numpy as np

from asr.ja_terms import HERE, PER_SENTENCE, VOICES_E, kata, norm, sound

RUBY = re.compile(r'\{([^|}]+)\|([^}]+)\}')      # {漢字|読み}
SPEEDS = (1.0, 1.15, 1.3)
NOISE_DB = 5
WAYS = {'raw': '直さない', 'today': 'いまのアプリ', 'new': '新しい直し方'}
NUMBER = re.compile('[〇一二三四五六七八九十百千]+')
# 用語と同じ音・近い音の、ふだんの言葉。これがそのまま書けたかを数える
EVERYDAY = {'a04': '仕様', 'a11': '異常', 'b11': '以上', 'a18': '白線', 'b18': '回線', 'a27': '何歳', 'b27': '太鼓', 'a34': '静養', 'b34': '正式',
            'a40': '一人', 'b40': '点灯', 'a45': '残業', 'b45': '義理'}


def items() -> list[dict]:
    """[{id, half: tune か check, kind, text: 書いた文, marked: 読みの印つきの文}]"""
    out = []
    for line in open(f'{HERE}/app_context/read_aloud.tsv', encoding='utf-8'):
        if line.strip() and line[0] != '#':
            i, half, kind, marked = line.rstrip('\n').split('\t')
            out.append({'id': i, 'half': half, 'kind': kind, 'text': RUBY.sub(r'\1', marked), 'marked': marked})
    return out


def voice(out: str, shard: str):
    from asr.ja_chat import speak
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rows = []
    for i, r in enumerate(items()):
        for j in range(PER_SENTENCE):
            if (i * PER_SENTENCE + j) % n != k:
                continue
            row = {**r, 'item': r['id'], 'id': f"{r['id']}_{j}", 'voice': VOICES_E[(i + 5 * j) % len(VOICES_E)], 'speed': SPEEDS[j]}
            heard = sound(speak(row, out)['kana'])
            # 印の読みとちがう読み方をした言葉だけ、かなで読ませ直す
            fixed = RUBY.sub(lambda m: m[1] if sound(kata(m[2])) in heard else kata(m[2]), r['marked'])
            if fixed != r['text']:
                speak({**row, 'text': fixed}, out)
            rows.append(row)
    json.dump(rows, open(out + '/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本')


def policies(url: str = 'http://127.0.0.1:50021'):
    from asr.ja_kana import STYLES
    from asr.ja_terms import VOICES, VOICES_B, VOICES_D
    uses = {'部品の練習': STYLES, '確かめ': (*VOICES, *VOICES_B, *VOICES_D, *VOICES_E)}
    for who in json.load(urllib.request.urlopen(url + '/speakers')):
        styles = {s['id'] for s in who['styles']}
        if used := [name for name, ids in uses.items() if styles & set(ids)]:
            info = json.load(urllib.request.urlopen(f"{url}/speaker_info?speaker_uuid={who['speaker_uuid']}"))
            print(f"### {who['name']}（{'、'.join(used)}: {sorted(styles & set(sum(uses.values(), ())))}）\n{info['policy'].strip()}\n")


def hear(voice: str, out: str, reader: str, statistics: str, ev: str, shard: str):
    """voice/rows*.json の音（voice/<id>.wav）を文字にして、直し方ごとの文を残す。"""
    import soundfile as sf

    from asr.ja_compare import TAIL, Parakeet, fit, mix, rms
    from asr.sentence_repair import SentenceTerms
    from asr.sound_repair import SoundTerms
    k, n = map(int, shard.split('/'))
    model = Parakeet()
    today, new = SoundTerms(model.vocab), SentenceTerms(model.vocab, reader, statistics)
    noise = [sf.read(p, dtype='float32')[0] for kind in ('cafe', 'home') for p in sorted(glob.glob(f'{ev}/wav/noise_{kind}_*.wav'))]
    rows = sorted((r for f in glob.glob(voice + '/rows*.json') for r in json.load(open(f, encoding='utf-8'))), key=lambda r: r['id'])[k::n]
    for r in rows:
        x = sf.read(f"{voice}/{r['id']}.wav", dtype='float32')[0]
        x, g = x * (.05 / rms(x)), random.Random(r['id'])
        for kind in ('quiet', 'noise'):
            y = x if kind == 'quiet' else mix(x, fit(g.choice(noise), len(x), g), NOISE_DB)
            e = model.encode(model.mel(np.concatenate([y, TAIL]).astype(np.float32)))
            toks, h = model.decode(e), e[0].T
            lp = model.ctc(h)
            a, b = today.repair(lp, toks), new.repair(lp, h, toks)
            r[kind] = {'raw': model.text(i for i, _ in toks), 'today': a[0], 'new': b[0], 'today_fixes': [f[:2] for f in a[1]], 'new_fixes': [f[:2] for f in b[1]],
                       'score': round(model.score, 3), 'sounds': new.reader.text(new.reader.read(h))}
    json.dump(rows, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本')


def plain(s: str) -> str:
    """比べるための形。漢数字と算用数字のちがいは数えない。"""
    def digits(m):
        total = part = 0
        for c in m[0]:
            if c in '十百千':
                total, part = total + max(part, 1) * {'十': 10, '百': 100, '千': 1000}[c], 0
            else:
                part = part * 10 + '〇一二三四五六七八九'.index(c)
        return str(total + part)
    return NUMBER.sub(digits, norm(s))


def terms_in(text: str, terms: list[str]) -> list[str]:
    found = [t for t in terms if t in text]
    return [t for t in found if not any(t != u and t in u for u in found)]


def report(files: list[str]):
    import jacer
    terms = [line.split('\t')[0] for line in open(HERE + '/app_terms/sound_terms.tsv', encoding='utf-8') if line.strip() and line[0] != '#']
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    for kind, title in (('quiet', '静か'), ('noise', '雑音')):
        for half in ('全部', 'tune', 'check'):
            part = [r for r in rows if half in ('全部', r['half'])]
            if not part:
                continue
            line = []
            for way, name in WAYS.items():
                c = collections.Counter()
                for r in part:
                    e = jacer.error_counts(plain(r['text']), plain(r[kind][way]), 'cer_flex')      # 漢字とかなのちがいは許す
                    for t in terms_in(r['text'], terms):
                        c['terms'] += 1
                        c['right'] += norm(t) in norm(r[kind][way])
                    if r['item'] in EVERYDAY:
                        c['everyday'] += 1
                        c['kept'] += EVERYDAY[r['item']] in r[kind][way]
                    c['whole'] += not e.errors
                    c['wrong'] += e.errors
                    c['letters'] += e.reference_chars
                    c['bad'] += sum(norm(after) not in norm(r['text']) for _, after in r[kind].get(way + '_fixes', ()))
                line.append(f"{name}: 用語 {100 * c['right'] / c['terms']:.1f}% / ふだんの言葉 {c['kept']} of {c['everyday']} / 全部合った文 {100 * c['whole'] / len(part):.1f}% / "
                            f"文字の誤り {100 * c['wrong'] / c['letters']:.2f}% / 余計な書きかえ {c['bad']}")
            print(f"{title} {half} {len(part)} 本（用語 {c['terms']}）", *line, sep='\n   ')
    for r in rows:
        if r['half'] == 'tune' or r['kind'] in ('talk', 'number', 'short'):
            for kind in ('quiet', 'noise'):
                if jacer.error_counts(plain(r['text']), plain(r[kind]['new']), 'cer_flex').errors:
                    print(kind, r['id'], r['text'], '⇒', r[kind]['new'], '' if r[kind]['new'] == r[kind]['today'] else f"（いま: {r[kind]['today']}）", '|', r[kind]['sounds'])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('voice')
    p.add_argument('--out', required=True)
    p.add_argument('--shard', default='0/1')
    p = sub.add_parser('hear')
    for name in ('voice', 'out', 'reader', 'statistics', 'ev'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--shard', default='0/1')
    sub.add_parser('policies')
    p = sub.add_parser('report')
    p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'voice':
        voice(a.out, a.shard)
    elif a.cmd == 'hear':
        hear(a.voice, a.out, a.reader, a.statistics, a.ev, a.shard)
    elif a.cmd == 'policies':
        policies()
    else:
        report(a.files)


if __name__ == '__main__':
    main()
