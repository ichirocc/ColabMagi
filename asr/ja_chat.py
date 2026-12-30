"""ふだんの会話の文（RealPersonaChat）を機械の声にして、アプリの日本語の音声認識がどれだけ正しく書けるかを測る。

  python -m asr.ja_chat voice --out v --shard 0/4        会話 1 つから 1 文を選び、VOICEVOX で声にする（1000 の会話 = 1000 本）
  python -m asr.ja_chat hear --out v --ev ev             アプリのモデルと、用語を音で直す処理で文字にする。静かな所と、カフェの音の中（声より 10 dB 小さい）
  python -m asr.ja_chat report a/rows.json b/rows.json   誤りの割合と、まちがえた文の例

文は作者の GitHub から取る（CC BY-SA 4.0、https://github.com/nu-dialogue/real-persona-chat）。成果物に残す rows.json は、この文と、それを聞いて書いた文なので、同じ使用許諾に従う。
声は VOICEVOX の 29 種類（asr/ja_terms.py と同じ）で、話す速さも 3 通り。測るためだけに使い、音は残さない。
カフェの音は asr/ja_compare.py が作った評価の音声（公開のコーパス。非商用の条件つきなので、残さない）から取る。
機械の声は、漢字の読みをまちがえることがある。VOICEVOX が返す「実際に読んだかな」とも比べ、音としての誤りを別に出す。
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import random
import re
import tarfile
import unicodedata
import urllib.parse
import urllib.request

import numpy as np

from asr.ja_terms import SR, VOICES, VOICES_B, VOICES_D, sound

COMMIT = '28d0b6b3865b29cabc26c230a2db37cdf315e937'       # v1.0.0
URL = f'https://github.com/nu-dialogue/real-persona-chat/archive/{COMMIT}.tar.gz'
COUNT, SPEEDS, CAFE_DB = 1000, (1.0, 1.15, 1.3), 10
KINDS = {'quiet': '静かな所', 'cafe': f'カフェの音の中（声より {CAFE_DB} dB 小さい）'}


def spoken(text: str) -> str:
    """書いた会話から、声に出さない印（（笑）や、文の終わりの w、顔文字の残り）を除く。"""
    t = unicodedata.normalize('NFKC', re.sub(r'…+|・・+|[．.]{2,}|--+', '、', text)).replace('°C', '度')
    t = re.sub(r'\([^()]{0,8}\)|[wW]{1,}(?=$|[。、!?\s])|[♪♡☆★→←△○×^*_#"\u200e]', '', t)
    t = re.sub(r'(?<!\d)[.,]|[.,](?!\d)', lambda m: '。' if m[0] == '.' else '、', t)
    return ' '.join(re.sub(r'[~〜]+|(?<=[ぁ-ゔァ-ヴ])[―—–-]+', 'ー', t).split())


def choose(dialogues: list[list[str]], count: int = COUNT) -> list[dict]:
    """会話を count 個選び、それぞれから 1 文。前の 2 つの発話も付ける（文脈で直す試しに使う）。伏せ字（<AA>さん）のある文と、声にすると 2 語に足りない文は使わない。"""
    g, rows = random.Random(20261224), []
    order = list(range(len(dialogues)))
    g.shuffle(order)
    for d in order:
        said = [spoken(u) for u in dialogues[d]]
        ok = [i for i, t in enumerate(said) if i > 1 and '<' not in dialogues[d][i] and 6 <= len(re.sub(r'[\W_]', '', t)) and len(t) <= 80 and not re.search(r'https?|[a-zA-Z]{12}', t)]
        if ok:
            i = g.choice(ok)
            rows.append({'id': f'{d}_{i}', 'text': said[i], 'before': said[i - 2:i]})
        if len(rows) == count:
            return rows
    raise SystemExit(f'使える文が {len(rows)} 個しかありません')


def dialogues() -> list[list[str]]:
    from asr.ja_compare import get
    out = {}
    with tarfile.open(fileobj=io.BytesIO(get(URL)), mode='r:gz') as t:
        for m in t:
            if m.isfile() and '/dialogues/' in m.name:
                d = json.load(t.extractfile(m))
                out[m.name] = [' '.join(u['text'].split()) for u in d['utterances']]
    return [out[k] for k in sorted(out)]


def speak(r: dict, out: str, url: str = 'http://127.0.0.1:50021') -> dict:
    """1 つの文（text, voice, speed）を VOICEVOX で声にして out/<id>.wav に置き、実際に読んだかなを付けて返す。"""
    def post(path, body=None, **q):
        c = urllib.request.Request(f'{url}/{path}?{urllib.parse.urlencode(q)}', data=json.dumps(body).encode() if body else b'', headers={'Content-Type': 'application/json'})
        return urllib.request.urlopen(c, timeout=120).read()

    q = json.loads(post('audio_query', text=r['text'], speaker=r['voice']))
    r['kana'] = re.sub(r'[^ァ-ヴー]', '', q['kana'])
    q.update(outputSamplingRate=SR, outputStereo=False, speedScale=r['speed'])
    with open(f"{out}/{r['id']}.wav", 'wb') as f:
        f.write(post('synthesis', q, speaker=r['voice']))
    return r


def voice(out: str, shard: str):
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    voices, rows = (*VOICES, *VOICES_B, *VOICES_D), []
    for i, r in enumerate(choose(dialogues())):
        if i % n == k:
            r['voice'], r['speed'] = voices[i % len(voices)], SPEEDS[i % len(SPEEDS)]
            rows.append(speak(r, out))
    json.dump(rows, open(out + '/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本')


def hear(out: str, ev: str):
    import soundfile as sf

    from asr.ja_compare import Parakeet, fit, mix, rms
    from asr.sound_repair import SoundTerms, one_reading
    model, rows = Parakeet(), json.load(open(out + '/rows.json', encoding='utf-8'))
    terms, tmp = SoundTerms(model.vocab, one_reading()), out + '/heard.wav'
    cafe = [sf.read(p, dtype='float32')[0] for p in sorted(glob.glob(ev + '/wav/noise_cafe_*.wav'))]
    for r in rows:
        x = sf.read(f"{out}/{r['id']}.wav", dtype='float32')[0]
        x *= .05 / rms(x)
        r['dur'], g = round(len(x) / SR, 2), random.Random(r['id'])
        for kind in KINDS if cafe else ('quiet',):
            sf.write(tmp, x if kind == 'quiet' else mix(x, fit(g.choice(cafe), len(x), g), CAFE_DB), SR, subtype='PCM_16')
            toks, h = model.pieces(tmp)
            lp = model.ctc(h)
            text, fixes = terms.repair(lp, toks)
            raw, near = terms.candidates(lp, toks, lambda t: -28.0)      # 直さなかった候補も残す（文に合う言葉を選ぶ試しに使う）
            r[kind] = {'plain': model.text(i for i, _ in toks), 'text': text, 'fixes': [f[:2] for f in fixes], 'raw': raw,
                       'cands': [[terms.terms[k][0], a, z, round(gap, 2), round(d, 3)] for k, gap, d, a, z in near]}
    json.dump(rows, open(out + '/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本、', '静かな所とカフェの音の中' if cafe else 'カフェの音が無いので、静かな所だけ')


def report(files: list[str]):
    import jacer
    import pyopenjtalk

    from asr.ja_terms import distance
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    heard = lambda t: sound(re.sub(r'[^ァ-ヴー]', '', pyopenjtalk.g2p(t, kana=True)))  # noqa: E731
    print(f"{len(rows)} 本、声の長さ {sum(r['dur'] for r in rows) / 60:.0f} 分、{len({r['voice'] for r in rows})} 種類の声")
    print('誤りの割合（%）: 表記まで一致 / 漢字とかなの違いは許す / 読み / 機械の声が実際に読んだ音との違い。全部合った文 = 漢字とかなの違いだけを許したとき')
    for kind, name in KINDS.items():
        rs = [r for r in rows if kind in r]
        if not rs:
            continue
        for r in rs:
            t = r[kind]['text']
            c = {k: jacer.error_counts(r['text'], t, k) for k in ('cer_strict', 'cer_flex', 'cer_kana')}
            r[kind].update({k: [v.errors, v.reference_chars] for k, v in c.items()}, voice=[distance(sound(r['kana']), heard(t)), len(sound(r['kana']))])
        for label, part in [('全部', rs)] + [(f'速さ {s}', [r for r in rs if r['speed'] == s]) for s in SPEEDS]:
            if part:
                v = [100 * sum(r[kind][k][0] for r in part) / sum(r[kind][k][1] for r in part) for k in ('cer_strict', 'cer_flex', 'cer_kana', 'voice')]
                print(f"{name} {label} {len(part)} 本: " + ' / '.join(f'{x:.2f}' for x in v) + f"  全部合った文 {100 * sum(not r[kind]['cer_flex'][0] for r in part) / len(part):.1f}%  空 {sum(not r[kind]['text'] for r in part)}")
        fixed = collections.Counter('→'.join(f) for r in rs for f in r[kind]['fixes'])
        print(f'  用語を音で直した所 {sum(fixed.values())}: {dict(fixed)}')
        for r in [r for r in rs if r[kind]['cer_flex'][0]][:25]:
            print(f"  × {r['text']}  ⇒  {r[kind]['text']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('voice')
    p.add_argument('--out', required=True)
    p.add_argument('--shard', default='0/1')
    p = sub.add_parser('hear')
    p.add_argument('--out', required=True)
    p.add_argument('--ev', default='')
    p = sub.add_parser('report')
    p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'voice':
        voice(a.out, a.shard)
    elif a.cmd == 'hear':
        hear(a.out, a.ev)
    else:
        report(a.files)


if __name__ == '__main__':
    main()
