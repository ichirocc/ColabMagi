"""アプリの日本語のモデルの内側の数字（encoder の出力）から、音をかなで読む小さな部品と、用語を直すかどうかの決まり（asr/sentence_learn.py）を作るための材料をそろえる。

用語の直し（asr/sound_repair.py）は、モデルが「漢字の確からしさ」として出す数字で音を比べている。モデルが思い込んだ字（顔面）と
本当の音（軟便 = ナンベン）との違いはそこに出にくいので、同じ内側の数字から音だけを読む部品を足す。モデルもその動きも変えない。

  python -m asr.ja_kana learn --out e --shard 0/12             部品に学ばせる数字: FLEURS の日本語（実際の人の読み上げ、CC BY 4.0）。1 本を TAKES 通りの聞こえ方にする
  python -m asr.ja_kana open  --out e --shard 0/12             学習に使ってよい機械の声（asr/open_voice.py）に読ませた数字: e/talk = ふだんの会話の文（部品用）、e/rule = 介護の文など（決まり用）
  python -m asr.ja_kana tests --voice x --out e                確かめ用の数字: asr/ja_terms.py の list が並べた音（用語の文と、実際の人の会話）
  python -m asr.ja_kana chat  --voice c --ev ev --out e        確かめ用の数字: asr/ja_chat.py の voice が作った、ふだんの会話 1,000 文

どれも、音ごとの数字 [フレーム][1024] をつないだ h.npy と、音ごとの読み・書いた文を並べた rows.json を残す。VOICEVOX の声は、学習に使うことを断っているものがあるので、確かめだけに使う。
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
import re
import tarfile

import numpy as np

from asr.ja_terms import MARK, SETS, SR, sentences, sound

FLEURS = 'https://storage.googleapis.com/xtreme_translations/FLEURS102/ja_jp.tar.gz'      # Google の元の置き場
TAKES = 3                   # そのまま、雑音つき、速さと高さを変えたもの
TALK, READINGS = 2400, 3    # 機械の声に読ませる、部品用の会話の文の数と、決まり用の介護の文を読む回数（毎回ちがう声）
NOISE = (3, 18)             # 部品に学ばせるときの雑音: 声より何 dB 小さいか
RULE_NOISE = {'chat': 10}   # 決まり用は、確かめの組と同じ大きさ（介護の文は 5）


class Ear:
    """音を聞かせて、内側の数字と、書いた文（字の番号とフレーム）をためる。"""

    def __init__(self):
        from asr.ja_compare import TAIL, Parakeet
        self.model, self.tail, self.rows, self.h = Parakeet(), TAIL, [], []

    def add(self, x, **row):
        m = self.model
        e = m.encode(m.mel(np.concatenate([x, self.tail]).astype(np.float32)))
        toks, h = m.decode(e), e[0].T
        self.rows.append(row | {'at': sum(map(len, self.h)), 'frames': len(h), 'raw': m.text(i for i, _ in toks), 'toks': [[int(i), int(t)] for i, t in toks]})
        self.h.append(h.astype(np.float16))

    def save(self, out: str, small: bool = False):
        """small = 1 つの数を 8 ビットにする（部品に学ばせる分だけ。場所が半分になる）。もとの数は h * scale。"""
        os.makedirs(out, exist_ok=True)
        h = np.concatenate(self.h)
        if small:
            scale = 5 * h.astype(np.float32).std(0) / 127 + 1e-6
            np.save(out + '/scale.npy', scale)
            h = np.clip(np.round(h / scale), -127, 127).astype(np.int8)
        np.save(out + '/h.npy', h)
        json.dump(self.rows, open(out + '/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)
        print(len(self.rows), '本', round(sum(map(len, self.h)) * .08 / 3600, 2), '時間')


def fleurs(k: int, n: int) -> list[tuple[np.ndarray, str]]:
    """FLEURS の学習用の組の、n 分の k 番目: [(音, 文)]。読みの決まらない英字の入った文は使わない。"""
    import soundfile as sf

    from asr.ja_compare import get
    path, name, text = get(FLEURS, 'fleurs/ja_jp.tar.gz'), lambda m: os.path.basename(m.name), {}
    with tarfile.open(path) as t:
        for i, l in enumerate(t.extractfile(next(m for m in t if name(m) == 'train.tsv')).read().decode().splitlines()):
            c = l.split('\t')
            if i % n == k and not re.search('[A-Za-zＡ-Ｚａ-ｚ]', c[2]):
                text[c[1]] = c[2]
    with tarfile.open(path) as t:
        return [(sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')[0], text[name(m)]) for m in t if '/audio/train/' in m.name and name(m) in text]


def din(voices: list[np.ndarray], n: int, g: random.Random) -> np.ndarray:
    """重ねる雑音: 6 人がいっしょに話す声か、高さのかたよりを変えた「ザー」という音。確かめに使うカフェと家の音は使わない。"""
    from asr.ja_compare import fit, rms
    if g.random() < .5:
        return sum(fit(x / rms(x), n, g) for x in g.sample(voices, 6))
    f = np.fft.rfft(np.random.default_rng(g.randrange(1 << 30)).standard_normal(n))
    return np.fft.irfft(f / np.maximum(np.arange(len(f)), 1) ** g.uniform(0, 1), n)


def changed(x: np.ndarray, by: float) -> np.ndarray:
    """速さと高さをいっしょに by 倍にする（録音を速く回すのと同じ）。"""
    from scipy.signal import resample
    return resample(x, round(len(x) / by)).astype(np.float32)


def learn(out: str, shard: str):
    import pyopenjtalk

    from asr.ja_compare import mix, rms
    k, n = map(int, shard.split('/'))
    ear, g, real = Ear(), random.Random(k), fleurs(k, n)
    crowd = [x for x, _ in real]
    for i, (x, text) in enumerate(real):
        x, kana = x * (.05 / rms(x)), sound(re.sub('[^ァ-ヴー]', '', pyopenjtalk.g2p(text, kana=True)))
        for take in range(TAKES):
            by = g.uniform(.88, 1.18) if take == 2 else 1
            snr = g.uniform(*NOISE) if take == 1 or take == 2 and g.random() < .5 else None
            y = changed(x, by) if by != 1 else x
            ear.add(mix(y, din(crowd, len(y), g), snr) if snr else y, id=f'fleurs{k}_{i}', kind='fleurs', take=take, snr=snr, by=by, kana=kana, text=text)
    ear.save(out, small=True)


def open_texts() -> list[dict]:
    """機械の声に読ませる文。

    talk = 部品用の会話の文（確かめの 1,000 の会話のあとの会話から）。chat = 決まり用の、用語の出てこない文。文字の並びの統計（asr/ja_context.py）が
    まだ見ていない文でないと、文の手がかりを信じすぎるので、統計が除いている確かめの会話の、確かめに使わない発話から選ぶ。
    ほかは、asr/app_terms の介護の文とふだんの言葉の文（最後の確かめの _e は除く）。
    """
    from asr.ja_chat import COUNT, choose, dialogues, spoken
    all_, g = dialogues(), random.Random(1)
    chosen = choose(all_, COUNT + TALK)
    rows = [{'set': 'talk', 'id': 'talk_' + r['id'], 'raw': r['text'], 'terms': []} for r in chosen[COUNT:]]
    for r in chosen[:COUNT]:
        d, used = map(int, r['id'].split('_'))
        ok = [(i, t) for i, t in ((i, spoken(u)) for i, u in enumerate(all_[d]) if i != used and '<' not in u) if 8 <= len(t) <= 60 and not re.search('[A-Za-z]', t)]
        if ok:
            i, t = g.choice(ok)
            rows.append({'set': 'chat', 'id': f'chat_{d}_{i}', 'raw': t, 'terms': []})
    for name in SETS:
        if not name.endswith('_e'):
            rows += [{'set': name, 'id': f'{name}_{i:03d}_{j}', 'raw': raw, 'terms': terms} for i, (_, terms, raw) in enumerate(sentences(name)) for j in range(READINGS)]
    return rows


def open_voices(out: str, shard: str):
    from asr.ja_compare import mix, rms
    from asr.open_voice import PITCHES, SPEEDS, SPEAKERS, OpenVoice, reading
    k, n = map(int, shard.split('/'))
    voice, g, crowd = OpenVoice(), random.Random(k), [x for x, _ in fleurs(k, n)]
    ears = {'talk': Ear(), 'rule': Ear()}
    for r in open_texts()[k::n]:
        words = reading(r['raw'])
        if not words:
            continue
        who, speed, pitch = g.randrange(SPEAKERS), g.choice(SPEEDS), g.choice(PITCHES)
        x = voice.say(words, who, speed, pitch)
        x = x * (.05 / rms(x))
        row = r | {'kind': 'open', 'ref': MARK.sub(lambda m: m[2].split('/')[0], r['raw']), 'kana': sound(''.join(w for w, _ in words)), 'voice': [who, speed, pitch]}
        ear = ears['talk' if r['set'] == 'talk' else 'rule']
        ear.add(x, **row, snr=None)
        snr = g.uniform(*NOISE) if r['set'] == 'talk' else RULE_NOISE.get(r['set'], 5)
        ear.add(mix(x, din(crowd, len(x), g), snr), **row, snr=snr)
    for name, ear in ears.items():
        ear.save(f'{out}/{name}', small=name == 'talk')


def tests(x_dir: str, out: str):
    """asr/ja_terms.py の list が並べた音。まだ見ない組（E）は、別の入れ物に分ける。"""
    refs = {r['id']: r for r in json.load(open(x_dir + '/list.json', encoding='utf-8'))}
    seen, last = Ear(), Ear()
    for l in open(x_dir + '/files.tsv', encoding='utf-8'):
        i, p = l.rstrip('\n').split('\t')
        (last if refs[i]['set'].startswith('E ') else seen).add(np.fromfile(p, '<f4'), **refs[i])
    seen.save(out + '/seen')
    last.save(out + '/last')


def chat(voice_dir: str, ev: str, out: str):
    """ふだんの会話 1,000 文。静かな所と、カフェの音の中（asr/ja_chat.py の hear と同じ重ね方）。"""
    import soundfile as sf

    from asr.ja_chat import CAFE_DB
    from asr.ja_compare import fit, mix, rms
    ear = Ear()
    cafe = [sf.read(p, dtype='float32')[0] for p in sorted(glob.glob(ev + '/wav/noise_cafe_*.wav'))]
    for r in json.load(open(voice_dir + '/rows.json', encoding='utf-8')):
        x, g = sf.read(f"{voice_dir}/{r['id']}.wav", dtype='float32')[0], random.Random(r['id'])
        x = x * (.05 / rms(x))
        for kind, y in (('quiet', x), ('cafe', mix(x, fit(g.choice(cafe), len(x), g), CAFE_DB))):
            ear.add(y, id=f"{kind}_{r['id']}", set='P ' + kind, ref=r['text'], terms=[], kana=sound(r['kana']))
    ear.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['learn', 'open', 'tests', 'chat'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--voice')
    ap.add_argument('--ev')
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args()
    if a.cmd == 'learn':
        learn(a.out, a.shard)
    elif a.cmd == 'open':
        open_voices(a.out, a.shard)
    elif a.cmd == 'tests':
        tests(a.voice, a.out)
    else:
        chat(a.voice, a.ev, a.out)


if __name__ == '__main__':
    main()
