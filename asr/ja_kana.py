"""アプリの日本語のモデルの内側の数字（encoder の出力）から、音をかなで読む小さな部品を作るための材料をそろえる。

用語の直し（asr/sound_repair.py）は、モデルが「漢字の確からしさ」として出す数字で音を比べている。モデルが思い込んだ字（顔面）と
本当の音（軟便 = ナンベン）との違いはそこに出にくいので、同じ内側の数字から音だけを読む部品を足せるかを調べる。モデルもその動きも変えない。

  python -m asr.ja_kana voice --out v --shard 0/8              学習用の声: ふだんの会話の文（RealPersonaChat）を VOICEVOX で。確かめに使う会話と声は使わない
  python -m asr.ja_kana learn --voice v --out e --shard 0/8    学習用の数字: 上の声と、FLEURS の日本語（実際の人の読み上げ、CC BY 4.0）。静かなままのものと、雑音を重ねたもの
  python -m asr.ja_kana tests --voice x --out e                確かめ用の数字: asr/ja_terms.py の list が並べた音（用語の文と、実際の人の会話）
  python -m asr.ja_kana chat  --voice c --ev ev --out e        確かめ用の数字: asr/ja_chat.py の voice が作った、ふだんの会話 1,000 文

どれも、音ごとの数字 [フレーム][1024] をつないだ h.npy（float16）と、音ごとの読み・書いた文・用語の候補を並べた rows.json を残す。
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

from asr.ja_terms import SR, VOICES, sound

FLEURS = 'https://storage.googleapis.com/xtreme_translations/FLEURS102/ja_jp.tar.gz'      # Google の元の置き場
SENTENCES = 2400
# 学習用の声: 確かめの A の声と同じ人の、別の話し方。ほかの確かめ（B〜E）の人の声は入れない
STYLES = (*VOICES, 0, 4, 6, 36, 39, 40, 41, 81, 82, 83, 84, 85, 30, 31, 48, 49, 50)
SPEEDS = (1.0, 1.15, 1.3)
FLOOR = -28.0                   # 用語の候補を残す、確率の差の下の限り


def voice(out: str, shard: str):
    """確かめの 1,000 の会話のあとの会話から 1 文ずつ選んで、声にする。"""
    from asr.ja_chat import COUNT, choose, dialogues, speak
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rows = []
    for i, r in enumerate(choose(dialogues(), COUNT + SENTENCES)[COUNT:]):
        if i % n == k:
            r['voice'], r['speed'] = STYLES[i % len(STYLES)], SPEEDS[i % len(SPEEDS)]
            rows.append(speak(r, out))
    json.dump(rows, open(out + '/rows.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), '本')


class Ear:
    """音を聞かせて、内側の数字と書いた文をためる。look = 用語の候補も残す（確かめ用だけ。長い音では、聞くより時間がかかる）。"""

    def __init__(self, look: bool):
        from asr.ja_compare import TAIL, Parakeet
        from asr.sound_repair import SoundTerms
        self.model, self.tail, self.rows, self.h = Parakeet(), TAIL, [], []
        self.terms = SoundTerms(self.model.vocab) if look else None

    def add(self, x, **row):
        m = self.model
        e = m.encode(m.mel(np.concatenate([x, self.tail]).astype(np.float32)))
        toks, h = m.decode(e), e[0].T
        row |= {'at': sum(map(len, self.h)), 'frames': len(h), 'raw': m.text(i for i, _ in toks), 'toks': [[int(i), int(t)] for i, t in toks]}
        if self.terms:
            row['raw'], near = self.terms.candidates(m.ctc(h), toks, lambda t: FLOOR)
            row['cands'] = [[self.terms.terms[k][0], a, z, round(gap, 2), round(d, 4)] for k, gap, d, a, z in near]
        self.rows.append(row)
        self.h.append(h.astype(np.float16))

    def save(self, out: str):
        os.makedirs(out, exist_ok=True)
        np.save(out + '/h.npy', np.concatenate(self.h))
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


def learn(voice_dir: str, out: str, shard: str):
    import pyopenjtalk
    import soundfile as sf

    from asr.ja_compare import mix, rms
    k, n = map(int, shard.split('/'))
    ear, g, real = Ear(False), random.Random(k), fleurs(k, n)
    crowd = [x for x, _ in real]
    clips = [(x, sound(re.sub('[^ァ-ヴー]', '', pyopenjtalk.g2p(t, kana=True))), t, 'fleurs') for x, t in real]
    for p in sorted(glob.glob(voice_dir + '/**/rows.json', recursive=True)):
        for i, r in enumerate(json.load(open(p, encoding='utf-8'))):
            if i % n == k:
                clips.append((sf.read(f"{os.path.dirname(p)}/{r['id']}.wav", dtype='float32')[0], sound(r['kana']), r['text'], 'voice'))
    for i, (x, kana, text, kind) in enumerate(clips):
        x = x * (.05 / rms(x))
        loud = [False, True] if kind == 'voice' else [i % 2 == 0]
        for noisy in loud:
            snr = g.uniform(3, 18) if noisy else None
            ear.add(mix(x, din(crowd, len(x), g), snr) if noisy else x, id=f'{kind}{k}_{i}', kind=kind, snr=snr, kana=kana, text=text)
    ear.save(out)


def tests(x_dir: str, out: str):
    """asr/ja_terms.py の list が並べた音。まだ見ない組（E）は、別の入れ物に分ける。"""
    refs = {r['id']: r for r in json.load(open(x_dir + '/list.json', encoding='utf-8'))}
    seen, last = Ear(True), Ear(True)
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
    ear = Ear(True)
    cafe = [sf.read(p, dtype='float32')[0] for p in sorted(glob.glob(ev + '/wav/noise_cafe_*.wav'))]
    for r in json.load(open(voice_dir + '/rows.json', encoding='utf-8')):
        x, g = sf.read(f"{voice_dir}/{r['id']}.wav", dtype='float32')[0], random.Random(r['id'])
        x = x * (.05 / rms(x))
        for kind, y in (('quiet', x), ('cafe', mix(x, fit(g.choice(cafe), len(x), g), CAFE_DB))):
            ear.add(y, id=f"{kind}_{r['id']}", set='P ' + kind, ref=r['text'], terms=[], kana=sound(r['kana']))
    ear.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['voice', 'learn', 'tests', 'chat'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--voice')
    ap.add_argument('--ev')
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args()
    if a.cmd == 'voice':
        voice(a.out, a.shard)
    elif a.cmd == 'learn':
        learn(a.voice, a.out, a.shard)
    elif a.cmd == 'tests':
        tests(a.voice, a.out)
    else:
        chat(a.voice, a.ev, a.out)


if __name__ == '__main__':
    main()
