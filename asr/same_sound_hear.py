"""同じ音の言葉の文（asr/same_sound/*.tsv）を、学習に使ってよい機械の声 Kokoro-82M で読ませ、アプリの Parakeet_ja_v5 で文字にする。

前の発話と文を別々に読ませ、どちらもモデルが書いた文字のまま残す（前の会話で選ぶ規則は、聞き取った前の発話を文脈に使うため）。
静かな所と、雑音の中（asr.ja_compare prep が作る評価の雑音、声より 5 dB 小さい。asr/ja_read.py と同じ）の両方。
規則（MagiTranslator の asr_care_*）はここでは当てない。当てて数えるのは MagiTranslator の PR ごとの確かめ。

  python -m asr.same_sound_hear --sets asr/same_sound/set2_usedup.tsv --ev ev --out heard --shard 0/5

出す tsv の列: 組, 使い切り, kind（fix=直るべき / keep=変わってはいけない）, 声, 条件（quiet/noise）, 語, 前の発話の聞き取り, 文の聞き取り, 番号
"""
from __future__ import annotations

import argparse
import glob
import os
import random

import numpy as np

V5 = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
WHO = (0, 3, 6, 9, 12)        # Kokoro の 15 の話し手のうち 5 つ
NOISE_DB = 5


def rows(path: str) -> tuple[bool, list[list[str]]]:
    lines = open(path, encoding='utf-8').read().splitlines()
    used = any(x.startswith('# 使い切り: はい') for x in lines)
    return used, [x.split('\t') for x in lines if x.strip() and not x.startswith('#')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--ev', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1', help='声で分ける: k/n なら WHO の k 番目から n 個おき')
    a = ap.parse_args()
    import soundfile as sf

    from asr.ja_compare import TAIL, Parakeet, fit, mix, rms
    from asr.open_voice import OpenVoice, reading
    k, n = map(int, a.shard.split('/'))
    tts, m = OpenVoice('kokoro'), Parakeet('app_v5', V5)
    noise = [sf.read(p, dtype='float32')[0] for kind in ('cafe', 'home') for p in sorted(glob.glob(f'{a.ev}/wav/noise_{kind}_*.wav'))] if a.ev else []
    os.makedirs(a.out, exist_ok=True)
    for path in a.sets:
        name, (used, items) = os.path.basename(path)[:-4], rows(path)
        with open(f'{a.out}/{name}.{k}.tsv', 'w', encoding='utf-8') as out:
            for who in WHO[k::n]:
                for rid, kind, before, text, word in items:
                    waves = [tts.say(reading(s), who) for s in (before, text)]
                    for cond in ('quiet', 'noise') if noise else ('quiet',):
                        heard = []
                        for j, x in enumerate(waves):
                            x = x * (.05 / rms(x))
                            if cond == 'noise':
                                g = random.Random(f'{name}{rid}{who}{j}')
                                x = mix(x, fit(g.choice(noise), len(x), g), NOISE_DB)
                            e = m.encode(m.mel(np.concatenate([x, TAIL]).astype(np.float32)))
                            heard.append(m.text(i for i, _ in m.decode(e)))
                        out.write('\t'.join([name, 'はい' if used else 'いいえ', kind, str(who), cond, word, *heard, rid]) + '\n')
        print(name, '済み')


if __name__ == '__main__':
    main()
