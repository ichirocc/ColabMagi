"""ふだんの会話（RealPersonaChat、CC BY-SA 4.0）の文を、学習に使ってよい機械の声 Kokoro-82M で読ませ、アプリの Parakeet_ja_v5 で文字にする。

聞き違いの表（MagiTranslator の asr_care_*）が、聞き取った後のふだんの会話を書き換えないかを数えるための材料。
書いた文で数えると、モデルが書く「こうこう」「移植」のような形が出ないので、聞き取った文字で数える。
1 つの会話から 1 文と、その前の発話を 1 つ（前の会話で選ぶ規則の文脈）。静かな所だけ。CPU だけで動く。

  python -m asr.chat_hear --count 20000 --out chat --shard 0/4

出す tsv の列: 番号, 声, 前の発話の聞き取り, 文の聞き取り, 書いた文
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np

V5 = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
WHO = (0, 3, 6, 9, 12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=20000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args()
    from asr.ja_chat import choose, dialogues
    from asr.ja_compare import TAIL, Parakeet, rms
    from asr.open_voice import OpenVoice, reading
    k, n = map(int, a.shard.split('/'))
    rows = choose(dialogues(), a.count)[k::n]
    tts, m = OpenVoice('kokoro'), Parakeet('app_v5', V5)
    os.makedirs(a.out, exist_ok=True)
    path = f'{a.out}/chat.{k}.tsv'
    done = {l.split('\t')[0] for l in open(path, encoding='utf-8')} if os.path.exists(path) else set()      # 止まったら続きから
    with open(path, 'a', encoding='utf-8') as out:
        for r in rows:
            if r['id'] in done:
                continue
            who = random.Random(r['id']).choice(WHO)
            heard = []
            for s in (r['before'][-1], r['text']):
                try:
                    x = tts.say(reading(s), who)
                except (ValueError, KeyError):
                    heard = None
                    break
                x = x * (.05 / max(rms(x), 1e-6))
                e = m.encode(m.mel(np.concatenate([x, TAIL]).astype(np.float32)))
                heard.append(m.text(i for i, _ in m.decode(e)))
            if heard:
                out.write('\t'.join([r['id'], str(who), *[h.replace('\t', ' ') for h in heard], r['text'].replace('\t', ' ')]) + '\n')
                out.flush()


if __name__ == '__main__':
    main()
