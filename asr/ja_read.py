"""実際の人の声で、介護の用語の聞き取りを確かめるための文（asr/app_context/read_aloud.tsv）を扱う。

  python -m asr.ja_read voice --out v --shard 0/2     同じ文を機械の声（VOICEVOX、asr/ja_terms.py の E と同じ 12 人と速さ）にする。人の声と比べるため

人が読んだ録音は、このリポジトリにも、だれでも見られる計算機にも置かない。ここにあるのは文と、機械の声の作り方だけ。
"""
from __future__ import annotations

import argparse
import json
import os
import re

from asr.ja_terms import HERE, PER_SENTENCE, VOICES_E, kata, sound

RUBY = re.compile(r'\{([^|}]+)\|([^}]+)\}')      # {漢字|読み}
SPEEDS = (1.0, 1.15, 1.3)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['voice'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args()
    voice(a.out, a.shard)


if __name__ == '__main__':
    main()
