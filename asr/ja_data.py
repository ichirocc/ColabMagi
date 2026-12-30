"""いまの日本語の音声モデル（アプリの parakeet_ja のもと = DeNA の会話版）の写しに、介護の用語を足して学ばせるための材料を作る。

  python -m asr.ja_data --out d [--limit 40]

作るもの（形は asr/prep_data.py と同じで、asr/train_asr.py がそのまま読む）:
  shards/                      音（FLAC）
  manifests/train_real.jsonl   人の声: FLEURS の日本語の学習用（CC BY 4.0）
  manifests/train_tts.jsonl    機械の声（asr/open_voice.py の Kokoro-82M）: 自作の介護の文（asr/app_context/staff.txt）を CARE 回ずつと、ふだんの会話の文（RealPersonaChat）
  manifests/eval_explore.jsonl 学習の途中で測る文: FLEURS の dev と、学習に入れない介護の文に雑音を重ねたもの
確かめに使う文（asr/app_terms、asr/app_context/read_aloud*.tsv、asr/ja_chat.py の 1,000 文）と同じ使われ方の文は、入れない。
利用者の録音と、VOICEVOX の声は、使わない。何も書かない音は、学習のときに train_asr.py がその場で作る。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import re
import sys
import tarfile
import time

import numpy as np

from asr.ja_context import staff
from asr.ja_compare import get, mix, rms
from asr.ja_kana import FLEURS, din, open_texts
from asr.ja_terms import HERE, MARK, SETS, sentences
from asr.prep_data import SR, ShardWriter, h01, write_jsonl

CROWD = 200              # 後ろで話す人の声に使う録音の数
CARE = 8                # 介護の文 1 つを読む回数（毎回ちがう声、速さ、高さ）
HELD = .05              # 学習に入れず、途中の確かめに使う介護の文の割合
NOISY = .5              # 介護の文のうち、強い雑音を重ねる割合。残りにも、学習のときに弱い雑音と部屋の響きが付く（asr/augment.py）
NOISE_DB = 0, 20
LONGEST = 20            # 秒。これより長い読み上げは使わない
LETTERS = re.compile('[A-Za-zＡ-Ｚａ-ｚ]')
# このモデルの語彙に無い字のうち、介護の用語に出るもの。読みで書かせる（文ごと外すと、褥瘡や嚥下の音をまったく学べない。アプリの用語の直しが、音から元の字に戻す）
UNWRITABLE = {'臥': 'が', '癬': 'せん', '嚥': 'えん', '痰': 'たん', '褥': 'じょく', '瘡': 'そう', '疥': 'かい', '痺': 'ひ', '徊': 'かい', '徘': 'はい', '粥': 'がゆ',
              '浣': 'かん', '泄': 'せつ', '膏': 'こう', '喘': 'ぜん', '喀': 'かく', '嘔': 'おう', '嘱': 'しょく', '肛': 'こう'}
DIGITS = {c: i for i, c in enumerate('一二三四五六七八九', 1)}
TENS = re.compile('(?<![一二三四五六七八九十百千何数])(?!十分[にな])([二三四五六七八九]?)十([一二三四五六七八九]?)(?=[分度時日回本錠名人歳年個枚番%])')


def readings() -> list[tuple[str, str]]:
    """[(用語, 読み)]。長い用語から。読みは、アプリの用語の表のうち、始めに書いてあるもの。"""
    out: dict[str, str] = {}
    for l in open(f'{HERE}/app_terms/sound_terms.tsv', encoding='utf-8'):
        c = l.rstrip('\n').split('\t')
        if l[0] != '#' and len(c) > 1:
            out.setdefault(c[0], c[1])
    return sorted(out.items(), key=lambda x: -len(x[0]))


def own_sentences() -> list[str]:
    """自作の介護の文。確かめに使う文と、用語のまわりが似ているもの（staff が外す）と、用語の無い文でも同じものは外す。"""
    exams = {s for name in SETS for s, _, _ in sentences(name)}
    return [s for s in staff() if s not in exams and not LETTERS.search(s)]


def marked(text: str, terms: list[tuple[str, str]]) -> str:
    """用語に読みを付ける（更衣 → [更衣|コウイ]）。機械の声が、用語を別の読みで読まないように。"""
    read = dict(terms)
    return re.sub('|'.join(re.escape(t) for t, _ in terms), lambda m: f'[{m[0]}|{read[m[0]]}]', text)


def label(text: str) -> str:
    """介護の文を、このモデルが今も書く形にする: 語彙に無い字は読みで、10 以上の数は数字で（三十分 → 30分。一桁は今も漢字と数字の両方を書くので、そのまま）。"""
    text = TENS.sub(lambda m: str(DIGITS.get(m[1], 1) * 10 + DIGITS.get(m[2], 0)), text)
    return re.sub('お粥', 'おかゆ', text).translate(str.maketrans(UNWRITABLE))


def fleurs(part: str, limit: int = 0) -> list[tuple[bytes, str]]:
    """FLEURS の日本語: [(音のファイル, 文)]。英字のある文は使わない。"""
    path, text, out = 'fleurs/ja_jp.tar.gz', {}, []
    if not os.path.exists(path):
        get(FLEURS, path)
    with tarfile.open(path) as t:
        for m in t:
            if os.path.basename(m.name) == part + '.tsv':
                for l in t.extractfile(m).read().decode().splitlines():
                    c = l.split('\t')
                    if not LETTERS.search(c[2]):
                        text[c[1]] = c[2]
    with tarfile.open(path) as t:
        for m in t:
            if f'/audio/{part}/' in m.name and os.path.basename(m.name) in text:
                out.append((t.extractfile(m).read(), text[os.path.basename(m.name)]))
                if len(out) == limit:
                    break
    return out


def build(out: str, limit: int = 0) -> dict:
    import soundfile as sf

    from asr.open_voice import PITCHES, SPEAKERS, SPEEDS, OpenVoice, reading
    os.makedirs(out + '/manifests', exist_ok=True)
    t0, sw, g, count = time.time(), ShardWriter(out), random.Random(20261224), collections.Counter()

    def row(x: np.ndarray, text: str, **more) -> dict:
        return {**sw.add_array(x), 'dur': round(len(x) / SR, 3), 'text': text, 'lang': 'ja', **more}

    def read(b: bytes) -> np.ndarray:
        x, sr = sf.read(io.BytesIO(b), dtype='float32')
        assert sr == SR and x.ndim == 1
        return x

    def people(part: str, n: int, src: str) -> list[dict]:
        rows = []
        for b, text in fleurs(part, n):
            x = read(b)
            if len(x) <= LONGEST * SR:
                rows.append(row(x, text, src=src))
                if src == 'fleurs_train' and len(crowd) < CROWD:
                    crowd.append(x)
        return rows
    crowd: list[np.ndarray] = []
    real = people('train', limit, 'fleurs_train')
    explore = people('dev', limit or 200, 'fleurs_dev')
    write_jsonl(out + '/manifests/train_real.jsonl', real)
    print('人の声', len(real), '本', round(time.time() - t0), '秒', flush=True)

    voice, terms, tts = OpenVoice(), readings(), []
    care = own_sentences()
    talk = [r['raw'] for r in open_texts() if r['set'] == 'talk' and not LETTERS.search(r['raw'])]
    if limit:
        care, talk = care[:limit], talk[:limit]
    jobs = [(s, 'tts_care') for s in care for _ in range(2 if h01(s) < HELD else CARE)] + [(s, 'tts_talk') for s in talk]
    for n, (s, src) in enumerate(jobs):
        try:
            words = reading(marked(s, terms) if src == 'tts_care' else s)
        except ValueError:                          # 用語が、となりの字と 1 語に分かれた文
            count['読みを付けられない'] += 1
            continue
        if not words:
            continue
        who = g.randrange(SPEAKERS)
        x = voice.say(words, who, g.choice(SPEEDS), g.choice(PITCHES))
        x, text = (x * (.05 / rms(x))).astype(np.float32), MARK.sub(lambda m: m[2], s)
        if src == 'tts_care':
            text = label(text)
        held, snr = src == 'tts_care' and h01(s) < HELD, None
        if held or (src == 'tts_care' and g.random() < NOISY):
            snr = 5 if held else g.uniform(*NOISE_DB)
            x = mix(x, din(crowd, len(x), g), snr).astype(np.float32)
        if held:
            explore.append(row(x, text, src='care_held'))
        else:
            tts.append(row(x, text, src=src, voice=str(who)))
            count['強い雑音つき'] += snr is not None
        if n % 500 == 0:
            print('機械の声', n, '/', len(jobs), round(time.time() - t0), '秒', flush=True)
    sw.close()
    write_jsonl(out + '/manifests/train_tts.jsonl', tts)
    write_jsonl(out + '/manifests/eval_explore.jsonl', explore)
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'real': len(real), 'real_hours': round(sum(r['dur'] for r in real) / 3600, 2),
           'tts': dict(collections.Counter(r['src'] for r in tts)), 'tts_hours': round(sum(r['dur'] for r in tts) / 3600, 2),
           'explore': dict(collections.Counter(r['src'] for r in explore)), 'with_a_term': sum(any(label(t) in r['text'] for t, _ in terms) for r in tts), **count}
    json.dump(rep, open(out + '/prep_report.json', 'w'), ensure_ascii=False)
    print('材料:', json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0, help='試し用: それぞれの本数')
    a = ap.parse_args()
    sys.exit(0 if build(a.out, a.limit)['tts'] else 1)
