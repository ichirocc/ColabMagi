"""持ち主の台本（介護の日本語）を Claude がネパール語に訳した文から、機械の声を作り、話し声のデータに添える。Kaggle の CPU ノートブック（magi-asr-ne-learn）で動かす。

  python -m asr.script_data OUT --talk 話し声のデータ --pairs pairs.tsv [--limit N]

pairs.tsv（タブ区切り）= 番号・元の番号・組分け（train / dev / test）・日本語・ネパール語。人の名前と施設名の入った文は、手元で除いてある。
文は非公開なので、このリポジトリにも、実行の記録にも出さない（出すのは本数と時間だけ）。母語話者の確かめは受けていない。
  train     1 文を RENDERS 回、学習用の声と言い方で読む    → manifests/train_script.jsonl
  dev・test 学習に使わない声で 1 回ずつ読む（別に測るだけ）  → manifests/eval_script.jsonl
出力はそのほか、話し声のデータをそのまま写したもの。学習（train_asr.build_entries_rl）は、train_script.jsonl があれば介護の文の枠に入れる。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil
import time

from asr import augment, prep_data as pd, textnorm
from asr.rl_data import MAX_S, MIN_S, ne_voices, pick_voice
from asr.rl_texts import speak_pair

RENDERS = 3


def rows(path: str) -> list[tuple[str, str, str]]:
    """[(組分け, 声に渡す文, 正解文)]。読めない文と、組分けをまたぐ同じ文は落とす。"""
    out, home = [], {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            _, _, part, _, ne = line.rstrip('\n').split('\t')
            said = speak_pair(ne)
            if not said:
                continue
            say, label = said[0], textnorm.label(said[1])
            side = 'train' if part == 'train' else 'eval'
            if home.setdefault(label, side) == side:
                out.append((part, say, label))
    return out


def make(out: str, talk: str, pairs: str, limit: int = 0, seed: int = 83, voices: dict | None = None) -> dict:
    shutil.copytree(talk, out, dirs_exist_ok=True)
    voices = voices or ne_voices('/tmp')
    rng, w = random.Random(seed), pd.ShardWriter('/tmp/script_voice')
    made, lost = {'train': [], 'eval': []}, collections.Counter()
    texts = rows(pairs)
    for part, say, label in texts[:limit or None]:
        train = part == 'train'
        for _ in range(RENDERS if train else 1):
            name, spk, style = pick_voice(rng, voices, train)
            x = augment.trim_silence(pd.tts_one(voices[name][0], spk, say, pd.STYLES[style]))
            dur = len(x) / pd.SR
            if not MIN_S <= dur <= MAX_S:
                lost['dur'] += 1
                continue
            made['train' if train else 'eval'].append(w.add_array(x) | {'dur': round(dur, 3), 'text': label, 'voice': name, 'spk': spk, 'style': style, 'trim': False,
                                                                        'src': 'tts_script' if train else 'eval_script', 'part': part})
    w.close()
    for f in sorted(os.listdir('/tmp/script_voice/shards')):
        shutil.move(f'/tmp/script_voice/shards/{f}', f'{out}/shards/script_{f}')
    for k, v in made.items():
        pd.write_jsonl(f'{out}/manifests/{k}_script.jsonl', [e | {'shard': f'script_{e["shard"]}'} for e in v])
    with open(f'{out}/talk_report.json', encoding='utf-8') as f:
        rep = json.load(f)
    rep |= {'finished': time.strftime('%Y-%m-%d %H:%M:%S'),
            'script': {'texts': len(texts), 'lost': dict(lost)} | {k: [len(v), round(sum(e['dur'] for e in v) / 3600, 2)] for k, v in made.items()}}
    with open(f'{out}/talk_report.json', 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False)
    print('台本の声（本数・時間）:', json.dumps(rep['script'], ensure_ascii=False), flush=True)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--talk', required=True)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    make(a.out, a.talk, a.pairs, a.limit)
