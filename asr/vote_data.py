"""本物の話し声（asr/talk_data.py）の正解文を、3 つのモデルの多数決で選び直す。Kaggle の CPU ノートブック（magi-asr-ne-vote）で動かす。GPU 枠は使わない。

なぜ: 話し声には文字が付いていないので、学習する前のモデルが書いた文を、正解の代わりにしている。その文にも誤りがある。ほかのモデルにも同じ声を
聞かせて、語ごとに多数決をとると、誤りが減る。会話の録音 264 本（正解つき。asr/ne_real.py）で比べた数字（12-24）:

  正解文の作り方                                                        残る語   残った文の語の誤り
  学習する前のモデルの文（2 つの出力の食い違いが 30% まで。前の作り方）    85%      22.7%
  多数決（食い違いの平均が 20% まで。この道具）                          81%      19.3%

投票するのは 4 つの文: 学び直した第 2 版、学習する前のモデル（いま付いている正解文）、AI4Bharat の多言語モデル（6 億、MIT）の 2 つの出力。
多言語モデルだけの文は、会話では学習する前のモデルに届かない（28.8% と 26.6%）。間違え方が違うので、多数決の役に立つ。

捨てる文:
  ・多数決の文と 4 つの文の食い違いの平均が 20% より大きい
  ・数が、数に強い 2 つ（第 2 版と、学習する前のモデル）のどちらかと違う（多言語モデルは、1 つだけ言った数の 3 本に 1 本をまちがえる）
  ・間（ま）で切った短い返事と、3 語までの声は、割合では比べない。いま付いている文と同じ文を、ほかのモデルも 1 つは書いたものだけを残す
    （会話の録音の短い声では、同じ文があったもの 15 本の文字の誤りは 17%、無かったもの 29 本は 50%。第 2 版は短い返事に何も書かないことが多いので、
    多数決にすると、教えたい返事が消えてしまう）
音も文も配らない（非公開のノートブックの出力に置くだけ）。

出力（--out）: 話し声のデータと同じ形（shards、manifests、talk_report.json）。学習には、こちらを使う。
  python asr/vote_data.py --talk 話し声のデータ --base base.nemo --big big.nemo --ckpt model_trained_s3n.ckpt --out OUT [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import ne_count, prep_data as pd, textnorm  # noqa: E402
from asr.ne_real import distance  # noqa: E402

FAR = 0.2          # 多数決の文と、それぞれのモデルの文の食い違い（語）の平均の上限
SHORT = 3          # この語数までは、多数決にしない
LESS = 1.0         # 第 2 版は、「何も書かない」の点数を 1 だけ下げて読む（asr/PUBLISH の作り方と同じ）


def align(a: list[str], b: list[str]) -> list[tuple[int | None, int | None]]:
    """語の対応 [(a の何番目, b の何番目)]。片方にしか無い語は None。"""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and d[i, j] == d[i - 1, j] + 1:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def vote(texts: list[str]) -> str:
    """語ごとの多数決。同じ票なら、先に並べた文の語（空 = その語は無い、も 1 票）。"""
    def top(votes):
        return max(votes, key=votes.count)                   # max は、同じ数なら始めのものを返す
    cols: list[list[str]] = []
    for k, words in enumerate(t.split() for t in texts):
        cols = [(cols[i] if i is not None else [''] * k) + [words[j] if j is not None else ''] for i, j in align([top(c) for c in cols], words)]
    return ' '.join(w for w in map(top, cols) if w)


def verdict(voted: str, new: str, old: str, big: list[str], short: bool) -> str:
    """使うなら空。使わないならその理由。new = 第 2 版、old = いま付いている正解文、big = 多言語モデルの 2 つの出力。"""
    texts = [new, old, *big]
    if short:
        return '' if old in (new, *big) else '短い返事の食い違い'
    if not voted:
        return '何も書かなかった'
    if not ne_count.numbers(voted) == ne_count.numbers(new) == ne_count.numbers(old):
        return '数の食い違い'
    w = voted.split()
    return '食い違い' if np.mean([distance(w, t.split()) / len(w) for t in texts]) > FAR else ''


def hear(nemo: str, xs: list[np.ndarray], ckpt: str = '', both: bool = False) -> list[list[str]]:
    """モデル 1 つの文の一覧（both = RNNT と CTC の 2 つ）。正解文と同じ書き方にそろえる。"""
    import torch
    from asr import asr_model as am
    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.restore_from(nemo, map_location='cpu').eval()
    if ckpt:
        am.load_trainable(model, am.ckpt_weights(torch.load(ckpt, map_location='cpu', weights_only=False)))
        am.lower_blank(model, LESS)
    tail, t0, out = np.zeros(pd.SR // 2, np.float32), time.time(), [[], []][:1 + both]      # アプリと同じく、声の後ろに静かな 0.5 秒
    for s in range(0, len(xs), 256):
        got = am.transcribe(model, [np.concatenate([x, tail]) for x in xs[s:s + 256]], batch_sec=60, device='cpu', with_ctc=both)
        for o, texts in zip(out, got if both else [got], strict=True):      # 1 つだけのときは、文の一覧がそのまま返る
            o += [textnorm.label(textnorm.normalize(t)) for t in texts]
        if s // 256 % 5 == 0:
            print(f'{os.path.basename(ckpt or nemo)}: {len(out[0])}/{len(xs)} 本 {time.time() - t0:.0f} 秒', flush=True)
    return out


def writable(nemo: str):
    """そのモデルが書ける文だけなら True を返す関数（もとのモデルの語彙には、英字が無い）。"""
    from asr import asr_model as am
    import nemo.collections.asr as nemo_asr
    tok = nemo_asr.models.ASRModel.restore_from(nemo, map_location='cpu').tokenizer
    return lambda t: not am.unknown_chars(tok, t)


def build(talk: str, base: str, big: str, ckpt: str, out: str, limit: int = 0) -> dict:
    from asr import asr_model as am
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    t0, sets = time.time(), {k: am.read_manifest(f'{talk}/manifests/{k}_talk.jsonl') for k in ('train', 'eval')}
    if limit:
        sets = {k: v[::max(1, len(v) // limit)][:limit] for k, v in sets.items()}
    rows = [e for v in sets.values() for e in v]
    audio = am.ShardAudio(rows, f'{talk}/shards', None, train=False)
    xs = [audio.audio(i) for i in range(len(rows))]
    (new,), bigs, ok = hear(base, xs, ckpt), hear(big, xs, both=True), writable(base)
    why, changed, words = {False: collections.Counter(), True: collections.Counter()}, 0, 0
    for e, n, *b in zip(rows, new, *bigs, strict=True):
        old = textnorm.label(textnorm.normalize(e['text']))
        short = e['piece'] or len(old.split()) <= SHORT
        voted = old if short else vote([n, old, *b])
        no = verdict(voted, n, old, b, short) or ('' if ok(voted) else '書けない文字')
        why[e['piece']][no or '使う'] += 1
        e['use'], e['text'] = not no, voted
        if not no:
            changed, words = changed + distance(old.split(), voted.split()), words + len(old.split())
    os.makedirs(f'{out}/manifests', exist_ok=True)
    kept = {k: [{a: b for a, b in e.items() if a not in ('use', 'text0')} for e in v if e['use']] for k, v in sets.items()}
    for k, v in kept.items():
        pd.write_jsonl(f'{out}/manifests/{k}_talk.jsonl', v)
    shutil.copytree(f'{talk}/shards', f'{out}/shards', dirs_exist_ok=True)
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'train': len(kept['train']), 'eval': len(kept['eval']), 'pieces': sum(e['piece'] for e in kept['train']),
           'hours': round(sum(e['dur'] for e in kept['train']) / 3600, 2), 'videos': len({e['video'] for e in kept['train']}),
           'why': dict(why[False]), 'why_pieces': dict(why[True]), 'words': words, 'changed': changed, 'from': json.load(open(f'{talk}/talk_report.json'))['finished'],
           'minutes': round((time.time() - t0) / 60, 1)}
    json.dump(rep, open(f'{out}/talk_report.json', 'w'), ensure_ascii=False)
    print('多数決:', json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    for k in ('--talk', '--base', '--big', '--ckpt', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    build(a.talk, a.base, a.big, a.ckpt, a.out, a.limit)


if __name__ == '__main__':
    main()
