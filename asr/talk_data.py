"""本物のふだんの話し声の学習データを作る。Kaggle の CPU ノートブック（magi-asr-ne-talk）で動かす。GPU 枠は使わない。

なぜ（12-23 に分かったこと。asr/ne_real.py）: 公開したモデル parakeet-ne-v1 は、本物の会話の録音の 5 本に 1 本に、はっきりした声なのに何も書かなかった
（学習する前のモデルは 40 本に 1 本。書いた所の語の誤りも 27% → 38%）。学習に使った自然な声が、短い文の読み上げと FLEURS の朗読だけで、
くだけた話し方の声が 1 本も無いまま、「日本語の声と雑音には何も書かない」ことを教えたため、読み上げらしくない声まで「書かない側」に入れてしまった。

直し方: 公開の話し声 VoxLingua107 のネパール語（YouTube の 406 本から切り出した 72 時間、CC BY 4.0、文字は付いていない）を、学習する前のモデルに書かせ、
その文を正解の代わりにして学ぶ（もとのモデルができていたことを、忘れさせない）。
  ・1 本の動画に寄らないように、動画ごとに同じ本数を、始めから終わりまで均等に選ぶ
  ・同じモデルの 2 つの出力（RNNT と CTC）が大きく食い違う文は、書き間違いが多いので使わない。会話の録音 264 本（正解つき）で確かめると、
    食い違い 30% まで残せば 80% の本数が残り、正解との語の誤りは 28.6% → 24.8% になる
  ・数のある文は、2 つの出力の数が同じものだけを使う。正解文では、数の言葉も数字にする（textnorm.label。12-23 は、数字のある文だけを捨てて、
    言葉の数を残していた。もとのモデルは数を言葉で書くので、学び直したモデルも、本物の声の数を言葉で書くことが増えた）
  ・12-23 の試しでは、話し声 240 本のうち、いまのモデルだけが何も書かなかったものが 31 本あった
  ・（12-24）声の途中の間（ま）で切った、短い返事や言いかけも足す。学び直したモデルも、「हो」「हजुर」のような 1 秒ほどの本物の返事の 1 割に、
    何も書かなかった。アプリは間で声を切るので、短い声は多い。2 つの出力が、1 字も違わない所だけを使う
動画の持ち主の権利があるので、音も文も配らない（非公開のノートブックの出力に置くだけ）。

出力（--out）: shards/*.bin（FLAC の塊）、manifests/train_talk.jsonl、manifests/eval_talk.jsonl（学習に使わない動画。書いた割合を見るため）、talk_report.json
学習には、これをそのまま使わず、正解文を 3 つのモデルの多数決で選び直したものを使う（asr/vote_data.py）。
  python asr/talk_data.py --base base.nemo --out OUT [--per-video 25] [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import augment, long_clips, ne_count, prep_data as pd, textnorm  # noqa: E402
from asr.ne_real import distance  # noqa: E402

URL = 'https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/ne.zip'       # 作者の配布元（7.5GB）
LONGEST = 11.6         # 学習は 12 秒まで（long_clips.py と同じ）
APART = 0.3            # RNNT と CTC の食い違い（語）の上限
PACE = (0.4, 6.0)      # 1 秒あたりの語数。外れるものは、歌や、声ではない音が多い
PIECE = (0.4, 3.5)     # 間（ま）で切った短い声の長さ（秒）
PAUSE = 0.25           # そのとき、間とみなす静かさの長さ（秒）


def choose(names: list[tuple[str, float]], per_video: int) -> list[str]:
    """動画ごとに per_video 本まで、時刻の順に均等に選ぶ。names = (ファイル名, 秒)。"""
    by = collections.defaultdict(list)
    for n, sec in names:
        if sec <= LONGEST:
            by[video(n)].append(n)
    out = []
    for v in sorted(by):
        ns = sorted(by[v], key=lambda n: float(re.search(r'---([\d.]+)-', n)[1]))
        k = min(per_video, len(ns))
        out += [ns[int((i + 0.5) * len(ns) / k)] for i in range(k)]
    return out


def video(name: str) -> str:
    return os.path.basename(name).split('__U__')[0]


def held_out(name: str) -> bool:
    """評価にだけ使う動画（12 本に 1 本くらい）。"""
    return hashlib.md5(video(name).encode()).digest()[0] < 21


def verdict(rnnt: str, ctc: str, sec: float, writable) -> str:
    """使うなら空。使わないならその理由。"""
    a, b = textnorm.label(rnnt).split(), textnorm.label(ctc).split()
    if not a:
        return '何も書かなかった'
    if ne_count.numbers(rnnt) != ne_count.numbers(ctc):
        return '数の食い違い'
    if not writable(' '.join(a)):
        return '書けない文字'
    if not PACE[0] <= len(a) / sec <= PACE[1]:
        return '速さ'
    return '食い違い' if distance(a, b) > APART * len(a) else ''


def pieces(x: np.ndarray, words: list[tuple[str, float, float]], text: str) -> list[tuple[np.ndarray, str]]:
    """間（ま）ではさまれた短い声 [(音, 文)]。words = CTC 側の語と時刻、text = RNNT 側の文。1 本がまるごと 1 つになるもの（間が無い）は入れない。"""
    ref = text.split()
    cuts = [p[:3] for p in long_clips.cut_points(x, words, ref) if p[3] >= PAUSE]
    edges, out = [(0.0, 0, 0), *cuts, (len(x) / pd.SR, len(words), len(ref))], []
    for (t0, i0, j0), (t1, i1, j1) in zip(edges, edges[1:]) if cuts else ():
        said = ref[j0:j1]
        if said and said == [w for w, _, _ in words[i0:i1]] and PIECE[0] <= t1 - t0 <= PIECE[1]:
            out.append((x[int(t0 * pd.SR):int(t1 * pd.SR)], ' '.join(said)))
    return out


def build(out: str, base: str, per_video: int, limit: int = 0) -> dict:
    from asr import asr_model as am
    import nemo.collections.asr as nemo_asr
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    z = zipfile.ZipFile(pd.download(URL, '/tmp/vox_ne.zip', tries=12))        # 配布元が数分つながらないことがある（12-24）
    names = [(i.filename, (i.file_size - 44) / 2 / pd.SR) for i in z.infolist() if i.filename.endswith('.wav')]
    todo = choose(names, per_video)
    if limit:
        todo = todo[::max(1, len(todo) // limit)][:limit]
    print(f'{len(names)} 本・動画 {len({video(n) for n, _ in names})} 本から {len(todo)} 本を選びました（{time.time() - t0:.0f} 秒）', flush=True)
    model = nemo_asr.models.ASRModel.restore_from(base, map_location='cpu').eval()
    tok = model.tokenizer
    sw, rows, why, t1 = pd.ShardWriter(out), {'train': [], 'eval': []}, collections.Counter(), time.time()
    for s in range(0, len(todo), 64):
        part, xs = todo[s:s + 64], []
        for n in part:
            x, sr = sf.read(io.BytesIO(z.read(n)), dtype='float32')
            xs.append(augment.trim_silence(pd.to16k(x, sr)))
        tail = np.zeros(pd.SR // 2, np.float32)                                    # アプリと同じく、声の後ろに静かな 0.5 秒
        got = am.transcribe(model, [np.concatenate([x, tail]) for x in xs], batch_sec=60, times=True)
        for n, x, a, b, when in zip(part, xs, *got):
            a, b, sec = textnorm.normalize(a), textnorm.normalize(b), len(x) / pd.SR
            no = verdict(a, b, sec, lambda t: not am.unknown_chars(tok, t))
            why[no or '使う'] += 1
            if not no:
                words = [(v, t0, t1) for w, t0, t1 in long_clips.words_of(*zip(*when)) for v in textnorm.normalize(w).split()] if when else []
                for y, text, short in [(x, a, False)] + [(y, t, True) for y, t in pieces(x, words, a)]:
                    e = sw.add_array(y) | {'dur': round(len(y) / pd.SR, 3), 'text': textnorm.label(text), 'src': 'talk', 'video': hashlib.md5(video(n).encode()).hexdigest()[:8],
                                           'trim': False, 'piece': short}
                    rows['eval' if held_out(n) else 'train'].append(e)
        if s // 64 % 10 == 0:
            print(f'{s + len(part)}/{len(todo)} 本 {time.time() - t1:.0f} 秒', dict(why), flush=True)
    sw.close()
    for k, v in rows.items():
        pd.write_jsonl(f'{out}/manifests/{k}_talk.jsonl', v)
    rep = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'train': len(rows['train']), 'eval': len(rows['eval']), 'pieces': sum(e['piece'] for e in rows['train']),
           'hours': round(sum(e['dur'] for e in rows['train']) / 3600, 2), 'videos': len({e['video'] for e in rows['train']}), 'why': dict(why),
           'minutes': round((time.time() - t0) / 60, 1)}
    json.dump(rep, open(f'{out}/talk_report.json', 'w'), ensure_ascii=False)
    print('話し声:', json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', required=True, help='学習する前のモデル（asr/indic.py の出力）')
    ap.add_argument('--per-video', type=int, default=25)
    ap.add_argument('--limit', type=int, default=0, help='試し用')
    a = ap.parse_args()
    build(a.out, a.base, a.per_video, a.limit)
