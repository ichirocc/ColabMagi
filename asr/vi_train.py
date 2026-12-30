"""アプリのベトナム語のモデル（VietASR 68M、Apache-2.0）を、人が書き起こした医療の会話で追加で学習する。

  python asr/vi_train.py kernel DIR --sha SHA [--short]   Kaggle（GPU）に送るノートブックを作る。--short = 数歩だけの試し
  python asr/vi_train.py run --work W --out O [--short]   ノートブックの中身（材料を集め、学び、測る）
  python asr/vi_train.py material --work W --out O        材料だけを先に作る（Kaggle の CPU。GPU の回は、印が合えば読むだけ）
  python asr/vi_train.py show OUT                         記録の要点と合否を出す（文は出さない）

学ぶ材料（どれも仕事に使ってよいもの。音も文も配らない）:
  VietMed の train と dev   医療の相談・電話の話し言葉 9.8 時間。人の書き起こし（MIT）
  FLEURS vi_vn の train     読み上げ（CC BY 4.0）。ふだんの文を忘れないように混ぜる
  声の無い音                asr/augment.py が作る。正解は空。このモデルは、物音に 1 語書くことが多い
  YODAS2 vi000              ふだんの話し言葉（CC BY の YouTube 動画と人の字幕）。asr/web_vi.py の cut が選んだ動画から YODAS_HOURS 時間まで（v3 から）
確かめる音（学ばない）: VietMed の test、FLEURS の test、ViMD の test（方言。CC BY-NC-ND なので測るだけ）、作った声の無い音、
YODAS の学ばない動画（ふだんの会話。正解は字幕）。

合格の決まり（12-26、測る前に決めた）: 元の重みと新しい重みを混ぜる割合は、学ばない話し手（VietMed の train と dev の 1 割）と FLEURS の dev の誤りの平均が
いちばん少ないものに決める。その 1 つだけを test で元のモデルと比べ、医療の会話の誤りが確かに減り（95% の幅が 0 より下）、読み上げと方言の誤りの増えが
0.3 ポイントまで、声の無い音に書く数が増えなければ合格。12-27 の 2 回目から、数のつづりのくずれ（misspelt）の増えも 3 か所まで。

v3 の合格の決まり（12-28、学ぶ前に決めた。公開中の v2 が入力 V2 にあるとき）: 比べる相手は v2。医療の会話・読み上げ・方言の誤りの増えがどれも 0.3 ポイントまで、
方言かふだんの会話（YODAS の学ばない動画）の誤りが v2 より確かに減り（95% の幅が 0 より下）、声の無い音に書く数が v2 より増えず、数のつづりのくずれの増えが 3 か所まで。
混ぜる割合は、学ばない話し手・FLEURS の dev・YODAS の学ばない動画の半分の誤りの平均で決める。このあと書き出したファイルで、1〜2 語の返事と日本語との聞き分けを
GitHub で測り、v2 より悪ければ入れない（asr-vi-next.yml）。

v4 の決まり（12-28、学ぶ前に決めた。--pieces で 1〜3 語の切れ端 magi-asr-vi-short を足し、--prev に v3 の重みを置いたとき）: 比べる相手は v3。
ねらいは短い返事なので、ここでは悪くならないことだけを見る: 医療の会話・読み上げ・方言・ふだんの会話の誤りの増えがどれも 0.3 ポイントまで、
声の無い音に書く数が v3 より増えず、数のつづりのくずれの増えが 3 か所まで。良くなったかは書き出したファイルで asr/vi_short.py が決める
（1 語で何も書かない数が v3 より 6 本以上減り、1〜3 語の正しさが下がらない）。
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import types
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import vi_text  # noqa: E402

SR, SLUG = 16000, 'magi-asr-vi-gpu'
HF = 'https://huggingface.co/'
MODEL = HF + 'zzasdf/viet_iter3_pseudo_label/resolve/main/'
MED, FLEURS = HF + 'datasets/leduckhai/VietMed/resolve/main/data/', HF + 'datasets/google/fleurs/resolve/main/data/vi_vn/'
DIALECT = HF + 'datasets/nguyendv02/ViMD_Dataset/resolve/main/data/'
ICEFALL, ICEFALL_SHA = 'https://github.com/k2-fsa/icefall', 'bd32d395254517c309a018aab07fcef529167980'
SHARES = (.3, .5, .7, 1.)
WRONG = ('wrong', 'marks', 'tone', 'missing', 'extra')
EPOCHS, LR, BATCH_S, LONGEST = 6, .002, 240, 20
LIMIT = 0.3                                                             # 読み上げと方言の、誤りの増えの上限（ポイント）
YODAS, V2 = 'magi-asr-vi-yodas', 'magi-asr-vi-v2'                     # Kaggle の非公開データセット。ない（v2 まで）ときは使わない
SHORT, V3 = 'magi-asr-vi-short', 'magi-asr-vi-trained-vi-v3-half'       # 1〜3 語の切れ端（asr/web_vi.py pieces）、v3 の重み（v4 で比べる相手）
MATERIAL = 'magi-asr-vi-material'                                       # 先に作った材料（CPU のノートブックの出力。無いか、印が合わなければその場で作る）
YODAS_HOURS, TALK = 20, 600                                             # YODAS から学ぶ時間、ふだんの会話の試験の本数（割合を決める分も同じ数）


TENS = '|'.join(vi_text.ONES[2:])


def attached(slug: str, file: str) -> str:
    """ノートブックにつないだデータセットの場所（Kaggle の置き方が変わっても見つける）。無ければ空。"""
    root = os.environ.get('MAGI_INPUT', '/kaggle/input')                # GitHub の CPU で試すときは、ここに置く
    found = sorted(glob.glob(f'{root}/**/{slug}/**/{file}', recursive=True) + glob.glob(f'{root}/{slug}/{file}'))
    return os.path.dirname(found[0]) if found else ''


def get(url: str, path: str) -> str:
    if not os.path.exists(path):
        subprocess.run(['curl', '-fsSL', '--retry', '8', '--retry-delay', '10', '--retry-all-errors', '-o', path + '.part', url], check=True)
        os.replace(path + '.part', path)
    return path


def sound(b: bytes) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(b), dtype='float32')
    x = x.mean(axis=1) if x.ndim > 1 else x
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def said(m: re.Match) -> str:
    """数字の並び 1 つを、実際に言うとおりのつづりに（25 = hai mươi lăm、21 = hai mươi mốt、15 = mười lăm）。vi_text.spoken は、数え方をそろえるために
    mươi を mười、lăm を năm と書く形なので、そのまま学ばせてはいけない（12-27 の 1 回目がそうで、89 を tám mười chín と書くようになった）。"""
    s = re.sub(rf'\b({TENS}) mười\b', r'\1 mươi', vi_text.spoken(m))
    return re.sub(r'\bmươi một\b', 'mươi mốt', re.sub(r'\b(mươi|mười) năm\b', r'\1 lăm', s))


def misspelt(hyps: list[str]) -> int:
    """数のつづりがくずれた所の数（hai mười のように、言わない形）。"""
    return sum(len(re.findall(rf'\b({TENS}) mười\b', h.lower())) for h in hyps)


def written(text: str) -> str:
    """このモデルの書き方に: 大文字、句読点なし、数字は言葉。"""
    text = re.sub(r'\d+(?:[.,]\d+)*', lambda m: f' {said(m)} ', text)
    return ' '.join(re.sub(r'[^\w\s]|_', ' ', text).split()).upper()


def table(path: str, cols: list[str]):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups):
        yield from f.read_row_group(g, columns=cols).to_pylist()


def fleurs(part: str, work: str, limit: int) -> list[tuple[np.ndarray, str]]:
    rows = csv.reader(open(get(FLEURS + part + '.tsv', f'{work}/fl_{part}.tsv'), encoding='utf-8'), delimiter='\t', quoting=csv.QUOTE_NONE)
    text, out = {r[1]: r[2] for r in rows}, []
    with tarfile.open(get(f'{FLEURS}audio/{part}.tar.gz', f'{work}/fl_{part}.tgz')) as t:
        for m in t:
            name = os.path.basename(m.name)
            if m.isfile() and name in text and len(out) < limit:
                out.append((sound(t.extractfile(m).read()), text[name]))
    return out


def material(work: str, short: bool, yodas_hours: float = YODAS_HOURS, pieces: int = 0) -> dict[str, list]:
    """{組: [(音, 文)]}。learn と、割合を決める pick_*、合否を決める test_*。"""
    from asr import augment
    n = 24 if short else 10**9
    d: dict[str, list] = {'learn': [], 'pick_care': []}
    for part in ('train', 'dev'):
        for r in table(get(f'{MED}{part}-00000-of-00001.parquet', f'{work}/med_{part}.parquet'), ['audio', 'text', 'speaker_name']):
            held = zlib.crc32(str(r['speaker_name']).encode()) % 10 == 0
            if written(r['text']) and len(d['pick_care' if held else 'learn']) < n:
                d['pick_care' if held else 'learn'].append((sound(r['audio']['bytes']), r['text']))
    d['learn'] += fleurs('train', work, min(n, 1800))
    d['pick_read'] = fleurs('dev', work, min(n, 361))
    d['test_read'] = fleurs('test', work, min(n, 857))
    d['test_care'] = [(sound(r['audio']['bytes']), r['text']) for i, r in enumerate(table(get(MED + 'test-00000-of-00001.parquet', f'{work}/med_test.parquet'), ['audio', 'text'])) if i % 2 == 0][:n]
    d['test_dialect'] = []
    for j in ([0] if short else [0, 5, 10]):
        p = get(f'{DIALECT}test-{j:05d}-of-00014.parquet', f'{work}/vimd.parquet')
        d['test_dialect'] += [(sound(r['audio']['bytes']), r['text']) for i, r in enumerate(table(p, ['audio', 'text'])) if i % 2 == 0][:n]
        os.remove(p)
    if y := attached(YODAS, 'rows_0.json'):
        learn, held, g = [], [], random.Random(7)
        for f in sorted(glob.glob(y + '/rows_*.json')):
            a = np.load(f.replace('rows_', 'audio_').replace('.json', '.npy'), mmap_mode='r')
            for r in json.load(open(f, encoding='utf-8')):
                (held if r['held'] else learn).append((a, r))
        g.shuffle(learn)
        g.shuffle(held)
        take = lambda a, r: (np.asarray(a[r['at']:r['at'] + r['n']], np.float32) / 32768, r['text'])  # noqa: E731
        left = yodas_hours * 3600 * SR
        for a, r in learn[:n]:
            if left <= 0:
                break
            d['learn'].append(take(a, r))
            left -= r['n']
        half = [[x for x in held if zlib.crc32((x[1]['video'] + '/half').encode()) % 2 == h] for h in (0, 1)]      # 試験に回す動画も crc32 % 20 == 0 で選んだので、別の鍵で分ける
        d['pick_talk'] = [take(a, r) for a, r in half[0][:min(n, TALK)]]
        d['test_talk'] = [take(a, r) for a, r in half[1][:min(n, TALK)]]
    if pieces and (y := attached(SHORT, 'rows_0.json')):
        got, g = [], random.Random(8)
        for f in sorted(glob.glob(y + '/rows_*.json')):
            a = np.load(f.replace('rows_', 'audio_').replace('.json', '.npy'), mmap_mode='r')
            got += [(np.asarray(a[r['at']:r['at'] + r['n']], np.float32) / 32768, r['text']) for r in json.load(open(f, encoding='utf-8')) if not r['held']]
        g.shuffle(got)
        d['learn'] += got[:min(n, pieces)]
    rng = np.random.default_rng(99)
    d['test_silence'] = [(augment.silence_chunk(rng), '') for _ in range(min(n, 300))]
    return {k: [(x, t) for x, t in v if .3 * SR < len(x) < (LONGEST if k == 'learn' else 29) * SR] for k, v in d.items()}


def stamp(short: bool, yodas_hours: float, pieces: int, prev: str) -> str:
    """材料の印: 設定、材料を作るプログラム、つないだデータセットの中身の一覧。どれかが変われば、先に作った材料は使わない。"""
    from asr import augment
    code = ''.join(inspect.getsource(f) for f in (material, fleurs, table, sound, written, said, augment.silence_chunk))
    files = [[slug, sorted((os.path.basename(f), os.path.getsize(f)) for f in glob.glob(y + '/*'))]
             for slug in (YODAS, *([SHORT] if pieces else [])) if (y := attached(slug, 'rows_0.json'))]
    what = [short, float(yodas_hours), int(pieces), prev, MED, FLEURS, DIALECT, LONGEST, TALK, SR, hashlib.sha256(code.encode()).hexdigest(), files]
    return hashlib.sha256(json.dumps(what, ensure_ascii=False).encode()).hexdigest()


def keep(d: dict[str, list], out: str, mark: str) -> None:
    """材料を置く: 組ごとに、音をつなげた 1 本（作ったときの型のまま）と、長さと文の一覧。印は最後に書く（途中で止まった物を読まないため）。"""
    os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/stamp.json'):                              # 前の回の印を先に消す（書き直しの途中で止まっても、古い印で新旧の混ざった音を読ませない）
        os.remove(out + '/stamp.json')
    for k, v in d.items():
        kind = {x.dtype.str for x, _ in v} or {'<f4'}
        assert len(kind) == 1, (k, kind)
        a = np.lib.format.open_memmap(f'{out}/audio_{k}.npy', 'w+', np.dtype(kind.pop()), (sum(len(x) for x, _ in v),))
        at = 0
        for x, _ in v:
            a[at:at + len(x)] = x
            at += len(x)
        a.flush()
        del a
        json.dump([[len(x), t] for x, t in v], open(f'{out}/rows_{k}.json', 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump({'stamp': mark, 'sets': list(d)}, open(out + '/stamp.json', 'w'))


def kept(mark: str) -> dict[str, list] | None:
    """先に作った材料。印が合うときだけ（その場で作ったものと 1 標本も違わない）。"""
    y = attached(MATERIAL, 'stamp.json')
    if not y:
        return None
    s = json.load(open(y + '/stamp.json'))
    if s['stamp'] != mark:
        print('先に作った材料は印が合わないので、その場で作ります', flush=True)
        return None
    d: dict[str, list] = {}
    for k in s['sets']:
        if not (os.path.exists(f'{y}/audio_{k}.npy') and os.path.exists(f'{y}/rows_{k}.json')):
            print(f'先に作った材料は {k} が欠けているので、その場で作ります', flush=True)
            return None
        a, at, d[k] = np.load(f'{y}/audio_{k}.npy', mmap_mode='r'), 0, []
        rows = json.load(open(f'{y}/rows_{k}.json', encoding='utf-8'))
        if sum(n for n, _ in rows) != len(a):                           # 音の長さと一覧が合わない = 取り込みが途中で切れた・別の回の物が混ざった
            print(f'先に作った材料は {k} の長さが合わないので、その場で作ります', flush=True)
            return None
        for n, t in rows:
            d[k].append((np.array(a[at:at + n]), t))
            at += n
    print('先に作った材料を読みました', flush=True)
    return d


def fbank(x: np.ndarray):
    """sherpa-onnx とアプリの実行部と同じ 80 帯の特徴。"""
    import torch
    import torchaudio
    return torchaudio.compliance.kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], num_mel_bins=80, sample_frequency=SR, dither=0.,
                                             snip_edges=False, high_freq=-400.)


def build(work: str):
    """icefall の Zipformer と、公開の重み。"""
    import torch
    d = f'{work}/icefall'
    if not os.path.isdir(d):
        subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', ICEFALL, d], check=True)
        subprocess.run(['git', '-C', d, 'sparse-checkout', 'set', 'icefall', 'egs/librispeech/ASR'], check=True)
        subprocess.run(['git', '-C', d, 'checkout', '-q', ICEFALL_SHA], check=True)
    sys.path[:0] = [d, d + '/egs/librispeech/ASR/zipformer']
    sys.modules['asr_datamodule'] = types.SimpleNamespace(LibriSpeechAsrDataModule=None)   # 使わない（レシピの別の場所への入口）
    import train as recipe
    argv, sys.argv = sys.argv, ['train.py']
    p = argparse.ArgumentParser()
    recipe.add_model_arguments(p)
    params = recipe.AttributeDict({**vars(p.parse_args([])), 'feature_dim': 80, 'subsampling_factor': 4, 'context_size': 2, 'blank_id': 0, 'vocab_size': 2000})
    sys.argv = argv
    model = recipe.get_model(params)
    w = torch.load(get(MODEL + 'exp/pretrained.pt', f'{work}/pretrained.pt'), map_location='cpu', weights_only=False)['model']
    model.load_state_dict(w)
    return model, recipe


def babble(clips: list, n: int, g: random.Random) -> np.ndarray:
    """後ろの話し声: ほかの 4 人の声を重ねる。"""
    y = np.zeros(n, np.float32)
    for x, _ in g.sample(clips, min(4, len(clips))):
        a = g.randrange(len(x))
        y += np.resize(np.roll(x, -a), n) / (float(np.sqrt(np.mean(x ** 2))) + 1e-6)
    return y


def changed(x: np.ndarray, clips: list, g: random.Random) -> np.ndarray:
    """速さ・後ろの話し声・大きさを変える。"""
    from scipy.signal import resample
    s = g.choice((.9, 1., 1., 1.1))
    if s != 1:
        x = resample(x, round(len(x) / s)).astype(np.float32)
    if g.random() < .3:
        level = float(np.sqrt(np.mean(x ** 2))) * 10 ** (-g.uniform(5, 20) / 20)
        b = babble(clips, len(x), g)
        x = x + b * level / (float(np.sqrt(np.mean(b ** 2))) + 1e-6)
    return np.clip(x * 10 ** (g.uniform(-15, 5) / 20), -1, 1).astype(np.float32)


def batches(rows: list, g: random.Random, tokens) -> list[list]:
    """1 回が BATCH_S 秒までになるように、長さの近いものを集める。"""
    from asr import augment
    rng = np.random.default_rng(g.randrange(1 << 30))
    jobs = [(x, tokens(t), False) for x, t in rows] + [(augment.silence_chunk(rng), [], True) for _ in range(round(.06 * len(rows)))]
    jobs.sort(key=lambda j: len(j[0]) + g.uniform(0, SR))
    out, cur = [], []
    for j in jobs:
        if cur and (len(cur) + 1) * len(j[0]) * 1.12 > BATCH_S * SR:
            out.append(cur)
            cur = []
        cur.append(j)
    out.append(cur)
    g.shuffle(out)
    return out


def progress(step: int, total: int, now: float, start: float, until: float) -> float:
    """学習がどこまで来たか（0 から 1）。until（終える時刻。0 = 決めない）があるときは、時間と歩数の、進んでいるほう。"""
    return min(1., max(step / total, (now - start) / max(1., until - start) if until else 0.))


def learn(model, recipe, rows: list, work: str, short: bool, dev, until: float = 0.):
    import k2
    import sentencepiece as spm
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from icefall.utils import get_parameter_groups_with_lrs
    from optim import ScaledAdam
    sp = spm.SentencePieceProcessor()
    sp.load(get(MODEL + 'data/Vietnam_bpe_2000_new/bpe.model', f'{work}/bpe.model'))
    rows = [(x, t) for x, t in rows if sp.unk_id() not in sp.encode(written(t))]
    print('学ぶ', len(rows), '本', round(sum(len(x) for x, _ in rows) / SR / 3600, 2), '時間', flush=True)
    opt = ScaledAdam(get_parameter_groups_with_lrs(model, lr=LR, include_names=True), lr=LR, clipping_scale=2.)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda', init_scale=1.)
    g, step, t0, acc = random.Random(1), 0, time.time(), []
    epochs = 1 if short else EPOCHS
    total = epochs * len(batches(rows, random.Random(1), lambda t: []))
    recipe.set_batch_count(model, 200000.)                                # 学び終えたモデルの、正則化の強さ
    model.train()
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 4)

    def feats(ex, b):
        """束の特徴を裏で作り始める（乱数はここで引くので、引く順は前と同じ）。"""
        return b, [ex.submit(lambda j, s: fbank(j[0] if j[2] else changed(j[0], rows, random.Random(s))), j, s)
                   for j, s in zip(b, [g.randrange(1 << 30) for _ in b])]
    with ThreadPoolExecutor(max(4, ncpu)) as ex:
        for ep in range(epochs):
            todo = iter(batches(rows, g, lambda t: sp.encode(written(t))))
            nxt = feats(ex, b) if (b := next(todo, None)) is not None else None
            while nxt is not None:
                b, fs = nxt[0], [f.result() for f in nxt[1]]
                n = torch.tensor([len(f) for f in fs])
                x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=math.log(1e-10))
                for i, f in enumerate(fs):                              # SpecAugment
                    for _ in range(2):
                        a, w = g.randrange(70), g.randrange(1, 20)
                        x[i, :, a:a + w] = f.mean()
                        a, w = g.randrange(max(1, len(f) - 10)), g.randrange(1, max(2, min(40, len(f) // 8)))
                        x[i, a:a + w] = f.mean()
                nxt = feats(ex, b2) if (b2 := next(todo, None)) is not None else None  # GPU が今の束を計算している間に、CPU で次の束を作る
                with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                    simple, pruned = model(x=x.to(dev), x_lens=n.to(dev), y=k2.RaggedTensor([j[1] for j in b]), prune_range=5, am_scale=0., lm_scale=.25)[:2]
                    loss = .5 * simple + pruned
                frames = int((n // 4).sum())
                done = progress(step, total, time.time(), t0, until)
                if done >= 1:
                    print(f'時間なので、学習を終える epoch {ep + 1} step {step}/{total}', flush=True)
                    return
                for q in opt.param_groups:
                    q['lr'] = q.get('lr0', q['lr'])
                    q['lr0'] = q['lr']
                    q['lr'] *= min(1, (step + 1) / 100) * max(.05, 1 - done)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                step += 1
                acc.append(loss.item() / frames)
                if step % (2 if short else 50) == 0:
                    print(f'epoch {ep + 1} step {step}/{total}（全体の {100 * done:.1f}%）loss {np.mean(acc):.4f} {time.time() - t0:.0f} s', flush=True)
                    acc = []
                if short and step >= 6:
                    return
                if not math.isfinite(loss.item()) and scaler.get_scale() < 1e-4:
                    raise RuntimeError('損失が数でなくなった')


def hear(model, clips: list, tokens: list[str], dev) -> list[str]:
    """貪欲法（1 フレームに 1 語まで。アプリの実行部と同じ）。"""
    import torch
    order, out = sorted(range(len(clips)), key=lambda i: len(clips[i][0])), [''] * len(clips)
    model.eval()
    with torch.no_grad():
        for a in range(0, len(order), 24):
            ids = order[a:a + 24]
            fs = [fbank(clips[i][0]) for i in ids]
            n = torch.tensor([len(f) for f in fs])
            x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=math.log(1e-10)).to(dev)
            e, el = model.forward_encoder(x, n.to(dev))
            e = model.joiner.encoder_proj(e)
            hyp = [[0, 0] for _ in ids]
            p = model.joiner.decoder_proj(model.decoder(torch.zeros(len(ids), 2, dtype=torch.long, device=dev), need_pad=False)).squeeze(1)
            for t in range(e.shape[1]):
                y = model.joiner(e[:, t], p, project_input=False).argmax(-1).tolist()
                new = [i for i, k in enumerate(y) if k not in (0, 2) and t < el[i]]
                for i in new:
                    hyp[i].append(y[i])
                if new:
                    p = model.joiner.decoder_proj(model.decoder(torch.tensor([h[-2:] for h in hyp], device=dev), need_pad=False)).squeeze(1)
            for i, h in zip(ids, hyp):
                out[i] = ''.join(tokens[k] for k in h[2:]).replace('▁', ' ').strip()
    return out


def wrong(clips: list, hyps: list[str]) -> list[tuple[int, int]]:
    c = [vi_text.errors(t, h) for (_, t), h in zip(clips, hyps)]
    return [(sum(x[w] for w in WRONG), x['n']) for x in c]


def rate(c: list[tuple[int, int]]) -> float:
    return 100 * sum(a for a, _ in c) / max(1, sum(b for _, b in c))


def spread(a: list, b: list) -> list[float]:
    """新しい誤り - 元の誤り（ポイント）の 95% の幅。"""
    g, d = random.Random(5), [(y[0] - x[0], x[1]) for x, y in zip(a, b)]
    s = sorted(100 * sum(p for p, _ in q) / max(1, sum(n for _, n in q)) for q in (g.choices(d, k=len(d)) for _ in range(1000)))
    return [round(s[25], 2), round(s[974], 2)]


def judge(r: dict) -> list[str]:
    """通らない理由。空なら合格。v2 と比べた数があれば、v3 の決まり（説明の先頭）。"""
    if r.get('prev') == V3 and 'v2' in r['care']:
        bad = [f'{k} の誤りが v3 より増えた' for k in ('care', 'read', 'dialect', 'talk') if k in r and r[k]['new'] - r[k]['v2'] > LIMIT]
        bad += ['数のつづりのくずれが増えた'] if r['spelt']['new'] > r['spelt']['v2'] + 3 else []
        return bad + (['声の無い音に書く数が v3 より増えた'] if r['silence']['new'] > r['silence']['v2'] else [])
    if 'v2' in r['care']:
        bad = [f'{k} の誤りが v2 より増えた' for k in ('care', 'read', 'dialect') if r[k]['new'] - r[k]['v2'] > LIMIT]
        bad += [] if any(k in r and r[k]['spread_v2'][1] < 0 for k in ('dialect', 'talk')) else ['方言もふだんの会話も、v2 より確かには減っていない']
        bad += ['数のつづりのくずれが増えた'] if r['spelt']['new'] > r['spelt']['v2'] + 3 else []
        return bad + (['声の無い音に書く数が v2 より増えた'] if r['silence']['new'] > r['silence']['v2'] else [])
    bad = [] if r['care']['spread'][1] < 0 else ['医療の会話の誤りが、確かには減っていない']
    bad += [f'{k} の誤りが増えた' for k in ('read', 'dialect') if r[k]['new'] - r[k]['old'] > LIMIT]
    bad += ['数のつづりのくずれが増えた'] if r['spelt']['new'] > r['spelt']['old'] + 3 else []
    return bad + (['声の無い音に書く数が増えた'] if r['silence']['new'] > r['silence']['old'] else [])


def run(work: str, out: str, short: bool, until: float = 0., yodas_hours: float = YODAS_HOURS, pieces: int = 0, prev: str = V2) -> None:
    import torch
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    t0, dev = time.time(), 'cuda' if torch.cuda.is_available() else 'cpu'
    d = kept(stamp(short, yodas_hours, pieces, prev)) or material(work, short, yodas_hours, pieces)
    print({k: (len(v), round(sum(len(x) for x, _ in v) / SR / 3600, 2)) for k, v in d.items()}, round(time.time() - t0), '秒', flush=True)
    model, recipe = build(work)
    model.to(dev)
    tokens = [x.split()[0] for x in open(get(MODEL + 'data/Vietnam_bpe_2000_new/tokens.txt', f'{work}/tokens.txt'), encoding='utf-8')]
    old = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sets = [k for k in ('care', 'read', 'dialect', 'talk') if 'test_' + k in d]
    # 2 枚目の GPU（Kaggle T4×2）: 学習に関係しない測定（元のモデル・v2）を学習と同時に、割合選びを半分ずつ。数は 1 枚のときと同じ
    dev2 = os.environ.get('VI_DEV2') or ('cuda:1' if dev == 'cuda' and torch.cuda.device_count() > 1 else '')
    model2 = copy.deepcopy(model).to(dev2) if dev2 else None
    v2dir = attached(prev, 'new.pt')                                    # 公開中の前の版（v2、v4 では v3）で聞く（比べる相手）

    def measure_old(m, md) -> tuple[dict, dict]:
        base = {k: hear(m, v, tokens, md) for k, v in d.items() if k != 'learn'}
        print('元のモデル', {k: round(rate(wrong(d[k], h)), 2) for k, h in base.items() if k != 'test_silence'}, round(time.time() - t0), '秒', flush=True)
        if not v2dir:
            return base, {}
        w, s2 = torch.load(v2dir + '/new.pt', map_location='cpu')['model'], json.load(open(v2dir + '/result.json'))['share']
        m.load_state_dict({k: (1 - s2) * old[k] + s2 * w[k].float() if v.is_floating_point() else v for k, v in old.items()})
        return base, {k: hear(m, d['test_' + k], tokens, md) for k in sets + ['silence']}
    with ThreadPoolExecutor(1) as side:
        early = side.submit(measure_old, model2, dev2) if model2 is not None else None
        if early is None:
            base, v2 = measure_old(model, dev)
            model.load_state_dict(old)
        learn(model, recipe, d['learn'], work, short, dev, until)
        if early is not None:
            base, v2 = early.result()
    new = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({'model': {k: v.half() if v.is_floating_point() else v for k, v in new.items()}}, out + '/new.pt')

    def mixed(s: float, m=model):
        m.load_state_dict({k: (1 - s) * old[k] + s * v if v.is_floating_point() else v for k, v in new.items()})

    def pick_at(s: float, m, md) -> list:
        mixed(s, m)
        return [round(rate(wrong(d[k], hear(m, d[k], tokens, md))), 2) for k in ('pick_care', 'pick_read', 'pick_talk') if k in d]
    if model2 is not None:
        with ThreadPoolExecutor(1) as side:
            half = side.submit(lambda: {s: pick_at(s, model2, dev2) for s in SHARES[1::2]})
            pick = {s: pick_at(s, model, dev) for s in SHARES[::2]}
            pick = {s: {**pick, **half.result()}[s] for s in SHARES}
        del model2
    else:
        pick = {s: pick_at(s, model, dev) for s in SHARES}
    share = min(SHARES, key=lambda s: sum(pick[s]))
    print('割合', pick, '→', share, round(time.time() - t0), '秒', flush=True)
    mixed(share)
    res: dict = {'share': share, 'pick': pick}
    spelt = [0, 0, 0]
    for k in sets:
        got = hear(model, d['test_' + k], tokens, dev)
        spelt = [spelt[0] + misspelt(base['test_' + k]), spelt[1] + misspelt(got), spelt[2] + (misspelt(v2[k]) if v2 else 0)]
        a, b = wrong(d['test_' + k], base['test_' + k]), wrong(d['test_' + k], got)
        res[k] = {'old': round(rate(a), 2), 'new': round(rate(b), 2), 'spread': spread(a, b), 'n': len(a)}
        if v2:
            c = wrong(d['test_' + k], v2[k])
            res[k].update(v2=round(rate(c), 2), spread_v2=spread(c, b))
    res['silence'] = {'old': sum(bool(h) for h in base['test_silence']), 'new': sum(bool(h) for h in hear(model, d['test_silence'], tokens, dev)), 'n': len(d['test_silence'])}
    res['spelt'] = {'old': spelt[0], 'new': spelt[1]}
    if v2:
        res['silence']['v2'] = sum(bool(h) for h in v2['silence'])
        res['spelt']['v2'] = spelt[2]
    res.update(prev=prev, pieces=pieces)
    res.update(bad=judge(res), elapsed_h=round((time.time() - t0) / 3600, 2), short=short)
    json.dump(res, open(out + '/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)


ENTRY = '''
import json, os, re, shutil, subprocess, sys
import torch
W, OUT = '/tmp/vi', '/kaggle/working'
subprocess.run(['git', 'clone', '-q', 'https://github.com/ichirocc/ColabMagi', '/tmp/code'], check=True)
subprocess.run(['git', '-C', '/tmp/code', 'checkout', '-q', '__SHA__'], check=True)
v, py, cu = torch.__version__.split('+')[0], f'cp{sys.version_info[0]}{sys.version_info[1]}', torch.version.cuda
print('torch', v, py, 'cuda', cu, flush=True)
page = subprocess.run(['curl', '-fsSL', 'https://k2-fsa.github.io/k2/cuda.html'], capture_output=True, text=True, check=True).stdout
wheels = [u for u in re.findall(r'https[^"<> ]+?[.]whl', page) if f'cuda{cu}.torch' in u and f'-{py}-' in u and 'x86_64' in u]
# 同じ torch 用が無ければ、末尾の番号だけが違うもの（2.14.1 に 2.14.0 用。中の呼び方は同じ）
found = [u for u in wheels if f'.torch{v}-' in u] or [u for u in wheels if f'.torch{v.rsplit(".", 1)[0]}.' in u]
assert found, 'この torch に合う k2 がありません'
print('k2', sorted(found)[-1].rsplit('/', 1)[-1], flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', sorted(found)[-1], 'lhotse', 'kaldialign', 'kaldifst', 'sentencepiece', 'tensorboard', 'pypinyin'], check=True)
subprocess.run([sys.executable, '-u', '/tmp/code/asr/vi_train.py', 'run', '--work', W, '--out', OUT, *__MORE__], check=True, cwd='/tmp/code')
'''


def entry(sha: str, more: list[str]) -> str:
    code = ENTRY.replace('__SHA__', sha).replace('__MORE__', repr(more))
    compile(code, 'entry.py', 'exec')
    return code


def material_kernel(kdir: str, sha: str, more: list[str]) -> None:
    """材料だけを作る CPU のノートブック。出力を GPU の回につなぐ（kernel --with-material）。torch も k2 も要らない。"""
    from asr.kaggle_asr import _user, _write
    u = _user()
    code = ENTRY.split('v, py, cu =')[0].replace('import torch\n', '').replace('__SHA__', sha) + (
        "subprocess.run([sys.executable, '-u', '/tmp/code/asr/vi_train.py', 'material', '--work', W, '--out', OUT, *%r], check=True, cwd='/tmp/code')\n" % more)
    compile(code, 'entry.py', 'exec')
    _write(kdir, code, {
        'id': f'{u}/{MATERIAL}', 'title': MATERIAL, 'code_file': 'entry.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': False, 'enable_internet': True, 'dataset_sources': [f'{u}/{x}' for x in (YODAS, *([SHORT] if '--pieces' in more else []))],
        'competition_sources': [], 'kernel_sources': [], 'model_sources': []})


def kernel(kdir: str, sha: str, short: bool, with_material: bool = False) -> None:
    from asr.kaggle_asr import _user, _write
    u = _user()
    _write(kdir, entry(sha, ['--short'] if short else []), {
        'id': f'{u}/{SLUG}', 'title': SLUG, 'code_file': 'entry.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': True, 'enable_internet': True, 'dataset_sources': [f'{u}/{x}' for x in (YODAS, V2)], 'competition_sources': [],
        'kernel_sources': [f'{u}/{MATERIAL}'] if with_material else [], 'model_sources': [], 'machine_shape': 'NvidiaTeslaT4'})


def show(out: str) -> int:
    from asr.kaggle_asr import kernel_log_text
    text = kernel_log_text(sorted(glob.glob(f'{out}/*.log'))[0])
    keep = re.compile(r'^(torch|学ぶ|epoch|元のモデル|割合|RESULT|\{)|Error|error:|assert')
    print('\n'.join(x[:400] for x in text.split('\n') if keep.search(x))[-9000:])
    if not os.path.exists(out + '/result.json'):
        return 1
    r = json.load(open(out + '/result.json', encoding='utf-8'))
    print('✅ 合格' if not r['bad'] else '❌ ' + ' / '.join(r['bad']))
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('kernel')
    p1.add_argument('dir')
    p1.add_argument('--sha', required=True)
    p1.add_argument('--short', action='store_true')
    p1.add_argument('--with-material', action='store_true', help='先に作った材料（material のノートブックの出力）をつなぐ')
    p1.add_argument('--material', nargs=argparse.REMAINDER, help='材料だけを作る CPU のノートブックにする。後ろは material に渡す（--short --yodas-hours 10 --pieces 1200 --prev ...）')
    p2, p4 = sub.add_parser('run'), sub.add_parser('material')
    for q in (p2, p4):
        q.add_argument('--work', required=True)
        q.add_argument('--out', required=True)
        q.add_argument('--short', action='store_true')
        q.add_argument('--yodas-hours', type=float, default=YODAS_HOURS, help='YODAS から学ぶ時間（Colab で別の組を並べるとき）')
        q.add_argument('--pieces', type=int, default=0, help='1〜3 語の切れ端を学ぶ本数（v4 から）')
        q.add_argument('--prev', default=V2, help='比べる相手の重みのデータセット（v4 は magi-asr-vi-trained-vi-v3-half）')
    p2.add_argument('--until', type=float, default=0., help='学習を終える時刻（UNIX 時刻。0 = 決めない）')
    p3 = sub.add_parser('show')
    p3.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'kernel' and a.material is not None:
        material_kernel(a.dir, a.sha, a.material)
    elif a.cmd == 'kernel':
        kernel(a.dir, a.sha, a.short, a.with_material)
    elif a.cmd == 'run':
        run(a.work, a.out, a.short, a.until, a.yodas_hours, a.pieces, a.prev)
    elif a.cmd == 'material':
        os.makedirs(a.work, exist_ok=True)
        t0 = time.time()
        d = material(a.work, a.short, a.yodas_hours, a.pieces)
        keep(d, a.out, stamp(a.short, a.yodas_hours, a.pieces, a.prev))
        print({k: (len(v), round(sum(len(x) for x, _ in v) / SR / 3600, 2)) for k, v in d.items()}, round(time.time() - t0), '秒', flush=True)
    else:
        sys.exit(show(a.out))
