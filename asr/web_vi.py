"""web のベトナム語の動画と人の字幕（YODAS2 の vi000）が、次の学習の正解文に使えるかを測る。文は出さない。数字だけ。

  python -m asr.web_vi count --shard 0/4 --out c.json     字幕だけを数える（音は取らない）
  python -m asr.web_vi hear --shard 0/4 --out x.json      字幕と、アプリのモデル（vietasr-v2）の答えの食い違いを測る
  python -m asr.web_vi report c*.json x*.json
  python -m asr.web_vi confirm --shard 0/4 --out z0 --new DIR    v3 の確かめ（下の決まり。DIR = 書き出した新しいモデル）
  python -m asr.web_vi cut --shard 0/8 --out y0                 学習の材料を切り出す（下の決まり。音と文は Kaggle の非公開データセットへ）
  python -m asr.web_vi pieces --shard 0/4 --out p0 --new DIR     cut の学ぶ文から 1〜3 語の切れ端を作る（DIR = magi-asr-vi-yodas、下の決まり）

なぜ: 12-27 の追加学習は人が書き起こした医療の会話（VietMed、9.8 時間）だけで、ふだんの会話の正解文が足りない。人が付けた字幕なら量がある。
ただし字幕は、別の言葉への訳、要約、時刻のずれ、歌のことがある。考え方と線は asr/web_ne.py と同じ（モデルの答えに近い字幕は声と合う、動画ごとの
食い違いの真ん中の値で動画をまるごと選ぶ形も数える）。vi000 は塊が多いので、hear は STEP 塊に 1 つだけ聞く。
音声: CC BY で公開された YouTube の動画（YODAS2、CC BY 3.0）。音も文も配らない。

材料の決まり（12-28、学ぶ前に決めた。実行 52155657338 の照合で、食い違いの真ん中の値が 30% 未満の動画は全体の約 250 時間）:
CUT_STEP 塊に 1 つ（hear と重ならない位置）から、動画ごとに CHECK 本をモデルに聞かせ、食い違いの真ん中の値が VIDEO_OK 未満の動画だけを、まるごと使う。
1 本ずつの食い違いでは選ばない（モデルが間違える声ほど捨てることになるため）。1 本の動画から KEEP 本まで、始めから終わりまで均等に。
動画の 1/20（crc32 で決める）は学ばずに、ふだんの会話の試験に回す（字幕が正解なので、合否には使わず、目安にだけ使う）。

切れ端の決まり（12-28、v3 が 1 語の返事に何も書かないことが多い＝asr/vi_short.py で 77 本中 23 本、のため）: cut の学ぶ動画の文（held でないもの）
だけを公開中の v3 に聞かせ、字幕とまったく同じに書けた 4 語以上の文を、語の始まりの時刻で 1〜3 語に切り、前後に 0.25 秒の無音を足す。1 文から 1 本。
試験の動画（held）と FLEURS（asr/vi_short.py の試験）からは作らない。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import re
import subprocess
import tarfile
import zipfile
import zlib

import numpy as np

from asr import vi_text
from asr.ne_real import distance
from asr.web_ne import VIDEO, curl, times

BASE, API = (f'https://huggingface.co/{a}datasets/espnet/yodas2/{b}/main/data/vi000{c}' for a, b, c in (('', 'resolve', ''), ('api/', 'tree', '/text')))
MODEL = 'https://github.com/ichirocc/ColabMagi/releases/download/vietasr-v2/VietASR_v2.zip'      # 材料を選んだときのモデル（v2）
MODEL_V3 = 'https://github.com/ichirocc/ColabMagi/releases/download/vietasr-v3/VietASR_v3.zip'   # いまアプリに入っているモデル
SR, PER, NEAR, STEP = 16000, 6, 0.3, 16     # 1 本の動画から測る数、1 文として合う線、聞く塊の間隔
CUT_STEP, CHECK, VIDEO_OK, KEEP, HELD = 4, 6, 0.3, 40, 20
VI = set('àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ')


def names() -> list[str]:
    return sorted(x['path'].rsplit('/', 1)[1][:-5] for x in json.loads(curl(API)))


def reason(text: str, sec: float) -> str:
    """使えない理由。空なら使える: 1〜15 秒、ラテン文字でベトナム語の記号のつく音節が 3 割以上、注釈でない、話す速さ。"""
    words = re.findall(r'[^\W\d_]+', text.lower())
    if not words:
        return '文字なし'
    if any(not re.fullmatch(r'[a-z' + ''.join(VI) + ']+', w) for w in words):
        return '別の文字'
    if sum(any(c in VI for c in w) for w in words) < 0.3 * len(words):
        return '英語など'
    if re.search(r'[\[\]()♪【】<>]', text):
        return '注釈や歌'
    if not 1 <= sec <= 15:
        return '長さ'
    return '' if 1 <= len(text.split()) / sec <= 7 else '速さ'


def count(shard: int, of: int, out: str) -> None:
    why, videos, short = collections.Counter(), collections.Counter(), 0
    for n in names()[shard::of]:
        for r in json.loads(curl(f'{BASE}/text/{n}.json')):
            for k, v in r['text'].items():
                if not (t := times(k)):
                    continue
                w = reason(v.strip(), t[1] - t[0])
                why[w or '使える'] += t[1] - t[0]
                if not w:
                    videos[r['audio_id']] += t[1] - t[0]
                    short += len(v.split()) <= 3
    json.dump({'count': True, 'why': why, 'videos': videos, 'short': short}, open(out, 'w'))


def fetch(shard: int, of: int):
    """(音, 文, 動画, 使える秒) を順に。STEP 塊に 1 つ、動画ごとに PER 本まで、始めから終わりまで均等に。"""
    import soundfile as sf
    from scipy.signal import resample_poly
    for n in names()[::STEP][shard::of]:
        rows = {}
        for r in json.loads(curl(f'{BASE}/text/{n}.json')):
            got = [(*t, v.strip()) for k, v in sorted(r['text'].items()) if (t := times(k)) and not reason(v.strip(), t[1] - t[0])]
            if got:
                step = max(1, len(got) // PER)
                rows[r['audio_id']] = (got[step // 2::step][:PER], sum(b - a for a, b, _ in got))
        p = subprocess.Popen(['curl', '-fsSL', '--retry', '5', f'{BASE}/audio/{n}.tar.gz'], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode='r|gz') as t:
            for m in t:
                v = m.name.rsplit('/', 1)[-1].rsplit('.', 1)[0]
                if not m.isfile() or v not in rows:
                    continue
                with sf.SoundFile(io.BytesIO(t.extractfile(m).read())) as f:
                    g = math.gcd(f.samplerate, SR)
                    for a, b, text in rows[v][0]:
                        if b * f.samplerate > f.frames:
                            continue
                        f.seek(int(a * f.samplerate))
                        x = f.read(int((b - a) * f.samplerate), dtype='float32', always_2d=True).mean(axis=1)
                        yield resample_poly(x, SR // g, f.samplerate // g).astype(np.float32), text, v, rows[v][1]
        p.wait()


def model(url: str = MODEL):
    import sherpa_onnx
    zipfile.ZipFile(io.BytesIO(curl(url))).extractall('vi_model')
    f = [f'vi_model/VietASR/VietASR_{x}' for x in ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')]
    return sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f[0], decoder=f[1], joiner=f[2], tokens=f[3], num_threads=4, decoding_method='greedy_search')


def hear(shard: int, of: int, out: str) -> None:
    r, res = model(), []
    for x, text, video, sec in fetch(shard, of):
        s = r.create_stream()
        s.accept_waveform(SR, np.concatenate([x, np.zeros(SR // 2, np.float32)]))
        r.decode_stream(s)
        a, b = vi_text.norm(text).split(), vi_text.norm(s.result.text).split()
        if a:
            res.append({'video': video, 'hours': sec / 3600, 'dur': len(x) / SR, 'words': len(a), 'err': distance(a, b), 'empty': not b})
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def cut(shard: int, of: int, out: str) -> None:
    """選んだ動画の字幕と音を {out}/audio.npy（int16 をつないだもの）と {out}/rows.json（文、始め、長さ、動画、試験か）に書く。"""
    import os
    import soundfile as sf
    from scipy.signal import resample_poly
    r, audio, rows, seen, pos = model(), [], [], collections.Counter(), 0
    os.makedirs(out, exist_ok=True)

    def text_of(x: np.ndarray) -> str:
        s = r.create_stream()
        s.accept_waveform(SR, np.concatenate([x, np.zeros(SR // 2, np.float32)]))
        r.decode_stream(s)
        return s.result.text
    for n in names()[1::CUT_STEP][shard::of]:
        subs = {}
        for v in json.loads(curl(f'{BASE}/text/{n}.json')):
            got = [(*t, x.strip()) for k, x in sorted(v['text'].items()) if (t := times(k)) and not reason(x.strip(), t[1] - t[0])]
            if got:
                subs[v['audio_id']] = got
        p = subprocess.Popen(['curl', '-fsSL', '--retry', '5', f'{BASE}/audio/{n}.tar.gz'], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode='r|gz') as t:
            for m in t:
                v = m.name.rsplit('/', 1)[-1].rsplit('.', 1)[0]
                if not m.isfile() or v not in subs:
                    continue
                with sf.SoundFile(io.BytesIO(t.extractfile(m).read())) as f:
                    g, sr, frames = math.gcd(f.samplerate, SR), f.samplerate, f.frames
                    x = f.read(dtype='float32', always_2d=True).mean(axis=1)
                pieces = [(a, b, s) for a, b, s in subs[v] if b * sr <= frames]
                clip = lambda a, b: resample_poly(x[int(a * sr):int(b * sr)], SR // g, sr // g).astype(np.float32)  # noqa: E731
                step = max(1, len(pieces) // CHECK)
                far = [distance(w := vi_text.norm(s).split(), vi_text.norm(text_of(clip(a, b))).split()) / max(1, len(w)) for a, b, s in pieces[step // 2::step][:CHECK]]
                seen['動画'] += 1
                if not far or float(np.median(far)) >= VIDEO_OK:
                    continue
                held = zlib.crc32(v.encode()) % HELD == 0
                step = max(1, len(pieces) // KEEP)
                for a, b, s in pieces[step // 2::step][:KEEP]:
                    y = np.clip(clip(a, b) * 32767, -32768, 32767).astype(np.int16)
                    audio.append(y)
                    rows.append({'text': s, 'at': pos, 'n': len(y), 'video': v, 'held': held})
                    pos += len(y)
                seen['使う動画'] += 1
        p.wait()
    np.save(f'{out}/audio.npy', np.concatenate(audio) if audio else np.zeros(0, np.int16))
    json.dump(rows, open(f'{out}/rows.json', 'w'), ensure_ascii=False)
    learn = [x for x in rows if not x['held']]
    print(f'動画 {seen["動画"]} 本のうち {seen["使う動画"]} 本を使う。学ぶ {len(learn)} 本 {sum(x["n"] for x in learn) / SR / 3600:.1f} 時間'
          f'（3 語まで {sum(len(x["text"].split()) <= 3 for x in learn)} 本）、試験 {len(rows) - len(learn)} 本')


def pieces(shard: int, of: int, out: str, src: str) -> None:
    """上の切れ端の決まりで {out}/audio.npy と {out}/rows.json（cut と同じ形、piece = True）を書く。src = magi-asr-vi-yodas を置いた場所。"""
    import glob
    import os
    import random
    r, g, audio, rows, seen, pos = model(MODEL_V3), random.Random(11 + shard), [], [], collections.Counter(), 0
    os.makedirs(out, exist_ok=True)
    pad = np.zeros(SR // 4, np.int16)
    k = 0
    for f in sorted(glob.glob(f'{src}/rows_*.json')):
        a = np.load(f.replace('rows_', 'audio_').replace('.json', '.npy'), mmap_mode='r')
        for row in json.load(open(f, encoding='utf-8')):
            k += 1
            if row['held'] or k % of != shard:
                continue
            seen['文'] += 1
            x = np.asarray(a[row['at']:row['at'] + row['n']])
            ref = vi_text.norm(row['text']).split()
            s = r.create_stream()
            s.accept_waveform(SR, np.concatenate([x.astype(np.float32) / 32768, np.zeros(SR // 2, np.float32)]))
            r.decode_stream(s)
            if len(ref) < 4 or vi_text.norm(s.result.text).split() != ref:
                continue
            starts = [t for tok, t in zip(s.result.tokens, s.result.timestamps) if tok.startswith((' ', '▁'))]
            said = s.result.text.lower().split()                          # 文はモデルの書き方のまま（norm は声調の位置を動かすため）
            if len(starts) != len(ref) or len(said) != len(ref):
                seen['時刻が合わない'] += 1
                continue
            n = min(1 + seen['切れ端'] % 3, len(ref) - 2)                    # 文の初めと終わりの語は避ける
            i = g.randrange(1, len(ref) - n)
            lo, hi = int((starts[i] - .05) * SR), int((starts[i + n] - .02) * SR)
            if hi - lo < SR // 10:
                continue
            y = np.concatenate([pad, x[lo:hi], pad])
            audio.append(y)
            rows.append({'text': ' '.join(said[i:i + n]), 'at': pos, 'n': len(y), 'video': row['video'], 'held': False, 'piece': True})
            pos += len(y)
            seen['切れ端'] += 1
            seen[f'{n} 語'] += 1
    np.save(f'{out}/audio.npy', np.concatenate(audio) if audio else np.zeros(0, np.int16))
    json.dump(rows, open(f'{out}/rows.json', 'w'), ensure_ascii=False)
    print('切れ端', dict(seen), f'{pos / SR / 3600:.2f} 時間')


def confirm(shard: int, of: int, out: str, new: str) -> None:
    """v3 の確かめ（12-28、測る前に決めた）: 学習の材料（cut）にも、2 組から選ぶのにも使っていない塊（hear と同じ STEP 塊に 1 つ。cut の 1::4 とは重ならない）の
    動画で、公開中の v2 と新しいモデルを同じ字幕で比べる。動画は v2 の食い違いの真ん中の値が VIDEO_OK 未満のものだけ（v2 に有利な選び方。新しいモデルには厳しい側）。
    新しいモデルの語の誤りが、動画ごとに引き直した 95% の幅で 0 より下なら、確かめられたとする。"""
    import sherpa_onnx
    def rec(f: list[str]):
        return sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f[0], decoder=f[1], joiner=f[2], tokens=f[3], num_threads=4, decoding_method='greedy_search')
    old = model()
    nf = [f'{new}/{x}' for x in ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')]
    if not all(__import__('os').path.exists(f) for f in nf):
        nf = [f'{new}/VietASR_{x}' for x in ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')]
    nw = rec(nf)

    def said(r, x: np.ndarray) -> list[str]:
        st = r.create_stream()
        st.accept_waveform(SR, np.concatenate([x, np.zeros(SR // 2, np.float32)]))
        r.decode_stream(st)
        return vi_text.norm(st.result.text).split()
    res, cur = [], {}
    for x, text, video, _ in fetch(shard, of):
        a = vi_text.norm(text).split()
        if a:
            cur.setdefault(video, []).append((a, said(old, x), x))
    for video, rows in cur.items():
        if float(np.median([distance(a, b) / len(a) for a, b, _ in rows])) >= VIDEO_OK:
            continue
        for a, b, x in rows:
            res.append({'video': video, 'words': len(a), 'old': distance(a, b), 'new': distance(a, said(nw, x)), 'old_empty': not b})
    json.dump(res, open(out, 'w'))
    print(len(res), '本', len({r['video'] for r in res}), '動画')


def confirm_report(files: list[str]) -> None:
    import random
    rows = [r for f in files for r in json.load(open(f))]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['video']].append(r)
    vids, g = list(by), random.Random(5)
    rate = lambda rs, k: 100 * sum(r[k] for r in rs) / max(1, sum(r['words'] for r in rs))  # noqa: E731
    d = sorted(rate(x, 'new') - rate(x, 'old') for x in ([r for v in g.choices(vids, k=len(vids)) for r in by[v]] for _ in range(2000)))
    print(f'動画 {len(vids)} 本、字幕 {len(rows)} 本: 語の誤り v2 {rate(rows, "old"):.2f}% → 新しい {rate(rows, "new"):.2f}%、'
          f'差の 95% の幅 [{d[50]:.2f}, {d[1949]:.2f}] → {"確かめられた" if d[1949] < 0 else "確かめられない"}')


def report(files: list[str]) -> None:
    import statistics
    why, videos, short, rows = collections.Counter(), collections.Counter(), 0, []
    for f in files:
        d = json.load(open(f))
        if isinstance(d, dict):
            why.update(d['why']), videos.update(d['videos'])
            short += d['short']
        else:
            rows += d
    if why:
        print(f'字幕の長さの合計 {sum(why.values()) / 3600:.0f} 時間、使える字幕のある動画 {len(videos)} 本、3 語までの文 {short} 本')
        for k, v in why.most_common():
            print(f'{k}: {v / 3600:.1f} 時間')
        top = [v for _, v in videos.most_common()]
        print(f'使える分の中で、長い動画 10 本が占める割合 {sum(top[:10]) / max(1, sum(top)):.0%}')
    if not rows:
        return
    by = collections.defaultdict(list)
    for r in rows:
        by[r['video']].append(r)
    far = {v: statistics.median(r['err'] / r['words'] for r in rs) for v, rs in by.items()}
    print(f'聞いた字幕 {len(rows)} 本（塊の 1/{STEP}）、動画 {len(by)} 本、何も書かなかった {sum(r["empty"] for r in rows)} 本')
    for lo, hi in ((0, .15), (.15, .3), (.3, .45), (.45, .7), (.7, 1e9)):
        vs = [v for v in by if lo <= far[v] < hi]
        print(f'食い違いの真ん中の値 {lo:.0%} から {"" if hi > 1 else f"{hi:.0%}"}: 動画 {len(vs)} 本、使える字幕 {sum(by[v][0]["hours"] for v in vs):.1f} 時間'
              f'（全体ではこの約 {STEP} 倍）')
    ok = [r for v in by if far[v] < VIDEO for r in by[v]]
    if ok:
        print(f'{VIDEO:.0%} より近い動画の字幕 {len(ok)} 本: 語の食い違い {sum(r["err"] for r in ok) / sum(r["words"] for r in ok):.1%}、'
              f'{NEAR:.0%} 以内の字幕 {sum(r["err"] <= NEAR * r["words"] for r in ok) / len(ok):.0%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['count', 'hear', 'cut', 'pieces', 'confirm', 'report', 'confirm_report'])
    ap.add_argument('--new', default='')
    ap.add_argument('files', nargs='*')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.what in ('report', 'confirm_report'):
        (report if a.what == 'report' else confirm_report)(a.files)
    elif a.what in ('confirm', 'pieces'):
        (confirm if a.what == 'confirm' else pieces)(*map(int, a.shard.split('/')), a.out, a.new)
    else:
        {'count': count, 'hear': hear, 'cut': cut}[a.what](*map(int, a.shard.split('/')), a.out)
