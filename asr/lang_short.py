"""短い声（声が 1.2 秒まで）で、日本語とネパール語のどちらとするかの決め方を測る（12-31）。出すのは数だけ。

  python -m asr.lang_short run --ja ev_ja --ne ev --shard 0/4 --out p0.json
  python -m asr.lang_short report p*.json

実機の記録（12-31）で、小さい声の日本語の短い言葉 4 本がネパール語とされた。いまの決まりは、2 つのモデルの点数を比べずにネパール語を採るか、
ネパール語に 0.2〜0.25 の上乗せを付けて比べている。上乗せ B を短い声だけ変えると、どちらがどれだけ取られるかを見る。
声: 日本語 = SpeechBSD の 2 秒以下の返事と、会話から切った 0.5〜1.2 秒。ネパール語 = 1 つだけ言った数と、会話から切った 0.5〜1.2 秒。どれも公開の本物の声。
quiet = 同じ声を -61 dBFS まで下げ、16.5 dB 下に部屋の雑音を足したもの（記録の 4 本と同じ条件）。
"""
from __future__ import annotations

import argparse
import collections
import json
import unicodedata
import zlib

import numpy as np

SR, SHORT = 16000, 1.2
KINDS = {'ja_short': '日本語 短い返事', 'ja_crop': '日本語 会話の切れ端', 'number': 'ネパール語 数を 1 つ', 'ne_crop': 'ネパール語 会話の切れ端'}


def level(x):
    """声のある 20 ms の大きさ（アプリの loudSeconds と同じ、一番大きい所の 1 割より上）と、その長さ（秒）。"""
    f = np.sqrt(np.mean(x[:len(x) // 320 * 320].reshape(-1, 320) ** 2, axis=1) + 1e-14)
    on = f > 0.1 * f.max()
    return float(np.sqrt(np.mean(f[on] ** 2))), float(on.sum()) * 0.02


def crop(x, rng):
    m = int(SR * rng.uniform(0.5, 1.2))
    return max((x[a:a + m] for a in rng.integers(0, max(1, len(x) - m), 5)), key=lambda y: float(np.mean(y ** 2)))


def ends(x, rng, noise):
    """声の前後に、アプリの切り出しと同じような間（前 0.3〜0.6 秒、後 1.3 秒）。noise = 部屋の雑音の大きさ。"""
    y = np.concatenate([np.zeros(int(SR * rng.uniform(0.3, 0.6)), np.float32), x, np.zeros(int(SR * 1.3), np.float32)])
    w = np.fft.rfft(rng.standard_normal(len(y))) / np.sqrt(np.maximum(1, np.arange(len(y) // 2 + 1) * SR / len(y) / 100))   # 低い音が多い、部屋の雑音
    w = np.fft.irfft(w, len(y))
    return (y + w * noise / np.sqrt(np.mean(w ** 2))).astype(np.float32)


def run(a):
    import onnxruntime as ort
    import soundfile as sf
    from asr.ja_compare import Parakeet
    from asr.ne_digits import V2
    first = ort.InferenceSession

    def one(f, so, **k):
        so.intra_op_num_threads = 1
        return first(f, so, **k)
    ort.InferenceSession = one
    ja, ne = Parakeet('ja_v5', a.ja_model), Parakeet('v2_model', V2)
    clips = [('ja_short' if r['set'] == 'short' else 'ja_crop', f"{a.ja}/{r['wav']}") for r in map(json.loads, open(a.ja + '/list.jsonl', encoding='utf-8')) if r['set'] in ('short', 'conv')]
    clips += [('number' if r['kind'] == 'number' else 'ne_crop', f"{a.ne}/{r['file']}") for r in json.load(open(a.ne + '/list.json', encoding='utf-8')) if r['kind'] in ('number', 'talk')]
    k, n = map(int, a.shard.split('/'))
    out = []
    by = collections.defaultdict(list)
    for c in clips:
        by[c[0]].append(c)
    todo = [c for v in by.values() for c in sorted(v, key=lambda c: zlib.crc32(c[1].encode()))[:a.most]]
    for kind, path in todo[k::n]:
        rng = np.random.default_rng(zlib.crc32(path.split('/')[-1].encode()))
        x = sf.read(path, dtype='float32')[0] if path.endswith(('.wav', '.flac')) else np.fromfile(path, '<i2').astype(np.float32) / 32768
        x = crop(x, rng) if kind.endswith('crop') else x
        rms, sec = level(x)
        for how in ('plain', 'quiet'):
            y = ends(x, rng, 1e-4) if how == 'plain' else ends(x * (10 ** (-61 / 20) / rms), rng, 10 ** (-77.5 / 20))
            r = {'kind': kind, 'how': how, 'sec': sec, 'id': path.split('/')[-1]}
            for name, m in (('ja', ja), ('ne', ne)):
                t = m.text(i for i, _ in m.decode(m.encode(m.mel(np.concatenate([y, np.zeros(SR // 2, np.float32)])))))
                r[name] = [len(t), round(m.score, 4), any(unicodedata.name(c, '').startswith(('CJK', 'HIRA', 'KATA')) for c in t), sum(c.isalnum() for c in t)]
            out.append(r)
    json.dump(out, open(a.out, 'w'))


def decide(r, b=None):
    """いまの決まり（Recognizer.parakeetFirstInDual と TwoLanguageRule）。b = 短い声だけ、ネパール語をいつも「日本語の点数 - b」以上のときに限る。"""
    (jn, js, script, letters), (nn, ns, _, _) = r['ja'], r['ne']
    short, sure = r['sec'] <= SHORT, jn > 0 and script and js >= -0.3
    real = jn > 0 and script and js >= -1.2 and not (js < -0.6 and letters < 7)        # shortUnsure（dualGuard）
    ok = b is None or not short or not real or ns >= js - b
    if nn and (not sure or js < -0.16) and ns >= -0.5 and ok:
        return 'ne'
    if sure and short and js < -0.06 and nn and ns >= js - (0.25 if b is None else b):
        return 'ne'
    if sure:
        return 'ja'
    two = nn > 0 and ns >= -0.8
    if real and two:
        return 'ne' if ns + (0.2 if b is None or not short else b) > js else 'ja'
    return 'ja' if real else 'ne' if two else ''


def report(files):
    rows = [r for f in files for r in json.load(open(f)) if r['sec'] <= SHORT]
    half = lambda r: zlib.crc32(r['id'].encode()) >> 8 & 1
    for how in ('plain', 'quiet'):
        for h in (0, 1):
            print(f"\n{'ふつうの大きさ' if how == 'plain' else '-61 dBFS、雑音との差 16.5 dB'} / {'線を選ぶ半分' if h == 0 else '確かめる半分'}（ネパール語とした・日本語とした・何も出さない）")
            for b in (None, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0, -0.05, -0.1, -0.15):
                line = f"  {'いま' if b is None else f'B={b:5.2f}'}"
                for k, name in KINDS.items():
                    c = collections.Counter(decide(r, b) for r in rows if r['kind'] == k and r['how'] == how and half(r) == h)
                    line += f" | {name} {c['ne']}・{c['ja']}・{c['']}"
                print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest='cmd', required=True)
    p = s.add_parser('run')
    for x in ('--ja', '--ne', '--shard', '--out', '--ja-model'):
        p.add_argument(x, required=True)
    p.add_argument('--most', type=int, default=500)
    p = s.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else report(a.files)


if __name__ == '__main__':
    main()
