"""雑音消しが「声なし」とした部分を、Silero v5 の最高値で救う線を測る（公開の音だけ、CPU）。

  python -m asr.novoice_silero run --ev ev --car car --part silero_v5_part.onnx --shard 0/10 --out n0.json
  python -m asr.novoice_silero report n*.json

アプリ（magi.644 の枝）: denoise.rs が no voice（雑音を取ると大きいほうの 2 割の力が 20 dB より下がる）としたとき、
PartVoice.highest（Silero v5、512 サンプルずつ、前の 64 サンプルつき、毎回まっさらから）が線以上なら元の音のまま認識する。
音はアプリと同じく 80 Hz の高域通過（HighPass.java）を通してから測る。
声: ev の conv 400 文と、続く 3 文をつないだ長い文 130 本（7〜10 秒）に、cafe・home・music（ev）、車の中・バスの中
（DEMAND TCAR・TBUS、CC BY-SA 3.0）を SNR 10・5・0・−5 で重ねる。騒音だけ: ev の 120 本と、DEMAND の 2 種から 4〜10 秒を
120 本、それぞれ −40・−30・−20 dBFS。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import soundfile as sf

from asr.denoise import Denoiser
from asr.ja_compare import Parakeet, TAIL, load, mix

SR = 16000
V5 = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
SNRS = (10, 5, 0, -5)
KINDS = ('cafe', 'home', 'music', 'TCAR', 'TBUS')
LEVELS = (-40, -30, -20)
STEP, BEFORE = 512, 64


def high_pass(x):
    """HighPass.java と同じ 80 Hz の 2 次バターワース。"""
    from scipy.signal import lfilter
    w = 2 * np.pi * 80 / SR
    c, a = np.cos(w), np.sin(w) / (2 * np.sqrt(.5))
    b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2]) / (1 + a)
    return lfilter(b, [1, -2 * c / (1 + a), (1 - a) / (1 + a)], x).astype(np.float32)


def pieces(x):
    """denoise.rs の pieces(): 100 ms を 50 ms おきに、力の小さい順。"""
    if len(x) <= 1600:
        return np.array([np.mean(np.float64(x) ** 2) + 1e-10])
    return np.sort([np.mean(np.float64(x[i:i + 1600]) ** 2) + 1e-10 for i in range(0, len(x) - 1599, 800)])


def loudest(p):
    return p[-max(1, len(p) // 5):].mean()


def noisy_db(x):
    p = pieces(x)
    return float(10 * np.log10(loudest(p) / p[:max(1, len(p) // 10)].mean()))


def clipped(x):
    return np.mean(np.abs(x) >= .97) >= .01


class Part:
    """PartVoice.highest と同じ。"""
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])

    def __call__(self, x):
        n = (len(x) + STEP - 1) // STEP
        f = np.zeros((n, BEFORE + STEP), np.float32)
        for i in range(n):
            a = i * STEP - BEFORE
            seg = x[max(0, a):a + BEFORE + STEP]
            f[i, max(0, -a):max(0, -a) + len(seg)] = seg
        return float(self.s.run(None, {'frames': f})[0].max())


def car_clips(car):
    """DEMAND の 16 本のマイクのうち 4 本（各 5 分）をつないだもの。"""
    return {k: np.concatenate([sf.read(f'{car}/{k}/ch{c:02d}.wav', dtype='float32')[0] for c in (1, 5, 9, 13)]) for k in ('TCAR', 'TBUS')}


def jobs(ev, car):
    rows = load(ev)
    conv = [r for r in rows if r['set'] == 'conv']
    noise = [r for r in rows if r['set'] == 'noise']
    rng = np.random.default_rng(20261230)
    speech = [(r['wav'],) for r in conv]
    speech += [tuple(conv[i + j]['wav'] for j in range(3)) for i in range(0, min(390, len(conv) - 2), 3)]
    out = []
    for n, s in enumerate(speech):
        for m, snr in enumerate(SNRS):
            k = KINDS[(n + m) % len(KINDS)]
            out.append(('voice', s, k, snr, int(rng.integers(1 << 30))))
        for snr in (5, 0):
            out.append(('voice', s, 'TCAR', snr, int(rng.integers(1 << 30))))
    for r in noise:
        for lv in LEVELS:
            out.append(('noise', (r['wav'],), r['wav'].split('/')[-1].split('_')[1], lv, 0))
    for i in range(120):
        for lv in LEVELS:
            out.append(('noise', (), ('TCAR', 'TBUS')[i % 2], lv, int(rng.integers(1 << 30))))
    return out


def noise_of(ev, cars, kind, n, rng):
    if kind in cars:
        y = cars[kind]
    else:
        same = [r['wav'] for r in load(ev) if r['set'] == 'noise' and f'noise_{kind}_' in r['wav']]
        y = sf.read(f'{ev}/{same[rng.integers(len(same))]}', dtype='float32')[0]
    y = np.tile(y, n // len(y) + 2)
    a = int(rng.integers(len(y) - n))
    return y[a:a + n]


def sound(ev, cars, job):
    what, wavs, kind, lv, seed = job
    rng = np.random.default_rng(seed)
    if what == 'voice':
        gap = np.zeros(SR * 3 // 10, np.float32)
        parts = [sf.read(f'{ev}/{w}', dtype='float32')[0] for w in wavs]
        x = np.concatenate([p for q in parts for p in (q, gap)][:-1])
        return np.clip(mix(x, noise_of(ev, cars, kind, len(x), rng), lv), -1, 1).astype(np.float32)
    if wavs:
        x = sf.read(f'{ev}/{wavs[0]}', dtype='float32')[0]
    else:
        x = noise_of(ev, cars, kind, int(rng.integers(4 * SR, 10 * SR)), rng)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 10 ** (lv / 20)
    return np.clip(x, -1, 1).astype(np.float32)


def run(ev, car, part, shard, out):
    k, n = map(int, shard.split('/'))
    js = jobs(ev, car)[k::n]
    cars = car_clips(car)
    m, d, p = Parakeet('v5', V5), Denoiser('dpdfnet4.onnx', threads=4), Part(part)
    text = {r['wav']: r['text'] for r in load(ev)}
    res, t0 = [], time.time()
    hear = lambda y: m.text(j for j, _ in m.decode(m.encode(m.mel(np.concatenate([y, TAIL]).astype(np.float32)))))  # noqa: E731
    for i, job in enumerate(js):
        x = high_pass(sound(ev, cars, job))
        r = {'what': job[0], 'kind': job[2], 'level': job[3], 'text': '。'.join(text[w].rstrip('。') for w in job[1]) + '。' if job[0] == 'voice' else '',
             'sec': len(x) / SR, 'noisy': noisy_db(x), 'clipped': bool(clipped(x)), 'silero': p(x)}
        if r['noisy'] < 25 and not r['clipped']:
            c = d(x)
            r['drop'] = float(10 * np.log10(loudest(pieces(c)) / loudest(pieces(x))))
            if r['drop'] < -12:
                r['raw'] = hear(x)
                r['half'] = hear(.5 * x + .5 * c)
        res.append(r)
        if i % 50 == 49:
            print(i + 1, '/', len(js), '%.0f 秒' % (time.time() - t0), flush=True)
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False)


def report(files):
    import jacer
    from asr.ja_compare import bare
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    cer = lambda t, h: jacer.error_counts(t, h, 'cer_kana')  # noqa: E731
    lines = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    v = [r for r in rows if r['what'] == 'voice']
    z = [r for r in rows if r['what'] == 'noise']
    print(f'声のある音 {len(v)} 本、騒音だけ {len(z)} 本')
    for db in (-20, -24, -28):
        nv = [r for r in v if r.get('drop', 0) < db]
        nz = [r for r in z if r.get('drop', 0) < db]
        print(f'\n■ no voice の線 {db} dB: 声のある音で no voice {len(nv)} 本、騒音だけで no voice {len(nz)} 本（全 {len(z)}）')
        if db == -20:
            by = {}
            for r in nv:
                by.setdefault(f"{r['kind']} SNR{r['level']}", []).append(r)
            print('  声のある音の no voice の内訳:', ', '.join(f'{k} {len(b)}' for k, b in sorted(by.items())))
            for r in nv:
                e = cer(r['text'], r['raw'])
                r['e_raw'] = (e.errors, e.reference_chars)
                e = cer(r['text'], r['half'])
                r['e_half'] = (e.errors, e.reference_chars)
        for t in lines:
            saved = [r for r in nv if r['silero'] >= t]
            wrote = [r for r in nz if r['silero'] >= t and bare(r['raw'])]
            passed = [r for r in nz if r['silero'] >= t]
            msg = f'  線 {t:.1f}: 救える声 {len(saved)}/{len(nv)}、騒音だけが認識へ {len(passed)}/{len(nz)}（そこで字が書かれた {len(wrote)}）'
            if db == -20 and saved:
                er = sum(r['e_raw'][0] for r in saved) / max(1, sum(r['e_raw'][1] for r in saved))
                msg += f'、救った声の読みの誤り {100 * er:.1f}%'
            print(msg)
    print('\n騒音だけの no voice（-20 dB）を Silero 最高値で（種類・大きさごと）:')
    by = {}
    for r in z:
        if r.get('drop', 0) < -20:
            by.setdefault(f"{r['kind']} {r['level']} dBFS", []).append(r['silero'])
    for k, s in sorted(by.items()):
        s = np.array(s)
        print(f'  {k:18s} {len(s):3d} 本  中央 {np.median(s):.2f}  0.3 以上 {np.sum(s >= .3)}  0.5 以上 {np.sum(s >= .5)}')
    print('\n声のある音の no voice（-20 dB）の Silero 最高値:', sorted(round(r['silero'], 2) for r in v if r.get('drop', 0) < -20))
    print('騒音だけで字が書かれたもの（-20 dB の no voice、Silero 0.3 以上）:')
    for r in z:
        if r.get('drop', 0) < -20 and r['silero'] >= .3 and bare(r['raw']):
            print(f"  {r['kind']} {r['level']} dBFS silero {r['silero']:.2f}: {r['raw'][:30]}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument('cmd')
    a.add_argument('files', nargs='*')
    a.add_argument('--ev')
    a.add_argument('--car')
    a.add_argument('--part')
    a.add_argument('--shard')
    a.add_argument('--out')
    o = a.parse_args()
    if o.cmd == 'run':
        run(o.ev, o.car, o.part, o.shard, o.out)
    else:
        report(o.files)


if __name__ == '__main__':
    main()
