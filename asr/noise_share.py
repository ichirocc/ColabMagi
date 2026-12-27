"""大きな雑音の中で、雑音を減らした音をどれだけ混ぜるかを、騒がしさで変える案を測る（公開の声だけ、CPU）。

  python -m asr.noise_share run --ev ev --shard 0/8 --out s0.json       音を作って、混ぜる割合ごとに文字にする
  python -m asr.noise_share report --ev ev s*.json                     表と、割合の決め方（決める組・確かめる組）

今のアプリ（magi.543）: 騒がしい（noisy_db < 25）ときだけ、元の音と DPDFNet-4 の音を半分ずつ。
1 本ごとに割合 0・0.25・0.5・0.75 で文字にし、騒がしさ（noisy_db）から割合を選ぶ決まりを「決める組」で選び、「確かめる組」で今と比べる。
決める組 = ev の cafe10/cafe0/home10/home0・conv の前半・quiet。
確かめる組 = conv の後半 200 文に、ev の「声の無い音」（cafe・home・music）を SNR 20/10/5/0/−5 で重ねたもの（文も雑音の重ね方も決める組と別）。
合格の線（結果を見る前に決めた。RULE.md と同じ）は report が判定する。
"""
from __future__ import annotations

import argparse
import collections
import json
import time

import numpy as np
import soundfile as sf

from asr.denoise import Denoiser, loud
from asr.ja_compare import Parakeet, TAIL, load, bare, mix

SR = 16000
SHARES = (0.0, 0.25, 0.5, 0.75)
V5 = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'
DEV = ('cafe10', 'cafe0', 'home10', 'home0', 'conv', 'quiet')
SNRS = (20, 10, 5, 0, -5)


def noisy_db(x):
    """アプリの denoise.rs の noisy() と同じ量: 100 ms の大きいほうから 2 割の平均と、静かなほうから 1 割の平均の差（dB）。"""
    p = np.sort([np.mean(np.float64(w) ** 2) + 1e-10 for w in (x[i:i + 1600] for i in range(0, max(1, len(x) - 1599), 800))])
    return float(10 * np.log10(p[-max(1, len(p) // 5):].mean() / p[:max(1, len(p) // 10)].mean()))


def jobs(ev):
    rows = load(ev)
    conv = [r for r in rows if r['set'] == 'conv']
    first = {r['wav'].split('_', 1)[1] for r in rows if r['set'] == 'cafe0'}
    out = [(r['set'], r['wav'], r['text'], None) for r in rows if r['set'] in DEV and (r['set'] != 'conv' or r['wav'].split('_', 1)[1] in first)]
    out = [('dev_' + s, w, t, n) for s, w, t, n in out]
    noise = [r for r in rows if r['set'] == 'noise']
    rng = np.random.default_rng(20261228)
    held = [r for r in conv if r['wav'].split('_', 1)[1] not in first]
    for r in held:
        for snr in SNRS:
            out.append((f'test_snr{snr}', r['wav'], r['text'], (noise[rng.integers(len(noise))]['wav'], snr, int(rng.integers(1 << 30)))))
    for r in noise:
        out.append(('test_noiseonly', r['wav'], '', None))
    return out


def sound(ev, wav, extra):
    x = sf.read(f'{ev}/{wav}', dtype='float32')[0]
    if extra is None:
        return x
    nw, snr, seed = extra
    n = sf.read(f'{ev}/{nw}', dtype='float32')[0]
    r = np.random.default_rng(seed)
    n = np.tile(n, len(x) // len(n) + 2)
    a = int(r.integers(len(n) - len(x)))
    return np.clip(mix(x, n[a:a + len(x)], snr), -1, 1).astype(np.float32)


def run(ev, shard, out):
    k, n = map(int, shard.split('/'))
    js = jobs(ev)[k::n]
    m, d = Parakeet('v5', V5), Denoiser('dpdfnet4.onnx', threads=4)
    res, t0 = [], time.time()
    for i, (s, w, t, extra) in enumerate(js):
        x = sound(ev, w, extra)
        c = d(x)
        hyp = []
        for a in SHARES:
            y = (a * c + (1 - a) * x).astype(np.float32)
            hyp.append(m.text(j for j, _ in m.decode(m.encode(m.mel(np.concatenate([y, TAIL]))))))
        res.append({'set': s, 'wav': w, 'text': t, 'noisy': noisy_db(x), 'drop': float(20 * np.log10((loud(c) + 1e-6) / (loud(x) + 1e-6))), 'hyp': hyp})
        if i % 50 == 49:
            print(i + 1, '/', len(js), '%.0f 秒' % (time.time() - t0), flush=True)
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False)


def app_rule(r):
    """今のアプリ: 声なしなら空、騒がしければ半分、そうでなければ元の音。"""
    if r['drop'] < -20:
        return None
    return 2 if r['noisy'] < 25 else 0


def step_rule(cuts, shares):
    """騒がしさの段ごとに割合を変える決まり（cuts は dB の境、昇順。段は shares の番号）。"""
    def f(r):
        if r['drop'] < -20:
            return None
        return shares[int(np.searchsorted(cuts, r['noisy'], side='right'))]
    return f


def table(rows):
    """1 本ごと、割合ごとの (誤り, 正解の字数, 声が無いのに書いたか)。空（声なし）は最後の番号。"""
    import jacer
    for r in rows:
        r['e'] = []
        for h in r['hyp'] + ['']:
            if not bare(r['text']):
                r['e'].append((0, 0, bool(bare(h))))
            else:
                e = jacer.error_counts(r['text'], h, 'cer_kana')
                r['e'].append((e.errors, e.reference_chars, False))


def counts(rows, rule):
    return np.array([r['e'][-1 if (i := rule(r)) is None else i] for r in rows], float)


def cer(a):
    return 100 * a[:, 0].sum() / max(1, a[:, 1].sum())


def diff(a, b, rng):
    """b − a の誤り率（点）と、文を取り直したときの 95% の幅。"""
    i = rng.integers(0, len(a), (2000, len(a)))
    d = 100 * (b[i, 0].sum(1) / b[i, 1].sum(1) - a[i, 0].sum(1) / a[i, 1].sum(1))
    return cer(b) - cer(a), np.percentile(d, 2.5), np.percentile(d, 97.5)


def report(ev, files):
    rows = [r for f in files for r in json.load(open(f, encoding='utf-8'))]
    table(rows)
    by = collections.defaultdict(list)
    for r in rows:
        by[r['set']].append(r)
    print('組ごと: 本数、騒がしさ（中央値 dB）、割合 0/0.25/0.5/0.75 で固定したときと今のアプリの読みの誤り率（%）')
    for s in sorted(by):
        v = by[s]
        if s == 'test_noiseonly':
            print(f"{s:16s} {len(v):4d} 本 何か書いた 固定 {[sum(bool(bare(r['hyp'][i])) for r in v) for i in range(4)]} 今のアプリ {int(counts(v, app_rule)[:, 2].sum())}")
            continue
        fixed = ' / '.join(f'{cer(counts(v, lambda r, i=i: i)):.2f}' for i in range(4))
        print(f"{s:16s} {len(v):4d} 本 {np.median([r['noisy'] for r in v]):5.1f} dB  {fixed}  今 {cer(counts(v, app_rule)):.2f}")
    # 決める組で、境 2 つ（3 段）と各段の割合を全部試す。目的 = 決める組の雑音 4 組を合わせた誤りの数（静かな conv・quiet が今より悪くなる決まりは除く）
    dev = [r for r in rows if r['set'] in ('dev_cafe10', 'dev_cafe0', 'dev_home10', 'dev_home0')]
    calm = [r for r in rows if r['set'] in ('dev_conv', 'dev_quiet')]
    base_calm = counts(calm, app_rule)[:, 0].sum()
    best = None
    for c1 in range(0, 31, 2):
        for c2 in range(c1, 41, 2):
            for sh in np.ndindex(4, 4, 4):
                f = step_rule([c1, c2], sh)
                if counts(calm, f)[:, 0].sum() > base_calm:
                    continue
                e = counts(dev, f)[:, 0].sum()
                if best is None or e < best[0]:
                    best = (e, c1, c2, sh)
    e, c1, c2, sh = best
    print(f'決める組で選んだ決まり: 騒がしさ < {c1} dB → {SHARES[sh[0]]}、< {c2} dB → {SHARES[sh[1]]}、それ以上 → {SHARES[sh[2]]}'
          f'（決める組の雑音 4 組の誤り 今 {int(counts(dev, app_rule)[:, 0].sum())} → {int(e)}）')
    f = step_rule([c1, c2], sh)
    rng = np.random.default_rng(0)
    print('確かめる組（今のアプリ → 選んだ決まり、読みの誤り率、差と 95% の幅）')
    low = [r for r in rows if r['set'] in ('test_snr5', 'test_snr0', 'test_snr-5')]
    ok = True
    for s in [f'test_snr{x}' for x in SNRS]:
        a, b = counts(by[s], app_rule), counts(by[s], f)
        d, lo, hi = diff(a, b, rng)
        print(f'  {s:14s} {cer(a):.2f} → {cer(b):.2f}  {d:+.2f}（{lo:+.2f}〜{hi:+.2f}）')
        if s in ('test_snr20', 'test_snr10') and d > 0.1:
            ok = False
    a, b = counts(low, app_rule), counts(low, f)
    d, lo, hi = diff(a, b, rng)
    print(f'  SNR 5 以下まとめ {cer(a):.2f} → {cer(b):.2f}  {d:+.2f}（{lo:+.2f}〜{hi:+.2f}）')
    nz = by['test_noiseonly']
    w0, w1 = counts(nz, app_rule)[:, 2].sum(), counts(nz, f)[:, 2].sum()
    print(f'  声の無い音で何か書いた {int(w0)} → {int(w1)}')
    ok = ok and d <= -0.3 and hi < 0 and w1 <= w0
    print('合格' if ok else '不合格', '（線: SNR 5 以下まとめで 0.3 点以上良く、95% の幅の上が 0 未満。SNR 20・10 は 0.1 点を超えて悪くならない。声の無い音で書く数が増えない）')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run'); p.add_argument('--ev', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('--ev', required=True); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a.ev, a.shard, a.out)
    else:
        report(a.ev, a.files)


if __name__ == '__main__':
    main()
