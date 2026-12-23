"""学習前の重みと学習した重みを混ぜたモデルを、無料の CPU の機械で測る（学習はしない）。

  python -m asr.mix_eval data D R                        # 評価に要る音だけを取り込む
  python -m asr.mix_eval run --a before_s3a --b model --x 0.8 --less "0 1 2 3" --data D --rl R --real ev --out x.json
  python -m asr.mix_eval report x*.json
  python asr/mix_eval.py blend A.ckpt B.ckpt --x 0.7 --out 出発点.ckpt      # 混ぜた重みを、学習の出発点に使える形で書く（kaggle_asr.START_MIX）

学び直したモデルは、学習に使った音に強くなるかわりに、ほかの音に少し弱くなることがある（12-23 の 3a では、FLEURS dev の誤りが 8.1% → 7.2% と下がったあと、
学習を続けるほど 7.5% まで戻った）。学習前 + x ×（学習後 − 学習前）と混ぜると、両方の良い所が残ることが多い（WiSE-FT, Wortsman ほか 2022）。

a と b は、保管場所の adopted/ にある重みの名前（before_s3a = 3a の前 = 学習前、before_s3b = 3b の前 = 3a のもの、model = いま採用中）。
less は、何も書かない（blank）の点数から引く数。採用したモデルは、雑音や日本語の声に何も書かないように学習したせいで、本物のふだんの会話でも、はっきりした声の
5 本に 1 本に何も書かなかった（12-23 の asr/ne_real.py。学習前のモデルは 40 本に 1 本）。割合を混ぜることと、この数を引くことは、どちらも学習なしで試せる。
本物の声（asr/ne_real.py の読み上げ・会話・数）も、同じ機械で一緒に測る。

x と less は「探す側」の音だけで選ぶ。選び方は、測る前に次のとおり決めた（pick）:
  いま採用中（x = 1、less = 0）と比べて、介護の用語・短い言葉・本物の声の数の正答が 1 点より多く落ちず、無音・環境音に書いた割合が 1 点より多く増えず、
  FLEURS dev の誤りが増えず、日本語の声に書いた割合が 10% 以下のものの中で、本物の会話の語の誤りがいちばん少ないもの。
  日本語の声を 10% まで許すのは、アプリでこのモデルが日本語の声を聞くのは、日本語のモデルの点数が低い 0〜5% の区間だけだから（最後は asr/lang_app.py で確かめる）。
  そのうえで「確かめる側」の会話で、x = 1、less = 0 との差の 95% の幅がすべて 0 より下のときだけ使う。
記録に出すのは数字だけ（文は出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import textnorm  # noqa: E402
from asr.ne_numbers import comparable  # noqa: E402

SETS = ['eval_explore', 'eval_care2', 'eval_short', 'eval_silence', 'eval_noise', 'eval_foreign']
REAL = ['read', 'talk', 'number']           # asr/ne_real.py の本物の声
NOW = (1.0, 0.0)                            # いま採用中のモデル（x, less）


def mix(a: dict, b: dict, x: float) -> dict:
    """a + x (b − a)。どちらかにしか無い重みがあれば止める。"""
    if a.keys() != b.keys():
        raise ValueError(f'重みの名前が合いません: {sorted(a.keys() ^ b.keys())[:5]}')
    return {k: (a[k].float() + x * (b[k].float() - a[k].float())).to(b[k].dtype) if b[k].is_floating_point() else b[k] for k in b}


def blend(a: str, b: str, x: float, out: str) -> None:
    """2 つの保存を混ぜた重みを、学習の出発点に使える形で書く。"""
    import torch
    from asr import asr_model as am
    ka, kb = (torch.load(f, map_location='cpu', weights_only=False) for f in (a, b))
    torch.save({'state_dict': mix(am.ckpt_weights(ka), am.ckpt_weights(kb), x), 'asr_meta': kb.get('asr_meta', {}), 'global_step': 0}, out)
    print(f'{os.path.basename(a)} → {os.path.basename(b)} の割合 {x} で混ぜた重みを出発点にします', flush=True)


def entries(data: str, rl: str) -> dict:
    """{セット: 探す側の目録}"""
    from asr import asr_model as am
    out = {}
    for name in SETS:
        es = am.read_manifest(f'{data}/manifests/{name}.jsonl') or am.read_manifest(f'{rl}/manifests/{name}.jsonl', root=f'{rl}/shards')
        out[name] = es[::2] if name == 'eval_silence' else [e for e in es if e.get('side', 'explore') == 'explore']  # 無音は側が無いので偶数番
        if not out[name]:
            raise SystemExit(f'{name} の目録がありません')
    return out


def fetch_data(data: str, rl: str) -> None:
    """目録を取り、そこに載っている音の塊だけを取る（学習用も含めた全部は 12GB ある）。"""
    from asr import kaggle_asr as ka
    where = {data: ka.DATA_SLUG, rl: ka.RL_SLUG}

    def get(dst: str, pattern: str) -> None:
        rc, out = ka._kaggle('kernels', 'output', f'{ka._user()}/{where[dst]}', '-p', dst, '--page-size', '200', '--file-pattern', pattern, tries=2)
        if rc:
            raise SystemExit(f'{where[dst]} を取れません: {out[-300:]}')
    for d in (data, rl):
        for s in ('shards', 'manifests', 'tokenizer'):
            os.makedirs(f'{d}/{s}', exist_ok=True)
        get(d, r'^(?!.*\.bin$)')
    need = {data: set(), rl: set()}
    for es in entries(data, rl).values():
        for e in es:
            need[rl if str(e.get('root', '')).startswith(rl) else data].add(e['shard'])
    for d, names in need.items():
        get(d, '(' + '|'.join(re.escape(n) for n in sorted(names)) + ')$')
        lost = [n for n in names if not os.path.exists(f'{d}/shards/{n}')]
        print(where[d], len(names), '個の塊を取りました', f'足りないもの {lost}' if lost else '', flush=True)
        if lost:
            raise SystemExit(1)


def fetch_weights(names: list[str], work: str) -> dict:
    """保管場所から、要る重みだけを取り出す。{名前: ファイル}"""
    from asr import kaggle_asr as ka
    want = {n: 'adopted/model.ckpt' if n == 'model' else f'adopted/model_{n}.ckpt' for n in names}
    with tarfile.open(ka.fetch_store(work + '/store')) as t:
        have = {os.path.normpath(m.name): m for m in t}
        for n, p in want.items():
            with t.extractfile(have[p]) as r, open(f'{work}/{n}.ckpt', 'wb') as w:
                while buf := r.read(1 << 24):
                    w.write(buf)
    return {n: f'{work}/{n}.ckpt' for n in names}


def hear(recog, arrays: list, tag: str) -> list[list[str]]:
    """less の数ごとの、文の一覧。"""
    t, out = time.time(), None
    for s in range(0, len(arrays), 256):
        got = recog(arrays[s:s + 256])
        out = got if out is None else [a + b for a, b in zip(out, got)]
    print(tag, len(arrays), '本', f'{time.time() - t:.0f} 秒', flush=True)
    return [[textnorm.normalize(h) for h in hs] for hs in out]


def measure(recog, data: str, rl: str, limit: int = 0) -> list[list[dict]]:
    """less の数ごとに、1 本ごとの数字。"""
    from asr import asr_model as am
    rows = []
    for name, ents in entries(data, rl).items():
        if limit:
            ents = ents[::max(1, len(ents) // limit)][:limit]
        audio = am.ShardAudio(ents, f'{data}/shards', None, train=False)
        for q, hyps in enumerate(hear(recog, [audio.audio(i) for i in range(len(ents))], name)):
            if q == len(rows):
                rows.append([])
            for i, (e, h) in enumerate(zip(ents, hyps)):
                want, got = comparable(e['text']), comparable(h)
                d, n = textnorm.cer_counts(want, got)
                hits = [y for _, y in textnorm.term_hits_v2(e['text'], h)] if name == 'eval_care2' else []
                rows[q].append({'set': name, 'i': i, 'd': d, 'n': n, 'wrote': int(bool(h)), 'exact': int(got == want), 'terms': [sum(hits), len(hits)]})
    return rows


def measure_real(recog, ev: str, limit: int = 0) -> list[list[dict]]:
    """本物の声。d と n は語で数える。探す側と確かめる側は、会話は録音で、数は話す人で、読み上げは 1 本おきに分ける。"""
    from asr import ne_real as nr
    from asr.ne_input import SR, room
    every, rows = list(enumerate(json.load(open(ev + '/list.json', encoding='utf-8')))), []
    for kind in REAL:
        rs = [(i, r) for i, r in every if r['kind'] == kind and r['dur'] < 27][:limit or None]
        xs = [np.concatenate([room(np.fromfile(f"{ev}/{r['file']}", '<i2').astype(np.float32) / 32768, i), np.zeros(SR // 2, np.float32)]) for i, r in rs]
        parts = sorted({r['rec'] for _, r in rs}) if kind == 'talk' else []
        for q, hyps in enumerate(hear(recog, xs, kind)):
            if q == len(rows):
                rows.append([])
            for (i, r), h in zip(rs, hyps):
                a, b = nr.form(r['ref']).split(), nr.form(h).split()
                half = parts.index(r['rec']) if kind == 'talk' else r['who'] if kind == 'number' else i
                rows[q].append({'set': kind, 'i': i, 'd': nr.distance(a, b), 'n': len(a), 'wrote': int(bool(h)), 'exact': int(nr.said(h) == nr.said(r['ref'])),
                                'terms': [0, 0], 'side': ('explore', 'confirm')[half % 2]})
    return rows


def table(rows: list[dict], side: str = 'explore') -> dict:
    """side は本物の声だけに効く（ほかは、もともと探す側だけを測る）。"""
    by = {s: [r for r in rows if r['set'] == s and r.get('side', side) == side] for s in SETS + REAL}
    care = by['eval_care2']

    def rate(name: str, k: str) -> float:
        return 100 * sum(r[k] for r in by[name]) / max(1, len(by[name]))

    def wrong(name: str) -> float:
        return 100 * sum(r['d'] for r in by[name]) / max(1, sum(r['n'] for r in by[name]))
    return {'dev': wrong('eval_explore'), 'care': wrong('eval_care2'), 'terms': 100 * sum(r['terms'][0] for r in care) / max(1, sum(r['terms'][1] for r in care)),
            'short': rate('eval_short', 'exact'), 'silence': rate('eval_silence', 'wrote'), 'noise': rate('eval_noise', 'wrote'),
            'foreign': rate('eval_foreign', 'wrote'), 'read': wrong('read'), 'talk': wrong('talk'), 'lost': 100 - rate('talk', 'wrote'), 'number': rate('number', 'exact')}


def diff(rows: list[dict], ref: list[dict], name: str = 'eval_explore', side: str = 'explore') -> tuple[float, float, float]:
    """同じ音どうしの、誤りの差（点）と 95% の幅。"""
    a, b = ([r for r in rs if r['set'] == name and r.get('side', side) == side] for rs in (rows, ref))
    if [(r['i'], r['n']) for r in a] != [(r['i'], r['n']) for r in b]:
        raise ValueError('比べる音が揃っていません')
    v = np.array([[x['d'] - y['d'], x['n']] for x, y in zip(a, b)], float)
    s = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].sum(1)
    lo, hi = np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5])
    return float(100 * v[:, 0].sum() / v[:, 1].sum()), float(lo), float(hi)


def pick(res: dict) -> tuple[float, float]:
    """res = {(x, less): 1 本ごとの数字}。使う (x, less) を返す（決め方は上の説明）。"""
    now, ok = table(res[NOW]), []
    for k, rows in res.items():
        t = table(rows)
        if k != NOW and all(t[n] >= now[n] - 1 for n in ('terms', 'short', 'number')) and all(t[n] <= now[n] + 1 for n in ('silence', 'noise')) \
                and t['dev'] <= now['dev'] and t['foreign'] <= 10:
            ok.append((t['talk'], k))
    best = min(ok)[1] if ok else NOW
    return best if best != NOW and diff(res[best], res[NOW], 'talk', 'confirm')[2] < 0 else NOW


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('data'); p.add_argument('data'); p.add_argument('rl')
    p = sub.add_parser('run')
    for k in ('--a', '--b', '--x', '--data', '--rl', '--real', '--out'):
        p.add_argument(k, required=True)
    p.add_argument('--less', default='0')
    p.add_argument('--work', default='/tmp/mix')
    p.add_argument('--limit', type=int, default=0)
    p = sub.add_parser('blend'); p.add_argument('a'); p.add_argument('b'); p.add_argument('--x', type=float, required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'blend':
        return blend(a.a, a.b, a.x, a.out)
    if a.cmd == 'data':
        return fetch_data(a.data, a.rl)
    if a.cmd == 'run':
        import torch
        from asr import asr_model as am, kaggle_asr as ka
        os.makedirs(a.work, exist_ok=True)
        f = fetch_weights([a.a, a.b], a.work)
        wa, wb = (am.ckpt_weights(torch.load(f[n], map_location='cpu', weights_only=False)) for n in (a.a, a.b))
        ka.fetch_base(a.work + '/base.nemo')
        model = am.build_model(a.work + '/base.nemo', f'{a.data}/tokenizer')
        am.apply_freeze(model, ka.FULL_LAYERS)
        am.load_trainable(model, mix(wa, wb, float(a.x)))
        less = [float(z) for z in a.less.split()]
        recog = lambda xs: am.transcribe(model, xs, batch_sec=60, device='cpu', less=less)  # noqa: E731  # 長い声を 240 秒分まとめると、メモリ 16GB で落ちる
        both = zip(less, measure(recog, a.data, a.rl, a.limit), measure_real(recog, a.real, a.limit))
        json.dump([{'x': float(a.x), 'less': z, 'a': a.a, 'b': a.b, 'rows': m + r} for z, m, r in both], open(a.out, 'w'))
        return
    got = [g for p in a.files for g in json.load(open(p))]
    res = {(g['x'], g['less']): g['rows'] for g in sorted(got, key=lambda g: (g['x'], g['less']))}
    print(f'{got[0]["a"]} → {got[0]["b"]}。どれも「探す側」の音。会話と読み上げは語の誤り、dev と介護の文は文字の誤り')
    for (x, z), rows in res.items():
        t = table(rows)
        print(f'x {x:4.2f} less {z:3.1f}: 会話 {t["talk"]:.1f}%（空 {t["lost"]:.1f}%） 読み上げ {t["read"]:.1f}% 数 {t["number"]:.1f}% ｜ dev {t["dev"]:.2f}% 介護の文 {t["care"]:.2f}% '
              f'用語 {t["terms"]:.1f}% 短い言葉 {t["short"]:.1f}% ｜ 書いた: 無音 {t["silence"]:.1f}% 環境音 {t["noise"]:.1f}% 日本語 {t["foreign"]:.1f}%')
    if NOW in res:
        k = pick(res)
        print(f'使うもの: x = {k[0]:.2f}、less = {k[1]:.1f}')
        for name in ('talk', 'read') if k != NOW else ():
            d, lo, hi = diff(res[k], res[NOW], name, 'confirm')
            print(f'確かめる側の{name}: いま {table(res[NOW], "confirm")[name]:.1f}% → {table(res[k], "confirm")[name]:.1f}%（差 {d:+.1f} 点、95% の幅 {lo:+.1f}〜{hi:+.1f}）')


if __name__ == '__main__':
    main()
