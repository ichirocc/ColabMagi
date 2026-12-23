"""学習前の重みと学習した重みを混ぜたモデルを、無料の CPU の機械で測る（学習はしない）。

  python -m asr.mix_eval data D R                        # 評価に要る音だけを取り込む
  python -m asr.mix_eval run --a before_s3a --b model --x 0.8 --data D --rl R --out x.json
  python -m asr.mix_eval report x*.json

学び直したモデルは、学習に使った音に強くなるかわりに、ほかの音に少し弱くなることがある（12-23 の 3a では、FLEURS dev の誤りが 8.1% → 7.2% と下がったあと、
学習を続けるほど 7.5% まで戻った）。学習前 + x ×（学習後 − 学習前）と混ぜると、両方の良い所が残ることが多い（WiSE-FT, Wortsman ほか 2022）。

a と b は、保管場所の adopted/ にある重みの名前（before_s3a = 3a の前 = 学習前、before_s3b = 3b の前 = 3a のもの、model = いま採用中）。
割合 x は「探す側」の音だけで選ぶ。選び方は、測る前に次のとおり決めた（pick）:
  いま採用中（x = 1）と比べて、介護の用語・短い言葉が 1 点より多く落ちず、無音・環境音・日本語の声に書いた割合が 1 点より多く増えないものの中で、
  FLEURS dev の誤りがいちばん少ないもの。ただし、x = 1 との差の 95% の幅がすべて 0 より下のときだけ。そうでなければ x = 1 のまま。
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


def mix(a: dict, b: dict, x: float) -> dict:
    """a + x (b − a)。どちらかにしか無い重みがあれば止める。"""
    if a.keys() != b.keys():
        raise ValueError(f'重みの名前が合いません: {sorted(a.keys() ^ b.keys())[:5]}')
    return {k: (a[k].float() + x * (b[k].float() - a[k].float())).to(b[k].dtype) if b[k].is_floating_point() else b[k] for k in b}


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


def measure(recog, data: str, rl: str, limit: int = 0) -> list[dict]:
    from asr import asr_model as am, eval_asr as ev
    rows = []
    for name, ents in entries(data, rl).items():
        if limit:
            ents = ents[::max(1, len(ents) // limit)][:limit]
        t, audio = time.time(), am.ShardAudio(ents, f'{data}/shards', None, train=False)
        hyps, _ = ev.recognize(recog, [audio.audio(i) for i in range(len(ents))], tag=name)
        for i, (e, h) in enumerate(zip(ents, hyps)):
            want, got = comparable(e['text']), comparable(h)
            d, n = textnorm.cer_counts(want, got)
            hits = [y for _, y in textnorm.term_hits_v2(e['text'], h)] if name == 'eval_care2' else []
            rows.append({'set': name, 'i': i, 'd': d, 'n': n, 'wrote': int(bool(h)), 'exact': int(got == want), 'terms': [sum(hits), len(hits)]})
        print(name, len(ents), '本', f'{time.time() - t:.0f} 秒', flush=True)
    return rows


def table(rows: list[dict]) -> dict:
    by = {s: [r for r in rows if r['set'] == s] for s in SETS}
    care = by['eval_care2']

    def rate(name: str, k: str) -> float:
        return 100 * sum(r[k] for r in by[name]) / max(1, len(by[name]))

    def cer(name: str) -> float:
        return 100 * sum(r['d'] for r in by[name]) / max(1, sum(r['n'] for r in by[name]))
    return {'dev': cer('eval_explore'), 'care': cer('eval_care2'), 'terms': 100 * sum(r['terms'][0] for r in care) / max(1, sum(r['terms'][1] for r in care)),
            'short': rate('eval_short', 'exact'), 'silence': rate('eval_silence', 'wrote'), 'noise': rate('eval_noise', 'wrote'),
            'foreign': rate('eval_foreign', 'wrote')}


def diff(rows: list[dict], ref: list[dict]) -> tuple[float, float, float]:
    """同じ音どうしの、FLEURS dev の誤りの差（点）と 95% の幅。"""
    a, b = ([r for r in rs if r['set'] == 'eval_explore'] for rs in (rows, ref))
    if [(r['i'], r['n']) for r in a] != [(r['i'], r['n']) for r in b]:
        raise ValueError('比べる音が揃っていません')
    v = np.array([[x['d'] - y['d'], x['n']] for x, y in zip(a, b)], float)
    s = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].sum(1)
    lo, hi = np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5])
    return float(100 * v[:, 0].sum() / v[:, 1].sum()), float(lo), float(hi)


def pick(res: dict) -> float:
    """res = {x: 1 本ごとの数字}。使う割合を返す（決め方は上の説明）。"""
    one, ok = table(res[1.0]), []
    for x, rows in res.items():
        t = table(rows)
        if x != 1.0 and all(t[k] >= one[k] - 1 for k in ('terms', 'short')) and all(t[k] <= one[k] + 1 for k in ('silence', 'noise', 'foreign')) \
                and diff(rows, res[1.0])[2] < 0:
            ok.append((t['dev'], x))
    return min(ok)[1] if ok else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('data'); p.add_argument('data'); p.add_argument('rl')
    p = sub.add_parser('run')
    for k in ('--a', '--b', '--x', '--data', '--rl', '--out'):
        p.add_argument(k, required=True)
    p.add_argument('--work', default='/tmp/mix')
    p.add_argument('--limit', type=int, default=0)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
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
        rows = measure(lambda xs: am.transcribe(model, xs, device='cpu'), a.data, a.rl, a.limit)
        json.dump({'x': float(a.x), 'a': a.a, 'b': a.b, 'rows': rows}, open(a.out, 'w'))
        return
    got = [json.load(open(p)) for p in a.files]
    res = {g['x']: g['rows'] for g in sorted(got, key=lambda g: g['x'])}
    print(f'{got[0]["a"]} → {got[0]["b"]}。どれも「探す側」の音')
    for x, rows in res.items():
        t, d = table(rows), diff(rows, res[1.0]) if 1.0 in res else (0, 0, 0)
        print(f'x {x:4.2f}: FLEURS dev の誤り {t["dev"]:.2f}%（x=1 との差 {d[0]:+.2f} 点、95% の幅 {d[1]:+.2f}〜{d[2]:+.2f}） 介護の文の誤り {t["care"]:.2f}% 用語 {t["terms"]:.1f}% '
              f'短い言葉 {t["short"]:.1f}% 書いた: 無音 {t["silence"]:.1f}% 環境音 {t["noise"]:.1f}% 日本語 {t["foreign"]:.1f}%')
    if 1.0 in res:
        print(f'使う割合: x = {pick(res):.2f}')


if __name__ == '__main__':
    main()
