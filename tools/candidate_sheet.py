"""受け取った学習の結果から、候補を判定へ渡すときの 1 枚を作る: 終わっていない組、学習が捨てられた組、本番・元のモデルとの差、重みの元、自分で書いた行の残った数、教えた型。

  python tools/candidate_sheet.py <top.tar か lab_report.tar.gz を開いたフォルダ> [--top 5] [--partial]

終わっていない組があれば、順位を出さずに止まる（--partial = 終わった組だけの順位を出す）。数と名前だけを表示し、文は表示しない。
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'runner'))
import tpu_train as T  # noqa: E402

PROD = 'adapter_production_current'


def load(path: str) -> dict:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def roots(rid: str, name: str, runs: dict, seen=()) -> tuple:
    """重みの元をたどる → (最初の混ぜ合わせまでの道, 元の集まり)。元 = new（元のモデル）・本番・try:（保管場所の候補）・?（記録が無い）。"""
    v = next((v for v in (runs.get(rid) or {}).get('variants', []) if v['name'] == name), None)
    me = f'{rid}/{name}'
    if v is None or me in seen:
        return f'{me}（記録なし）', {'?'}
    parts, path, ends = [p for p, w in v['mix'] if w] if v.get('mix') else [v.get('init', 'new')], '', set()
    for p in parts:
        if p in ('new', PROD) or p.startswith('try:'):
            path, end = {'new': T.BASE, PROD: '本番'}.get(p, p), {p}
        else:
            path, end = roots(*p.split('/', 1), runs, (*seen, me))
        ends |= end
    return f"{me} ← {path if len(parts) == 1 else ' ＋ '.join(parts)}", ends


def last(x: dict, name: str) -> dict:
    return [r[name] for r in x['result'].values() if name in r][-1]


def unmoved(files: dict) -> dict:
    """{(run の id, 条件の名前): 理由}。学習が全部捨てられて、始めの重みのままの条件。前のコードの結果には印が無いので、点の中身が始めの重みとすべて同じかで見る。"""
    out = {}
    for rid, x in files.items():
        for v in x['run']['variants']:
            why, (a, _, b) = T.untrained(x, v), str(v.get('init')).partition('/')
            if not why and not v.get('mix') and v.get('scale', 1.0) == 1.0 and a in files and any(b in r for r in files[a]['result'].values()):
                me, start = last(x, v['name']), last(files[a], b)
                why = '始めの重みと点がすべて同じ' if all(me.get(k) == start.get(k) for k in ('diff', 'mx')) else ''
            if why:
                out[rid, v['name']] = why
    return out


def against_base(x: dict, row: dict) -> dict | None:
    """元のモデルとの差 {'plain', 'general'}。前のコードの結果には無いので、物差しから計算する。"""
    if row.get('base'):
        return row['base']
    if T.BASE not in (x.get('ref') or {}):
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        b = T.Session.__new__(T.Session).show({T.BASE: x['ref'][T.BASE]}, x['ref']['production'])[T.BASE]

    def general(r):
        part = [sum(d[f]['general'] for f in d) / len(d) for d in (r['diff'], r.get('mx')) if d and all('general' in v for v in d.values())]
        return sum(part) / len(part) if part else None
    g = general(row), general(b)
    return {'plain': round(row['plain'] - b['plain'], 3), 'general': None if None in g else round(g[0] - g[1], 3)}


def people(x: dict, row: dict) -> str:
    """人のまちがい（日→ベ）の数と、それを引く前の式の点。2 つの見方（学習の形・アプリの形）の平均で、かっこは本番。数えていない回は空。"""
    if 'before' not in row or not row.get('who'):
        return ''
    n = lambda views, k: sum(d.get(k, 0) for d in views.values()) / len(views)
    prod = x['ref']['production']
    return f"   前の式の点 {row['before']:+.2f} | " + '、'.join(f'{jp} {n(row["who"], k):g}（{n(prod, k):g}）' for k, jp in (('me', '足した私'), ('other', '足したほかの人'), ('lost', '落とした私')))


def sheet(out: str, top: int = 5, partial: bool = False) -> list:
    T.OUT = out
    files = {os.path.basename(os.path.dirname(p)): load(p) for p in sorted(glob.glob(os.path.join(out, '*', 'result.json')))}
    assert files, f'result.json がありません: {out}'
    p = os.path.join(out, 'unfinished.json')
    lack = {**(load(p) if os.path.exists(p) else {}), **T.unfinished(sorted(files))}
    say = []
    if lack:
        say.append('⚠️ 終わっていない組: ' + ' / '.join(f"{r}: {', '.join(v)}" for r, v in lack.items()))
        if not partial:
            raise SystemExit(say[0] + '\n⛔ 順位は出しません（終わった組だけを見るなら --partial）')
    runs = {rid: x['run'] for rid, x in files.items()}
    still = unmoved(files)
    if still:
        say.append(f'⚠️ 学習が捨てられて始めの重みのままの条件 {len(still)} 個（順位に入れない）: ' + ' / '.join(f'{r}/{n}' for r, n in still) + f"。理由: {'、'.join(sorted(set(still.values())))}")
    ranked = T.ranking(sorted(files), skip={(r, n) for r, v in lack.items() for n in v} | set(still))
    say.append(f'条件 {len(ranked)} 個、終わった run {len(files)} 個')
    for score, rid, v in ranked[:top]:
        x = files[rid]
        row = last(x, v['name'])
        b = against_base(x, row)
        path, ends = roots(rid, v['name'], runs)
        say.append(f'{rid}/{v["name"]}: 本番との差 {score:+.2f} | 元のモデルとの差 ' + ('測っていない ⚠️ この点だけで選ばない' if b is None else f"総合 {b['plain']:+.2f}" + (
            '' if b['general'] is None else f" 一般文 {b['general']:+.2f}" + (' ⚠️ 元のモデルより悪い' if b['general'] < -T.BELOW else ''))))
        say += [ln for ln in (people(x, row),) if ln]
        say.append(f'   重みの元: {path}')
        if ends - {'new'}:
            say.append(f"   ⚠️ 元のモデル以外から始まっています: {', '.join(sorted(ends - {'new'}))}（名前の入った材料を学んだ重みなら、候補にできない）")
    p = os.path.join(out, 'own_rows.json')
    if not os.path.exists(p):
        say.append('自分で書いた行の残った数: 記録なし（同じコードと材料で runner/own_rows.py を動かして数える）')
        return say
    for name, x in load(p).items():
        for fn, kinds in x['made'].items():
            n, by = sum(a for a, _ in kinds.values()), collections.Counter()
            for k, (_, b) in kinds.items():
                by[k.split()[0]] += b
            say.append(f"自分で書いた行（{name}）{fn}: {n} 行のうち {x['used'][fn]} 行を学習に使用。型: " + '、'.join(f'{k} {b}' for k, b in by.most_common()))
    return say


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--partial', action='store_true')
    a = ap.parse_args()
    print('\n'.join(sheet(a.out, a.top, a.partial)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
