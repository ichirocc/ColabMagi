"""自分で書いた行（data_prep.human_general の first のファイル）が、学習に使うファイルに何行残ったかを数え、落ちすぎていれば学習の前に止める。

  python runner/own_rows.py <材料のフォルダ> <学習データのフォルダ>     数えて、止まるべきかを表示する（学習はしない）

first の行は、方向ごとの枠や確認用の取り分けで、知らせも無く落ちることがある。途中の段の数では、あとの段で消えた分が見えないので、最後のファイル（Phase 1）に残った行で数える。
判定の問に似ていて外れた行（runner/similar.py）は落ちてよい。ファイルごとの合計だけを出し、種類は出さない（どの型の問があるかが分かるため）。文は表示しない。
"""
from __future__ import annotations

import collections
import json
import os
import sys

NAME = 'own_rows.json'
LOST = 0.1  # 種類と方向ごと、ファイルと方向ごとに、この割合を超えて落ちたら止める（計画の own_lost で変えられる）
FEW = 2     # この行数までは止めない（1 語だけの行や、数の書き方が違う行が落ちる分）


def _rows(path: str) -> list:
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def _key(r: dict) -> tuple:
    import reboot_v2_pipeline as P
    return r['src_lang'], r['tgt_lang'], P._norm_digits(r['source'].strip()), P._norm_digits(r['target'].strip())


def _kind(r: dict) -> str:
    return f"{r.get('kind') or r.get('domain') or '-'} {r['src_lang']}->{r['tgt_lang']}"


def count(work: str, cfg: dict, out: str) -> dict:
    """{ファイル: {'種類 方向': [書いた行, 残った行]}}。ファイルが無ければ None（パイプラインは知らせるだけで続けるため）。"""
    hg = cfg['data_prep'].get('human_general') or {}
    left = {_key(r) for r in _rows(os.path.join(out, cfg['pipeline']['train_phase1_jsonl']))}
    got = {}
    for fn in (hg.get('first') or []) if hg.get('enabled') else []:
        p = os.path.join(work, fn)
        if not os.path.isfile(p):
            got[fn] = None
            continue
        n = collections.defaultdict(lambda: [0, 0])
        for r in _rows(p):
            n[_kind(r)][0] += 1
            n[_kind(r)][1] += _key(r) in left
        got[fn] = dict(n)
    return got


def save(work: str, cfg: dict, out: str, made: dict | None = None) -> dict:
    """数を out/own_rows.json に書く。似た行を外す前に 1 回（made なし）、外したあとに 1 回（made = 前の数）。"""
    now = count(work, cfg, out)
    x = {'made': made if made is not None else now, 'used': {fn: v and sum(b for _, b in v.values()) for fn, v in now.items()}}
    with open(os.path.join(out, NAME), 'w', encoding='utf-8') as f:
        json.dump(x, f, ensure_ascii=False, indent=1)
    return x['made']


def lost(x: dict, share: float = LOST, ok: dict | None = None) -> list:
    """落ちすぎた分。ok = {'ファイル 種類 方向': 落ちてよい行数}（理由が分かっている分）。"""
    ok, bad = ok or {}, []
    for fn, kinds in x['made'].items():
        if kinds is None:
            bad.append(f'{fn}: 材料のファイルがありません')
            continue
        by, known = collections.defaultdict(lambda: [0, 0]), collections.Counter()
        for k, (n, b) in kinds.items():
            d = k.split()[-1]
            free = min(int(ok.get(f'{fn} {k}', 0)), n - b)
            known[d] += free
            by[d][0] += n
            by[d][1] += b
            if n - b - free > max(FEW, share * n):
                bad.append(f'{fn} {k}: {n} 行のうち {b} 行しか残っていません')
        if len(kinds) > len(by):
            bad += [f'{fn} {d}: 合わせて {n} 行のうち {b} 行しか残っていません' for d, (n, b) in by.items() if n - b - known[d] > max(FEW, share * n)]
    return bad


def show(x: dict, name: str = '') -> None:
    for fn, kinds in x['made'].items():
        if kinds is None:
            continue
        n, b = (sum(v[i] for v in kinds.values()) for i in (0, 1))
        print(f"🤝 自分で書いた行{name} {fn}: {n} 行のうち {b} 行が材料に入り、判定の問に似た {b - x['used'][fn]} 行を外して {x['used'][fn]} 行を学習に使う", flush=True)
        gone = {k: f'{a - c}/{a}' for k, (a, c) in kinds.items() if c < a}
        if gone:
            print(f'   落ちた行（種類と方向ごと）: {gone}', flush=True)


def check(out: str, plan: dict, name: str = '') -> dict:
    """out の数を表示し、落ちすぎていれば止める。計画の own_lost = 割合、own_lost_ok = {'ファイル 種類 方向': 行数}。"""
    with open(os.path.join(out, NAME), encoding='utf-8') as f:
        x = json.load(f)
    show(x, name)
    bad = lost(x, float(plan.get('own_lost', LOST)), plan.get('own_lost_ok'))
    if bad:
        raise SystemExit(f'⛔ 自分で書いた行が材料から消えています{name}。学習しません（直すか、理由が分かっている分は計画の own_lost_ok に書く）:\n   ' + '\n   '.join(bad))
    return x


def main(argv: list) -> int:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pipeline'))
    import reboot_v2_pipeline as P
    work, out = argv
    if not os.path.exists(os.path.join(out, NAME)):
        save(work, P._load_rules_cfg(work), out)
    check(out, {})
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
