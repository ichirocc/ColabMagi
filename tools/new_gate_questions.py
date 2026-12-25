"""主な判定の新しい問題（JSONL）を検査し、似た文を外し、採点し、本番の正誤で 2 つに分ける。

問題は公開のリポジトリにも Actions のログにも出さない。画面に出すのは数と番号だけ（--show を付けたときだけ文を出す。書く担当が手元で使う）。
  python tools/new_gate_questions.py check   q.jsonl [--work DIR] [--train FILE ...] [--out clean.jsonl]
  python tools/new_gate_questions.py score   q.jsonl --hyp prod.jsonl [--show 20]
  python tools/new_gate_questions.py split   q.jsonl --hyp prod.jsonl --fail 1841 --out-dir DIR
  python tools/new_gate_questions.py compare DIR --base prod.jsonl --cand cand.jsonl
訳のファイルは 1 行に {"id": …, "hyp": …}（tools/phone_gap_cpu.py gen の newq の出力もそのまま読める）。
"""
import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), d) for d in ('pipeline', 'runner')]

DIRS = ('ja>ne', 'ne>ja', 'ja>vi', 'vi>ja')
DIGITS = str.maketrans('०१२३४५६७८९０１２３４５６７８９', '01234567890123456789')
SCRIPT = {'ja': r'[ぁ-んァ-ヶ一-龥]', 'ne': r'[\u0900-\u097F]', 'vi': r'[A-Za-zÀ-ỹ]'}
FOREIGN = {'ja': r'[\u0900-\u097F]', 'ne': r'[ぁ-んァ-ヶ一-龥]', 'vi': r'[ぁ-んァ-ヶ一-龥\u0900-\u097F]'}


def read(path: str) -> list:
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def write(path: str, rows: list) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def norm(text: str) -> str:
    """数字の種類と空白をそろえる。大文字と小文字は区別しない。"""
    import unicodedata
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text or '').translate(DIGITS)).strip().lower()


def hit(pattern: str, text: str) -> bool:
    return re.search(norm_pattern(pattern), text, re.IGNORECASE) is not None


def norm_pattern(pattern: str) -> str:
    import unicodedata
    return unicodedata.normalize('NFC', pattern).translate(DIGITS)


def errors(q: dict, hyp: str) -> list:
    """この訳の誤りの種類。空なら正解。"""
    h, out = norm(hyp), []
    if not h:
        return ['empty']
    if '<|plamo:' in h:
        out.append('special_tok')
    if re.search(FOREIGN[q['tl']], h) or not re.search(SCRIPT[q['tl']], h):
        out.append('script')
    if re.search(r'(.{4,20})\1{2,}', h):
        out.append('repetition')
    out += [f'must{i}' for i, p in enumerate(q['must']) if not hit(p, h)]
    out += [f'never{i}' for i, p in enumerate(q.get('never') or []) if hit(p, h)]
    return out


def faults(q: dict) -> list:
    """問題そのものの形の誤り。"""
    out = [f'{k} がない' for k in ('id', 'sl', 'tl', 'src', 'ref', 'category', 'must') if not q.get(k)]
    if out:
        return out
    if f"{q['sl']}>{q['tl']}" not in DIRS:
        return ['方向が違う']
    for p in q['must'] + (q.get('never') or []):
        try:
            if re.search(norm_pattern(p), ''):
                out.append('何にでも合う語がある')
        except re.error:
            return ['正規表現が読めない']
    if re.search(FOREIGN[q['sl']], q['src']) or not re.search(SCRIPT[q['sl']], q['src']):
        out.append('原文の文字が違う')
    out += [f'ref が {e} で落ちる' for e in errors(q, q['ref'])]
    return out


def near(rows: list, texts: dict, chunk: int = 20000) -> set:
    """texts（言葉 -> 文の集まり）と 0.7 以上似た問題の id。原文と正解訳の両方を見る。"""
    from similar import Similar
    out = set()
    for lang, all_texts in texts.items():
        part = sorted(all_texts)
        for i in range(0, len(part), chunk):
            sim = Similar({lang: set(part[i:i + chunk])})
            out |= {q['id'] for q in rows if q['id'] not in out
                    and any(sim(lang, q[t]) for l, t in ((q['sl'], 'src'), (q['tl'], 'ref')) if l == lang)}
    return out


def near_each_other(rows: list) -> set:
    """先に出た問題と似た問題の id（原文どうし）。"""
    import reboot_v2_pipeline as P
    out = set()
    for lang in ('ja', 'ne', 'vi'):
        qs = [q for q in rows if q['sl'] == lang]
        for i in range(0, len(qs), 200):
            head, block = [q for q in qs[:i] if q['id'] not in out], qs[i:i + 200]
            if head:
                out |= near([{**q, 'tl': ''} for q in block], {lang: {P._distill_norm(q['src']) for q in head}})
            kept = set()
            for q in block:
                if q['id'] in out:
                    continue
                if P._distill_too_similar(lang, q['src'], {lang: kept}) is not None:
                    out.add(q['id'])
                kept.add(P._distill_norm(q['src']))
    return out


def train_texts(paths: list) -> dict:
    import gzip
    import reboot_v2_pipeline as P
    out = collections.defaultdict(set)
    for p in paths:
        with (gzip.open if p.endswith('.gz') else open)(p, 'rt', encoding='utf-8') as f:
            for r in map(json.loads, filter(str.strip, f)):
                for l, t in (('src_lang', 'source'), ('tgt_lang', 'target'), ('tgt_lang', 'chosen')):
                    if r.get(l) and r.get(t):
                        out[r[l]].add(P._distill_norm(r[t]))
    return out


def check(rows: list, work: str = '', train: list = ()) -> tuple:
    """(残す問題, 理由ごとの id)。"""
    import reboot_v2_pipeline as P
    bad, seen = collections.defaultdict(list), set()
    good = []
    for q in rows:
        fs = faults(q) + (['id が重なる'] if q.get('id') in seen else [])
        seen.add(q.get('id'))
        for f in fs:
            bad[f].append(q.get('id'))
        if not fs:
            good.append(q)
    drops = [('問題どうしが似ている', near_each_other(good))]
    if work:
        drops.append(('今の判定の問題と似ている', near(good, P._distill_bench_index(work, P._load_rules_cfg(work)['pipeline']))))
    if train:
        drops.append(('学習の文と似ている', near(good, train_texts(train))))
    for name, ids in drops:
        if ids:
            bad[name] = sorted(ids)
    gone = set().union(*(ids for _, ids in drops))
    return [q for q in good if q['id'] not in gone], dict(bad)


def outputs(path: str, rows: list) -> dict:
    h = {r['id']: r.get('hyp', r.get('pred')) for r in read(path)}
    miss = [q['id'] for q in rows if q['id'] not in h]
    assert not miss, f'訳のない問題が {len(miss)} 問あります（例 {miss[:3]}）'
    return h


def table(rows: list, ok: dict, key) -> dict:
    out = collections.defaultdict(lambda: [0, 0])
    for q in rows:
        out[key(q)][0] += ok[q['id']]
        out[key(q)][1] += 1
    return {k: f'{a}/{n}（{a / n:.0%}）' for k, (a, n) in sorted(out.items())}


def digest(rows: list) -> str:
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def split(rows: list, hyp: dict, n_fail: int) -> tuple:
    """本番が間違えた n_fail 問と、正解した問題すべて。多すぎるときは id のハッシュ順に取る（中身を見て選ばない）。"""
    wrong = [q for q in rows if errors(q, hyp[q['id']])]
    right = [q for q in rows if not errors(q, hyp[q['id']])]
    assert len(wrong) >= n_fail, f'本番が間違えた問題は {len(wrong)} 問で、{n_fail} 問に足りません。書き足してください'
    keep = {q['id'] for q in sorted(wrong, key=lambda q: hashlib.sha256(q['id'].encode()).hexdigest())[:n_fail]}
    # 間違えた問題を減らした割合と同じだけ正解した問題も減らす。そうしないと、もとの割合が変わって候補に不利になる
    n_right = round(len(right) * n_fail / len(wrong))
    keep |= {q['id'] for q in sorted(right, key=lambda q: hashlib.sha256(q['id'].encode()).hexdigest())[:n_right]}
    return [q for q in wrong if q['id'] in keep], [q for q in right if q['id'] in keep]


def sign_p(a: int, b: int) -> float:
    """直した数 a と壊した数 b の両側の符号検定（McNemar の正確検定と同じ）。"""
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def compare(fail_rows: list, pass_rows: list, base: dict, cand: dict) -> dict:
    """直した数（本番が間違えた問題で正解）と、壊した数（本番が正解した問題で不正解）。"""
    drift = sum(not errors(q, base[q['id']]) for q in fail_rows) + sum(bool(errors(q, base[q['id']])) for q in pass_rows)
    assert not drift, f'分けたときと本番の正誤が違う問題が {drift} 問あります（本番の訳か採点が変わっています）'
    fixed = [q for q in fail_rows if not errors(q, cand[q['id']])]
    broken = [q for q in pass_rows if errors(q, cand[q['id']])]
    d = lambda qs: dict(sorted(collections.Counter(f"{q['sl']}>{q['tl']}" for q in qs).items()))
    return {'fail_n': len(fail_rows), 'pass_n': len(pass_rows), 'fixed': len(fixed), 'broken': len(broken), 'net': len(fixed) - len(broken),
            'p': round(sign_p(len(fixed), len(broken)), 6), 'fixed_by_dir': d(fixed), 'broken_by_dir': d(broken)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('check', 'score', 'split', 'compare'))
    ap.add_argument('path')
    ap.add_argument('--work', default='')
    ap.add_argument('--train', nargs='*', default=[])
    ap.add_argument('--hyp')
    ap.add_argument('--base')
    ap.add_argument('--cand')
    ap.add_argument('--fail', type=int, default=1841)
    ap.add_argument('--out')
    ap.add_argument('--out-dir')
    ap.add_argument('--show', type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == 'compare':
        f, p = (read(os.path.join(a.path, n)) for n in ('fail.jsonl', 'pass.jsonl'))
        print(json.dumps(compare(f, p, outputs(a.base, f + p), outputs(a.cand, f + p)), ensure_ascii=False, indent=1))
        return
    rows = read(a.path)
    if a.cmd == 'check':
        good, bad = check(rows, a.work, a.train)
        print(f'{len(rows)} 問 → 残り {len(good)} 問')
        for k, ids in bad.items():
            print(f'  {k}: {len(ids)} 問 {ids[:200]}')
        if a.out:
            write(a.out, good)
        return
    hyp = outputs(a.hyp, rows)
    if a.cmd == 'score':
        ok = {q['id']: not errors(q, hyp[q['id']]) for q in rows}
        print(f'正解 {sum(ok.values())}/{len(rows)}（{sum(ok.values()) / len(rows):.0%}）')
        for name, key in (('方向', lambda q: f"{q['sl']}>{q['tl']}"), ('分野', lambda q: q['category'])):
            print(name, json.dumps(table(rows, ok, key), ensure_ascii=False))
        for q in [q for q in rows if not ok[q['id']]][:a.show]:
            print(q['id'], errors(q, hyp[q['id']]), '|', q['src'], '|', hyp[q['id']], '|', q['ref'])
        return
    wrong, right = split(rows, hyp, a.fail)
    os.makedirs(a.out_dir, exist_ok=True)
    write(os.path.join(a.out_dir, 'fail.jsonl'), wrong)
    write(os.path.join(a.out_dir, 'pass.jsonl'), right)
    print(json.dumps({'fail': len(wrong), 'pass': len(right), 'fail_sha256': digest(wrong), 'pass_sha256': digest(right)}, indent=1))


if __name__ == '__main__':
    main()
