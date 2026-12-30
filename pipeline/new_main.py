"""主な判定の新しい問題の採点と、「直した数 − 壊した数」での合否。
1 問 = {"id","sl","tl","src","ref","category","must":[正規表現, …],"never":[正規表現, …]}。must が全部あり never が無ければ正解。"""
import collections
import math
import re
import unicodedata

DIGITS = str.maketrans('०१२३४५६७८९０１２３４５６７８９', '01234567890123456789')
SCRIPT = {'ja': r'[ぁ-んァ-ヶ一-龥]', 'ne': r'[\u0900-\u097F]', 'vi': r'[A-Za-zÀ-ỹ]'}
FOREIGN = {'ja': r'[\u0900-\u097F]', 'ne': r'[ぁ-んァ-ヶ一-龥]', 'vi': r'[ぁ-んァ-ヶ一-龥\u0900-\u097F]'}


def norm(text: str) -> str:
    """数字の種類・空白・大文字と小文字をそろえる。"""
    return re.sub(r'\s+', ' ', pattern(text or '')).strip().lower()


def pattern(p: str) -> str:
    return unicodedata.normalize('NFC', p).translate(DIGITS)


def errors(q: dict, hyp: str) -> list:
    """この訳の誤りの種類。空なら正解。"""
    h, out = norm(hyp), []
    if not h:
        return ['empty']
    if '<|plamo:' in h:
        out.append('special_tok')
    if re.search(FOREIGN[q['tl']], h) or not re.search(SCRIPT[q['tl']], h):
        out.append('script')
    m = re.search(r'(.{4,20}?)\1{2,}', h)
    # 原文も同じ言葉を 3 回以上続けるときは、6 回までの繰り返しを正しい訳とみなす
    if m and not (re.search(r'(.{1,20}?)\1{2,}', norm(q['src'])) and len(m[0]) <= 6 * len(m[1])):
        out.append('repetition')
    out += [f'must{i}' for i, p in enumerate(q['must']) if not re.search(pattern(p), h, re.I)]
    out += [f'never{i}' for i, p in enumerate(q.get('never') or []) if re.search(pattern(p), h, re.I)]
    return out


def sign_p(a: int, b: int) -> float:
    """直した数 a と壊した数 b の両側の符号検定（McNemar の正確検定と同じ）。"""
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def verdict(rows: list, cand: list, base: list, alpha: float = 0.05) -> dict:
    """直した = 本番が間違えて候補が正解、壊した = 本番が正解して候補が間違い。
    合格 = 直した方が有意に多く、有意に悪くなった方向が無い。"""
    assert len(rows) == len(cand) == len(base), '問題と訳の数が違います'
    c, b = ([not errors(q, h) for q, h in zip(rows, hs)] for hs in (cand, base))
    way = [f"{q['sl']}->{q['tl']}" for q in rows]
    fixed = collections.Counter(w for w, x, y in zip(way, c, b) if x and not y)
    broken = collections.Counter(w for w, x, y in zip(way, c, b) if y and not x)
    f, k = sum(fixed.values()), sum(broken.values())
    by_dir = {w: {'fixed': fixed[w], 'broken': broken[w], 'net': fixed[w] - broken[w], 'p': round(sign_p(fixed[w], broken[w]), 6)} for w in sorted(set(way))}
    worse = [w for w, v in by_dir.items() if v['net'] < 0 and v['p'] < alpha]
    p = sign_p(f, k)
    # never = 意味が逆になる訳。数だけを見せる（合否には使わない）
    rev = lambda hs: sum(any(e.startswith('never') for e in errors(q, h)) for q, h in zip(rows, hs))
    return {'n': len(rows), 'base_wrong': b.count(False), 'base_right': b.count(True), 'fixed': f, 'broken': k, 'net': f - k, 'p': round(p, 6),
            'by_dir': by_dir, 'worse_dirs': worse, 'reversed': {'candidate': rev(cand), 'baseline': rev(base)},
            'ok': f > k and p < alpha and not worse}
