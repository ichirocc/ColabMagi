"""ベトナム語の文を、書き方の違いを許して比べる（音声認識の比べ用）。

そろえるもの: 大文字小文字、句読点、声調記号を置く位置（hóa / hoá）、語末の i / y（kỹ / kĩ）、数字と数の言葉（2021 / hai nghìn không trăm hai mốt）、
数の言い方の違い（ngàn / nghìn、lẻ / linh、mốt / một、lăm / năm、tư / bốn、mươi / mười）。正解と、モデルの書いた文の、両方に同じ直しをかける。
誤りは 3 つに分ける: 語そのものの誤り、声調だけの誤り（ma / má）、字の記号も含む誤り（to / tô）。
"""
from __future__ import annotations

import re
import unicodedata

ONES = 'không một hai ba bốn năm sáu bảy tám chín'.split()
SAME = {'ngàn': 'nghìn', 'lẻ': 'linh', 'mốt': 'một', 'lăm': 'năm', 'nhăm': 'năm', 'tư': 'bốn', 'mươi': 'mười', 'tỉ': 'tỷ', 'bẩy': 'bảy', 'zero': 'không'}
NUM = {*ONES, 'mười', 'trăm', 'nghìn', 'triệu', 'tỷ', 'linh', 'phẩy', 'rưỡi'}
TONES = '\u0300\u0301\u0303\u0309\u0323'                                                      # huyền sắc ngã hỏi nặng
UNIT = {'%': 'phần trăm', 'km': 'ki lô mét', 'kg': 'ki lô gam', 'cm': 'xăng ti mét', 'mm': 'mi li mét', 'ml': 'mi li lít', 'mg': 'mi li gam', 'm': 'mét', 'g': 'gam', 'h': 'giờ',
        '°c': 'độ xê', '°': 'độ', '$': 'đô la'}


def below1000(n: int, full: bool) -> list[str]:
    h, t, o = n // 100, n // 10 % 10, n % 10
    w = [ONES[h], 'trăm'] if h or full else []
    if t:
        w += (['mười'] if t == 1 else [ONES[t], 'mười']) + ([ONES[o]] if o else [])
    elif o:
        w += (['linh'] if w else []) + [ONES[o]]
    return w


def words(n: int) -> list[str]:
    """整数の読み（そろえた後の形: mươi → mười、mốt → một、lăm → năm）。"""
    if not n:
        return ['không']
    w: list[str] = []
    for size, name in ((10**9, 'tỷ'), (10**6, 'triệu'), (1000, 'nghìn'), (1, '')):
        k, n = divmod(n, size)
        if k:
            w += (words(k) if k >= 1000 else below1000(k, bool(w))) + ([name] if name else [])
    return w


def spoken(m: re.Match) -> str:
    """数字の並び 1 つを読みに。1.200 と 1,200 は千の区切り、38,5 と 38.5 は小数、0 で始まる並びと 9 桁を超える並びは 1 字ずつ。"""
    s = m[0]
    if re.fullmatch(r'\d{1,3}([.,]\d{3})+', s):
        s = re.sub(r'[.,]', '', s)
    if s.isdigit():
        return ' '.join([ONES[int(c)] for c in s] if len(s) > 9 or len(s) > 1 and s[0] == '0' else words(int(s)))
    a, b = re.split(r'[.,]', s, maxsplit=1)
    b = re.sub(r'\D', '', b)
    return ' '.join(words(int(a)) + ['phẩy'] + ([ONES[int(c)] for c in b] if b[0] == '0' or len(b) > 2 else words(int(b))))


def norm(s: str) -> str:
    s = unicodedata.normalize('NFC', s).lower()
    s = re.sub(r'(\d)\s*(%|°c|°|\$|km|kg|cm|mm|ml|mg|m|g|h)(?![^\W\d_])', lambda m: f'{m[1]} {UNIT[m[2]]} ', s)
    s = re.sub(r'\d+(?:[.,]\d+)*', lambda m: f' {spoken(m)} ', s)
    d = unicodedata.normalize('NFD', s)
    # 声調記号は音節の最後へ動かす（置く位置の違いを無くす）。字の記号（â ê ô ơ ư ă đ）はそのまま
    d = re.sub(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*", lambda m: ''.join(c for c in m[0] if c not in TONES) + ''.join(c for c in m[0] if c in TONES), d)
    d = re.sub(r'(?<![^\W\d_])(h|k|l|m|s|t|v|b|n|r|d|đ|qu|gi|ch|th|tr|kh|ph|nh|ng|g|x)y(?=[\u0300-\u036f]*(?![^\W\d_]))', r'\1i', d)
    d = re.sub(r'[^\w\s\u0300-\u036f]|_', ' ', d)
    out: list[str] = []
    for w in d.split():
        if w in SHORT_D and out and out[-1] in TENS_D:                                          # hai mốt = hai mươi mốt（mươi を略した言い方）
            out.append(TEN_D)
        out.append(SAME_D.get(w, w))
    return ' '.join(out)


def _key(w: str) -> str:
    d = unicodedata.normalize('NFD', w)
    return ''.join(c for c in d if c not in TONES) + ''.join(c for c in d if c in TONES)


SAME_D = {_key(a): _key(b) for a, b in SAME.items()}
NUM_D = {_key(w) for w in NUM}
SHORT_D, TENS_D, TEN_D = {_key(w) for w in ('mốt', 'lăm', 'nhăm', 'tư')}, {_key(w) for w in ONES[2:]}, _key('mười')


def no_tone(w: str) -> str:
    return ''.join(c for c in w if c not in TONES)


def base(w: str) -> str:
    """声調記号も字の記号も外した、もとの字だけ。"""
    return ''.join(c for c in w if not unicodedata.combining(c)).replace('đ', 'd')


def align(a: list[str], b: list[str]) -> list[tuple[str | None, str | None]]:
    """語の対応（置きかえは 1、もとの字が同じ置きかえをわずかに優先）。"""
    n, m = len(a), len(b)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = i
    for j in range(1, m + 1):
        D[0][j] = j
    ba, bb = [base(x) for x in a], [base(x) for x in b]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0 if a[i - 1] == b[j - 1] else 0.999 if ba[i - 1] == bb[j - 1] else 1
            D[i][j] = min(D[i - 1][j - 1] + c, D[i - 1][j] + 1, D[i][j - 1] + 1)
    out, i, j = [], n, m
    while i or j:
        if i and j:
            c = 0 if a[i - 1] == b[j - 1] else 0.999 if ba[i - 1] == bb[j - 1] else 1
            if abs(D[i][j] - D[i - 1][j - 1] - c) < 1e-9:
                out.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
                continue
        if i and abs(D[i][j] - D[i - 1][j] - 1) < 1e-9:
            out.append((a[i - 1], None)); i -= 1
        else:
            out.append((None, b[j - 1])); j -= 1
    return out[::-1]


def errors(ref: str, hyp: str) -> dict[str, int]:
    """n = 正解の語数、wrong = 別の語、marks = 字の記号だけ違う、tone = 声調だけ違う、missing = 抜け、extra = 余り。"""
    e = dict.fromkeys(('n', 'wrong', 'marks', 'tone', 'missing', 'extra'), 0)
    for x, y in align(norm(ref).split(), norm(hyp).split()):
        e['n'] += x is not None
        if x is None:
            e['extra'] += 1
        elif y is None:
            e['missing'] += 1
        elif x != y:
            e['tone' if no_tone(x) == no_tone(y) else 'marks' if base(x) == base(y) else 'wrong'] += 1
    return e


def numbers(s: str) -> list[str]:
    """文の中の数（数の言葉が続く所）。1 語だけのものは、năm（年 / 五）や không（いいえ / 零）と区別できないので、数字で書いてあるときだけ数える。"""
    out, run = [], []
    for w in norm(s).split() + ['']:
        if w in NUM_D:
            run.append(w)
        else:
            if len(run) > 1:
                out.append(' '.join(run))
            run = []
    return out
