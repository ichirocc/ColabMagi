"""ネパール語の数詞 -> アラビア数字（評価用の写し）。

正本は MagiTranslator app/src/main/java/nie/translator/rtranslator/jane/NeNumberNormalizer.java（main 503fd4d, 2026-12-21）。
アプリでは ne->ja 翻訳の入口で音声認識の結果にもかかるので、ASR 側のアプリには重ねて入れない（二重変換を防ぐ）。
ここは評価（認識結果と正解の両方をそろえてから比べる）専用。表を変えるときは正本に合わせて写し直す。
"""
import re

WORDS = [
    ('एघार', 11),
    ('बाह्र', 12),
    ('तेह्र', 13),
    ('चौध', 14),
    ('पन्ध्र', 15),
    ('सोह्र', 16),
    ('सत्र', 17),
    ('अठार', 18),
    ('उन्नाइस', 19),
    ('उन्नाईस', 19),
    ('बिस', 20),
    ('बीस', 20),
    ('एक्काइस', 21),
    ('एक्काईस', 21),
    ('बाइस', 22),
    ('बाईस', 22),
    ('तेइस', 23),
    ('तेईस', 23),
    ('चौबीस', 24),
    ('पच्चीस', 25),
    ('छब्बीस', 26),
    ('सत्ताइस', 27),
    ('सत्ताईस', 27),
    ('अट्ठाइस', 28),
    ('अठ्ठाइस', 28),
    ('अठ्ठाईस', 28),
    ('उनन्तीस', 29),
    ('तीस', 30),
    ('एकतीस', 31),
    ('बत्तीस', 32),
    ('तेत्तीस', 33),
    ('चौँतीस', 34),
    ('चौंतीस', 34),
    ('पैँतीस', 35),
    ('पैंतीस', 35),
    ('छत्तीस', 36),
    ('सैँतीस', 37),
    ('सैंतीस', 37),
    ('अठतीस', 38),
    ('अड्तीस', 38),
    ('उनन्चालीस', 39),
    ('चालिस', 40),
    ('चालीस', 40),
    ('एकचालीस', 41),
    ('बयालीस', 42),
    ('त्रिचालीस', 43),
    ('चवालीस', 44),
    ('पैँतालीस', 45),
    ('पैंतालिस', 45),
    ('पैंतालीस', 45),
    ('छयालीस', 46),
    ('सतचालीस', 47),
    ('अठचालीस', 48),
    ('उनन्चास', 49),
    ('पचास', 50),
    ('एकाउन्न', 51),
    ('बाउन्न', 52),
    ('त्रिपन्न', 53),
    ('चउन्न', 54),
    ('पचपन्न', 55),
    ('छपन्न', 56),
    ('सन्ताउन्न', 57),
    ('अन्ठाउन्न', 58),
    ('उनन्साठी', 59),
    ('साठी', 60),
    ('साठ्ठी', 60),
    ('एकसट्ठी', 61),
    ('बयसट्ठी', 62),
    ('त्रिसट्ठी', 63),
    ('चौँसट्ठी', 64),
    ('चौंसट्ठी', 64),
    ('पैँसट्ठी', 65),
    ('पैंसट्ठी', 65),
    ('छयसट्ठी', 66),
    ('सतसट्ठी', 67),
    ('अठसट्ठी', 68),
    ('उनन्सत्तरी', 69),
    ('सत्तरी', 70),
    ('एकहत्तर', 71),
    ('बहत्तर', 72),
    ('त्रिहत्तर', 73),
    ('चौहत्तर', 74),
    ('पचहत्तर', 75),
    ('छयहत्तर', 76),
    ('सतहत्तर', 77),
    ('अठहत्तर', 78),
    ('उनासी', 79),
    ('असी', 80),
    ('अस्सी', 80),
    ('एकासी', 81),
    ('बयासी', 82),
    ('त्रियासी', 83),
    ('चौरासी', 84),
    ('पचासी', 85),
    ('छयासी', 86),
    ('सतासी', 87),
    ('अठासी', 88),
    ('उनान्नब्बे', 89),
    ('नब्बे', 90),
    ('एकान्नब्बे', 91),
    ('बयान्नब्बे', 92),
    ('त्रियान्नब्बे', 93),
    ('चौरान्नब्बे', 94),
    ('पन्चानब्बे', 95),
    ('छयान्नब्बे', 96),
    ('सन्तान्नब्बे', 97),
    ('अन्ठान्नब्बे', 98),
    ('उनान्सय', 99),
]
SMALL = [
    ('एक', 1),
    ('दुई', 2),
    ('तीन', 3),
    ('चार', 4),
    ('पाँच', 5),
    ('छ', 6),
    ('सात', 7),
    ('आठ', 8),
    ('नौ', 9),
    ('दस', 10),
    ('दश', 10),
]
NUM = {}
for _w, _v in WORDS:
    NUM[_w] = _v
for _w, _v in SMALL:
    NUM.setdefault(_w, _v)
_DEV = '\u0900-\u097F'
_byl = lambda ws: sorted(ws, key=len, reverse=True)
_alt = lambda ws: '|'.join(re.escape(w) for w in _byl(ws))
_KEYS = [w for w, _ in WORDS]
_ANY = _KEYS + [w for w, _ in SMALL]
WORD_RE = re.compile(f'(?<![{_DEV}])({_alt(_KEYS)})(?![{_DEV}])')
FRAC_RE = re.compile(f'(?<![{_DEV}])(सवा|साढे|साढ़े|पौने)\\s+({_alt(_ANY)}|[0-9]+)(?![{_DEV}0-9])(\\s+बजे)?')
BIG_AFTER = re.compile(r'^\s*(सय|हजार|लाख|करोड)')
_N = f'(?:{_alt(list(NUM))}|[0-9]+(?:\\.[0-9]+)?)'
_G = _N + r'\s*(?:करोड|लाख|हजार|सय)'
BIG_RE = re.compile(f'(?<![{_DEV}0-9])(?:(?:सवा|साढे|साढ़े|पौने)\\s+)?{_G}(?:\\s+{_G})*(?:\\s+{_N})?(?![{_DEV}0-9])')
_MULT = (('करोड', 10000000), ('लाख', 100000), ('हजार', 1000), ('सय', 100))


def _digits(s):
    return ''.join(chr(ord('0') + ord(c) - ord('०')) if '०' <= c <= '९' else c for c in s)


def _val(w):
    return NUM[w] if w in NUM else int(w) if w.isdigit() else float(w)


def _dec(v):
    s = repr(float(v))
    return s[:-2] if s.endswith('.0') else s


def _big(m):
    span = m.group()
    tok = span.split()
    total = cur = adj = 0.0
    i0 = 0
    if tok[0] == 'सवा':
        adj, i0 = 0.25, 1
    elif tok[0].startswith('साढ'):
        adj, i0 = 0.5, 1
    elif tok[0] == 'पौने':
        adj, i0 = -0.25, 1
    for i in range(i0, len(tok)):
        t, mult = tok[i], None
        for u, f in _MULT:
            if t == u:
                mult, t = f, None
                break
            if t.endswith(u) and len(t) > len(u):
                mult, t = f, t[:-len(u)]
                break
        if t is not None:
            try:
                cur = _val(t) + (adj if i == i0 else 0)
            except (KeyError, ValueError):
                return span
            if mult is None and i + 1 < len(tok):
                continue
        if mult is not None:
            total += cur * mult
            cur = 0
    total += cur
    return str(round(total)) if total >= 1e7 else _dec(round(total * 100) / 100.0)


def _frac(s):
    def rep(m):
        if BIG_AFTER.search(s[m.end():]):
            return m.group()
        q, n, clock = m.group(1), int(_val(m.group(2))), m.group(3) is not None
        if clock:
            r = f'{n}:15' if q == 'सवा' else f'{n}:30' if q.startswith('साढ') else f'{12 if n == 1 else n - 1}:45'
            return r + ' बजे'
        return _dec(n + 0.25 if q == 'सवा' else n + 0.5 if q.startswith('साढ') else n - 0.25)
    return FRAC_RE.sub(rep, s)


def normalize(text):
    if not text:
        return text
    s = _frac(BIG_RE.sub(_big, _digits(text)))
    s = re.sub(f'(?<![{_DEV}])डेढ(?![{_DEV}])', '1.5', s)
    s = re.sub(f'(?<![{_DEV}])अढा(ई|इ)(?![{_DEV}])', '2.5', s)
    return WORD_RE.sub(lambda m: m.group() if BIG_AFTER.search(s[m.end():]) else str(NUM[m.group(1)]), s)
