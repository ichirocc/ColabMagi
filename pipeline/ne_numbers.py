"""ネパール語の数詞 -> アラビア数字（アプリと同じ前処理の写し）。

正本は MagiTranslator app/src/main/java/nie/translator/rtranslator/jane/NeNumberNormalizer.java（main 8b5240d, PR 162, 2026-12-24）。
アプリは ne->ja 翻訳の入口（forNeJa）で原文に必ず通す。学習と判定でも同じものを通し、アプリでモデルが見る文にそろえる。
Java の走査をそのまま写している（音声認識の評価用の asr/ne_numbers.py と同じ中身）。表や規則を変えたら写し直す
（tests/test_app_preprocess_gate.py がアプリのテストと同じ例で確かめる）。
"""
import re
from decimal import Decimal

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
    ('अट्ठाईस', 28),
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
UNITS = ['मिनेट', 'मिनट', 'घण्टा', 'घन्टा', 'घंटा', 'सेकेन्ड', 'दिन', 'हप्ता', 'वर्ष', 'बर्ष', 'साल', 'महिना', 'जना', 'वटा', 'ओटा', 'पटक', 'रुपैयाँ', 'रुपियाँ', 'बजे', 'किलो', 'ग्राम', 'लिटर', 'मिलि', 'मिटर', 'प्रतिशत', 'डिग्री', 'गते']
# 同じ数のほかの書き方（音声認識と人の文）。_fold がそろえるつづり（पच्चिस, पैतीस）は、書かなくてよい
FORMS = [
    ('अठारा', 18), ('उनाइस', 19), ('अठाइस', 28), ('उनतिस', 29), ('उन्तिस', 29), ('उन्चालिस', 39), ('ब्यालिस', 42), ('तिरचालिस', 43),
    ('चौवालिस', 44), ('सैतालिस', 47), ('उनपचास', 49), ('उनन्पचास', 49), ('एकावन्न', 51), ('बावन्न', 52), ('चौवन्न', 54), ('सन्तावन्न', 57),
    ('अन्ठावन्न', 58), ('एकसाठी', 61), ('बैसट्ठी', 62), ('छैसट्ठी', 66), ('सतसाठी', 67), ('छ्यासी', 86), ('ब्यानब्बे', 92), ('पञ्चानब्बे', 95),
    ('पंचानब्बे', 95), ('छ्यानब्बे', 96), ('त्रिपन', 53), ('चवन्न', 54), ('पचपन', 55), ('सत्ताउन्न', 57), ('अट्ठाउन्न', 58), ('उनान्साठी', 59),
    ('बासट्ठी', 62), ('पैसठी', 65), ('उनान्सत्तरी', 69), ('छिहत्तर', 76), ('त्रियाशी', 83), ('चौराशी', 84), ('उनन्सय', 99),
    ('तिन', 3), ('दुइ', 2), ('दूई', 2), ('पांच', 5),
]


def _fold(t):
    """数の言葉のつづりをそろえる: 長い i と短い i、鼻音の印、ट्ठ と ठ्ठ、न्नब्बे と नब्बे（पैंतीस, पैँतिस, पैतिस はどれも 35）。"""
    return t.replace('ी', 'ि').replace('ई', 'इ').replace('ँ', '').replace('ं', '').replace('ठ्ठ', 'ट्ठ').replace('न्नब्बे', 'नब्बे')


NUM = {}
WORD_11_99 = set()
for _w, _v in WORDS + FORMS + SMALL:
    NUM.setdefault(_fold(_w) if _v > 10 else _w, _v)
    if _v > 10:
        WORD_11_99.add(_fold(_w))
SCALE_WORDS = ('करोड', 'लाख', 'हजार', 'सय')
SCALE_VALUES = (10000000, 100000, 1000, 100)
HUNDRED, LIMIT = Decimal(100), Decimal('1e15')


def normalize(text):
    """失敗しても例外を出さず、元の文を返す（アプリと同じ）。"""
    if not text:
        return text
    try:
        return _normalize(text)
    except (ArithmeticError, ValueError, RecursionError):
        return text


def _word_char(c):
    return ('\u0900' <= c <= '\u097F' and c not in '\u0964\u0965') or '0' <= c <= '9'


def _isd(c):
    return '0' <= c <= '9'


def _digits(s):
    return ''.join(chr(ord('0') + ord(c) - ord('०')) if '०' <= c <= '९' else c for c in s if c not in '\u200c\u200d')


def _all_digits(t):
    return bool(t) and all(_isd(c) for c in t)


def _word(t):
    """数の言葉の値。数の言葉でなければ None。"""
    if t in NUM or len(t) > 20:
        return NUM.get(t)
    f = _fold(t)
    return NUM[f] if f in WORD_11_99 else None


def _number(t):
    v = _word(t)
    if v is not None:
        return Decimal(v)
    if len(t) > 15:
        return None
    if '.' not in t:
        return Decimal(t) if len(t) <= 12 and _all_digits(t) else None
    a, b = t.split('.', 1)
    return Decimal(t) if _all_digits(a) and _all_digits(b) else None


def _scale(t):
    return SCALE_VALUES[SCALE_WORDS.index(t)] if t in SCALE_WORDS else 0


def _attached_number(t):
    for u in SCALE_WORDS:
        if t.endswith(u) and len(t) > len(u):
            return _number(t[:-len(u)])
    return None


def _attached_scale(t):
    for u, v in zip(SCALE_WORDS, SCALE_VALUES):
        if t.endswith(u):
            return v
    return 0


def _quarters(t):
    return {'सवा': 1, 'साढे': 2, 'साढ़े': 2, 'साडे': 2, 'पौने': -1}.get(t, 0)


def _half(t):
    return Decimal('1.5') if t == 'डेढ' else Decimal('2.5') if t in ('अढाई', 'अढाइ', 'ढाई', 'ढाइ') else None


def _unit_or_scale(t):
    return t is not None and (_scale(t) > 0 or any(t.startswith(u) for u in UNITS))


HOURS, MEASURES, QUARTER = ('घण्टा', 'घन्टा', 'घंटा'), ('किलो', 'लिटर', 'मिटर', 'ग्राम', 'केजी', 'डिग्री'), Decimal('0.25')
PRESSURE, POINT = ('रक्तचाप', 'प्रेसर', 'बिपी', 'बीपी'), ('दशमलव', 'पोइन्ट', 'प्वाइन्ट', 'पोइण्ट')


def _quarter(n, q, unit):
    """सवा दुई घण्टा -> 2 घण्टा 15 मिनेट、सवा दुई किलो -> 2.25 किलो、साढे सैंतीस डिग्री -> 37.5 डिग्री（半分は体温だけ）。"""
    hs = _whole(n)
    if unit is None or hs is None or len(hs) > 3 or n <= 0 or (q == 2 and not unit.startswith('डिग्री')):
        return None
    for h in HOURS:
        if unit.startswith(h):
            m = int(hs) * 60 + q * 15
            return (f'{m // 60} {h} ' if m >= 60 else '') + f'{m % 60} मिनेट' + unit[len(h):]
    if unit.startswith(MEASURES):
        return f"{format((n + QUARTER * q).normalize(), 'f')} {unit}"
    return None


def _at(tok, joined, k):
    """空白だけをはさんで前の語に続く語。無ければ空。"""
    return tok[k] if 0 < k < len(tok) and joined[k] else ''


# केही सय 18、करिब सय 18 は「118」ではない
MANY = {'केही', 'कयौं', 'कैयौं', 'कैयन', 'थुप्रै', 'हरेक', 'प्रति', 'प्रत्येक', 'करिब', 'झन्डै', 'आधा'}
# 2 हजार 11मा、2 हजार 5 सयको: 位の語のある数の最後に付いた語尾。数を読む間だけ、細い空白で離しておく
_L = '\u0900-\u0963\u0970-\u097F'
_S = '[ \t\n\x0b\f\r]+'
ENDING_ON = re.compile(f'(?:सय|हजार|लाख|करोड){_S}[0-9]{{1,3}}(?=[{_L}])'
                       f'|(?:हजार|लाख|करोड){_S}[0-9{_L}]+{_S}(?:सय|हजार|लाख)(?=(?:को|का|की|ले|लाई|मा|बाट|देखि|सम्म|भन्दा|भित्र|वटा|जना|जति)(?![{_L}]))')
HAIR = '\u200A'


def _counted(tok, joined, k):
    """位の語 k の前に、数か केही・करिब がある。"""
    before = tok[k - 1] if k > 0 and joined[k] else ''
    return _number(before) is not None or _half(before) is not None or _quarters(before) != 0 or _scale(before) > 0 or before in MANY


def _lone_hundred(tok, joined, k):
    """सय 18・सय अठार -> 118（「एक」を言わない形）。(値, 最後の語の番号)、ちがうものは (-1, -1)（सय 2 सय は 100 か 200）。"""
    t, after = _at(tok, joined, k + 1), _at(tok, joined, k + 2)
    if k >= len(tok) or tok[k] != 'सय' or not t or _scale(after) > 0 or _counted(tok, joined, k):
        return -1, -1
    digits = _all_digits(t)
    n = (int(t) if len(t) <= 2 else None) if digits else _word(t)
    # 言葉の数: एक（「ある」）、छ（「です」: सुगर सय छ）、並んだ小さい数（सय दुई तीन）は別の意味
    if n is None or (not digits and (not 2 <= n <= 99 or t == 'छ' or (n < 10 and after != 'छ' and _number(after) is not None))):
        return -1, -1
    return 100 + n, k + 1


def _lone_thousand(tok, joined, k):
    """हजार 5 सय -> 1500（「एक」を言わない形。そのままだと 500 と読まれる）。"""
    if tok[k] != 'हजार' or _counted(tok, joined, k):
        return -1, -1
    rest, z = _small(tok, joined, k + 1)
    return (-1, -1) if rest < 100 or _scale(_at(tok, joined, z + 1)) > 0 else (1000 + rest, z)


def _small(tok, joined, k):
    """語 k から始まる 3 けたまでの整数（एक सय चालीस = 140）と、その最後の語の番号。無ければ (-1, -1)。"""
    if k >= len(tok) or (k > 0 and not joined[k]):
        return -1, -1
    lone = _lone_hundred(tok, joined, k)
    if lone[0] > 0:
        return lone
    end = [-1]
    known = _number(tok[k])
    r = None if known is None and _attached_number(tok[k]) is None else _big(tok, joined, k, None, end)
    if r is None:
        if end[0] >= k or known is None:
            return -1, -1
        r, end[0] = _whole(known), k
    return (-1, -1) if r is None or len(r) > 3 else (int(r), end[0])


def _phrase(tok, joined, k, pressure):
    """モデルが読みちがえる数の言い方（語 k から）。(書き直し, 最後の語の番号)、無ければ None。"""
    n1 = _at(tok, joined, k + 1)
    if tok[k] == 'आधा' and n1.startswith('लिटर'):
        return '500 मिलिलिटर' + n1[len('लिटर'):], k + 1
    a, e = _small(tok, joined, k)
    if a < 0:
        return None
    u, u2 = _at(tok, joined, e + 1), _at(tok, joined, e + 2)
    if a <= 10 and u.startswith(('तारिख', 'गते')):
        return str(a), e
    if a < 10 and u.startswith(('चौथाइ', 'चौथाई', 'तिहाइ', 'तिहाई')):
        of = 4 if u.startswith('चौ') else 3
        return None if a >= of else (f'{a}/{of}' + u[len('चौथाइ' if of == 4 else 'तिहाइ'):], e + 1)
    if u in POINT:  # अठतीस दशमलव दुई -> 38.2
        f = _number(u2) if u2 else None
        fs = None if f is None else _whole(f)
        return None if fs is None or len(fs) > 2 else (f'{a}.{fs}', e + 2)
    if u == 'बज्न' and 1 <= a <= 24:  # आठ बज्न दस मिनेट बाँकी -> 7:50 बजे
        m, z = _small(tok, joined, e + 2)
        if not 1 <= m <= 59 or not _at(tok, joined, z + 1).startswith('मिनेट') or _at(tok, joined, z + 2) != 'बाँकी':
            return None
        return f'{12 if a == 1 else a - 1}:{60 - m:02d} बजे', z + 2
    if pressure and 60 <= a <= 260:  # 血圧の話のとき: एक सय चालीस नब्बे -> 140/90
        low, z = _small(tok, joined, e + 2 if u in ('बाइ', 'बाई', 'बाय') else e + 1)
        if low < 30 or low >= a or low > 160 or _unit_or_scale(_at(tok, joined, z + 1)):
            return None
        return f'{a}/{low}', z
    return None


# 数の言葉に付ける語尾（पच्चिसदेखि, बिसभन्दा, दुई हजार पाँचमा）。ほかの残りは別の単語（चालिसा, बाह्रमासे, असिना）
ENDINGS = ('को', 'का', 'की', 'ले', 'लाई', 'मा', 'बाट', 'देखि', 'सम्म', 'भन्दा', 'भित्र', 'पछि', 'अघि', 'मध्ये', 'तिर', 'जति', 'मै')
AFTER_ENDING = {'', 'को', 'का', 'की', 'मा', 'बाट', 'नै', 'पनि'}
ORDINAL = {'ौँ', 'ौं', 'औँ', 'औं'}
NOW = {'अहिले', 'अब', 'ल', 'लौ', 'ए'}
BEFORE = {'अगाडि', 'अगाडी', 'अघि', 'पहिले', 'पहिला', 'पछि', 'ढिलो', 'ढिला'}
MORE = {'बढी', 'बढि', 'कम', 'माथि', 'तल', 'धेरै', 'ज्यादा', 'घटी'}
TIME_ENDING = {'मा', 'सम्म', 'देखि', 'तिर', 'पछि', 'अघि', 'बाट', 'सम्ममा', 'देखिनै', 'पछिको'}
WITH_HALF = ('किलो', 'केजी', 'लिटर', 'मिटर', 'ग्राम', 'मिलि', 'सेन्टि', 'प्रतिशत')
RISES, IS = tuple('झर|झार|पुग|पुर|बढ|घट|ओर्ल|उक्ल|खस|अड'.split('|')), {'छ', 'छन्', 'थियो', 'भयो'}
MEASURED = tuple('सुगर|चिनी|तौल|वजन|हिमोग्लोबिन|अक्सिजन|दाम|भाउ|मूल्य'.split('|'))


def _unsaid(n, q, after, value):
    """単位を言わない半端: साढे सैंतीसभन्दा माथि（体温）-> 37.5、साढे आठमा（時刻）-> 8:30、सुगर साढे सातमा झर्यो（値）-> 7.5。ほか（साढे तीन जना）は None。"""
    h = int(n) if n is not None and len(n) <= 2 else 0
    if h < 1:
        return None
    if value:
        return f'{h}.25' if q == 1 else f'{h}.5' if q == 2 else f'{h - 1}.75'
    if q == 2 and h > 10 and after is not None and after.startswith(WITH_HALF):
        return f'{h}.5'
    if q == 2 and 35 <= h <= 42 and not _unit_or_scale(after):
        return f'{h}.5'
    if h > 12 or after is None or not (after in TIME_ENDING or after.startswith('बज्')):
        return None
    return f'{h}:15' if q == 1 else f'{h}:30' if q == 2 else f'{12 if h == 1 else h - 1}:45'


def _range(tok, joined, k):
    """डेढदेखि दुई वर्ष（1 年半から 2 年）は時刻ではない。साढे सातदेखि आठ बजेसम्म は時刻。"""
    if _at(tok, joined, k) != 'देखि':
        return False
    to = k + 2 if _quarters(_at(tok, joined, k + 1)) else k + 1
    t, unit = _at(tok, joined, to), _at(tok, joined, to + 1)
    return (_number(t) is not None or _half(t) is not None) and _unit_or_scale(unit) and not unit.startswith('बजे')


def _valued(tok, k, verb):
    """語 k の半端は時刻でなく値: सुगर साढे सातमा झर्यो、अक्सिजन साढे दुईमा छ（脈・血圧・体温はそんなに小さくない）。"""
    return verb < len(tok) and (tok[verb].startswith(RISES) or tok[verb] in IS) and any(t.startswith(MEASURED) for t in tok[:k])



DIGIT_WORDS = ['शून्य', 'एक', 'दुई', 'तीन', 'चार', 'पाँच', 'छ', 'सात', 'आठ', 'नौ']
_D = '(?:शून्य|जिरो|एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|[0-9])'
ONE_BY_ONE = re.compile(f'(?<![\u0900-\u097F0-9.,:/-]){_D}(?:{_S}{_D}){{2,10}}(?=(?:को|मा|लाई|बाट|ले|मै)?(?![{_L}0-9.:/-]))')


# 1 けたずつ言った番号と分かる語: 前の कोठा・नम्बर、後ろの फोन・बिरामी
CALLED = re.compile(r'(?:कोठा|रुम|नम्बर|फोन|बेड|वार्ड)[ \t\n\x0b\f\r]+$')
CALLS = re.compile(r'^(?:मा|को|बाट|लाई)?[ \t\n\x0b\f\r]*(?:फोन|कल|डायल|नम्बर|कोठा|बिरामी|घण्टी|बेल)')


def _one_by_one(s):
    """1 けたずつ言う番号: एक एक नौमा फोन -> 119मा、कोठा दुई शून्य तीन -> 203。部屋と電話だけ（औषधि एक शून्य एक は薬の量、एक दुई तीन は数えている）。"""
    out, pos = [], 0
    for m in ONE_BY_ONE.finditer(s):
        w = m[0].split()
        d = ''.join(t if _isd(t[0]) else '0' if t == 'जिरो' else str(DIGIT_WORDS.index(t)) for t in w)
        end = m.end()
        if w[-1] == 'छ' and not s[end:].startswith(('को', 'मा', 'लाई', 'बाट', 'ले')):  # 最後の छ は「です」
            d, end = d[:-1], m.start() + len(m[0][:m[0].rindex('छ')].rstrip())
        step = {int(b) - int(a) for a, b in zip(d, d[1:])}
        after = s[end:].strip()
        known = d == '119' or (step not in ({1}, {-1}) and (CALLED.search(s[:m.start()]) is not None or CALLS.search(after) is not None))
        if len(d) < 3 or not known or _unit_or_scale(after or None):
            continue
        out.append(s[pos:m.start()] + d)
        pos = end
    return ''.join(out) + s[pos:]


# 朝・昼・夜や食前・食後で言う量
_TIME_OF_DAY = r'(?<![\u0900-\u097F])(बिहान|दिउँसो|दिउसो|बेलुका|साँझ|राति|अहिले|खाना[ \t\n\x0b\f\r]+(?:अघि|अगाडि|पछि|पछाडि|खाएपछि)|सुत्नुअघि|सुत्ने[ \t\n\x0b\f\r]+बेला(?:मा)?)[ \t\n\x0b\f\r]+'
_WORD_END = r'(?![\u0900-\u0963\u0970-\u097F0-9.:/-])'
_TAKEN = '(?:चक्की|गोली|ट्याब्लेट|क्याप्सुल|चम्चा|पुरिया|पोका|थोपा|युनिट|एमएल|एमजी|मिलिलिटर|मिलिग्राम|जना|मान्छे|बिरामी|पटक|चोटि|कप|गिलास|बजे|मिनेट|घण्टा|घन्टा|किलो|लिटर|ग्राम|प्रतिशत|डिग्री|वटा|ओटा)'
AMOUNT = re.compile(_TIME_OF_DAY + r'([0-9]+(?:\.[0-9]+)?|[\u0900-\u0963\u0970-\u097F]+?)(?:[ \t\n\x0b\f\r]*(' + _TAKEN + r'))?' + _WORD_END)
AND = re.compile(r'[ \t\n\x0b\f\r]*(?:[,;]|र|अनि)?[ \t\n\x0b\f\r]*')
MEDICINE_WORD = re.compile(r'औषधि|औषधी|दबाइ|दबाई|ओखती|चक्की|गोली|ट्याब्लेट|क्याप्सुल')
TAKE = re.compile(r'^[ \t\n\x0b\f\r]*(?:मात्र[ \t\n\x0b\f\r]+|गरेर[ \t\n\x0b\f\r]+|गरी[ \t\n\x0b\f\r]+)?(?:खान|खाने|खाउ|खुवा|लिन|लिने|लिउ|दिनु|दिने)')
CLOCK, DOSE_UNIT = re.compile('बजे|मिनेट|घण्टा|घन्टा'), re.compile('चक्की|गोली|ट्याब्लेट|क्याप्सुल|चम्चा|पुरिया|पोका|थोपा|युनिट|एमएल|एमजी|मिलिलिटर|मिलिग्राम')
_PART, _GAP = '(शून्य|जिरो|एक|दुई|दुइ|तीन|तिन|आधा|[0-3])', r'(?:[ \t\n\x0b\f\r]*-[ \t\n\x0b\f\r]*|[ \t\n\x0b\f\r]+)'
DOSE = re.compile(r'(?<![\u0900-\u097F0-9.,:/-])' + _PART + _GAP + _PART + _GAP + _PART + r'(?:[ \t\n\x0b\f\r]*(चक्की|गोली|ट्याब्लेट|क्याप्सुल|चम्चा))?' + _WORD_END + r'(?![ \t\n\x0b\f\r]*(?:नम्बर|कोठा|पटक|जना|वटा|दिन|बजे))')


def _pieces(t):
    """एउटा・दुईवटा・आधा: いくつ。数でなければ空。एक だけだと 1 時・1 日・1 回と読まれる。"""
    if t == 'आधा':
        return t
    v = int(t) if len(t) == 1 and _isd(t) else _word(t)
    return '' if v is None or not 1 <= v <= 4 else 'एउटा' if v == 1 else ('दुई', 'तीन', 'चार')[v - 2] + 'वटा'


def _amounts(s):
    """औषधि बिहान 1, बेलुका 1 खानुहोस्（午前1時、夕方1時と訳した）-> बिहान एउटा, बेलुका एउटा。単位を最後にだけ言うときは前にも付ける。एक शून्य एक は朝・昼・夜の数。"""
    m = DOSE.search(s)
    if (m and ('-' in m[0] or re.search('शून्य|जिरो|0', m[0])) and not CALLED.search(s[:m.start()])
            and (MEDICINE_WORD.search(s) or TAKE.search(s[m.end():]))):
        many = []
        for i, when in enumerate(('बिहान', 'दिउँसो', 'बेलुका'), 1):
            p = _pieces(m[i])
            if p:
                many.append(f'{when} ' + (p if m[4] is None else f'{m[i]} {m[4]}'))
        if many:
            s = s[:m.start()] + ', '.join(many) + s[m.end():]
    out, pos = [], 0
    found = list(AMOUNT.finditer(s))
    i = 0
    while i < len(found):
        run, unit, few, end = [], None, True, found[i].start()
        while i < len(found) and (not run or AND.fullmatch(s[end:found[i].start()])) and (_number(found[i][2]) is not None or found[i][2] == 'आधा'):
            m = found[i]
            unit = m[3]
            run.append(m)
            few = few and unit is None and _pieces(m[2]) != ''
            end = m.end()
            i += 1
        if not run:
            i += 1
            continue
        medicine = MEDICINE_WORD.search(s) is not None
        count = few and ((TAKE.search(s[end:]) is not None and (medicine or len(run) > 1)) or (medicine and len(run) > 1))
        if not count if unit is None else CLOCK.fullmatch(unit) and DOSE_UNIT.search(s[end:]):  # इन्सुलिन बिहान दस, बेलुका आठ बजे छ युनिट: 10 は時刻か分からない
            continue
        for m in run:
            if m[3] is None:
                out.append(s[pos:m.start(2)] + (_pieces(m[2]) if count else f'{m[2]} {unit}'))
                pos = m.end(2)
    return ''.join(out) + s[pos:]


# 205मा जानुहोस्（205 年に行って）-> 205 नम्बर कोठामा。उन्नाइस बीसको फरक（ほとんど同じ）を 29 と 22 のちがいと訳した
ROOM = re.compile(r'(?<![0-9.,:/-])(?<!कोठा[ \t\n\x0b\f\r])(?<!नम्बर[ \t\n\x0b\f\r])(?<!रुम[ \t\n\x0b\f\r])(?<!वार्ड[ \t\n\x0b\f\r])(?<!बेड[ \t\n\x0b\f\r])(?<!सन्[ \t\n\x0b\f\r])(?<!साल[ \t\n\x0b\f\r])(?<!कक्षा[ \t\n\x0b\f\r])(?<!गेट[ \t\n\x0b\f\r])(?<!रुट[ \t\n\x0b\f\r])(?<!हल[ \t\n\x0b\f\r])(?<!ब्लक[ \t\n\x0b\f\r])(?![1-9](?:00|50))([1-9][0-9]{2})[ \t\n\x0b\f\r]*मा[ \t\n\x0b\f\r]+(?=जानु(?!हुन्[छन])|जाउ|जाऊ|हुनुहुन्छ|(?:(?<=लाई[ \t\n\x0b\f\r][0-9]{3}मा[ \t\n\x0b\f\r])|(?<=लाई[ \t\n\x0b\f\r][0-9]{3}[ \t\n\x0b\f\r]मा[ \t\n\x0b\f\r]))(?:लैजा|सार्|सर्))')
PRICE = re.compile('(?<![\u0900-\u097F])बस(?![\u0900-\u0963\u0970-\u097F])|ट्याक्सी|गाडी|अटो|रिक्सा|भाडा|टिकट|सामान|रुपैयाँ|रुपियाँ|रुपिया|येन|पैसा|दाम|भाउ|मूल्य|मोल|छुट|सस्तो|मह[ँं]गो|किन्|बेच|बिक्री')
HARDLY = re.compile(r'(?<![\u0900-\u097F0-9])(?:उन्नाइस|उन्नाईस|उनाइस|19)[ \t\n\x0b\f\r]*-?[ \t\n\x0b\f\r]*(?:बीस|बिस|20)[ \t\n\x0b\f\r]*(?:को|का)?[ \t\n\x0b\f\r]+(?=फरक)')


def _ending(t):
    return any(t.startswith(e) and t[len(e):] in AFTER_ENDING for e in ENDINGS)


def _apart(s):
    """数の言葉に何か付いて書かれた語を、細い空白で離す: पच्चिसदेखि -> 25देखि、सत्रजना -> 17 जना、दुई हजार पाँचमा -> 2005मा。"""
    out, before, first, i, n = [], '', '', 0, len(s)
    while i < n:
        if not _word_char(s[i]):
            if not s[i].isspace():
                before = ''
            out.append(s[i])
            i += 1
            continue
        j = i
        while j < n and _word_char(s[j]):
            j += 1
        out.append(_apart_word(s[i:j], before, first, s[j:j + 12]))
        first, before, i = before, s[i:j], j
    return ''.join(out)


# बिसको असर（毒の影響）、असिको धार（刀の刃）は 20 と 80 ではない
OTHER_WORD = re.compile(r'^(?:बिसको (?:असर|प्रभाव|औषध|लक्षण|कारण|मात्रा|सेवन)|असिको (?:धार|म्यान)|बिसले(?![\u0900-\u097F]))')


def _apart_word(t, before, first, after):
    if _word(t) is not None or _scale(t) > 0 or OTHER_WORD.search(t + after):
        return t
    decade = after.startswith(' दशक')
    fraction = _quarters(before) != 0 or _half(before) is not None
    scaled = (_scale(before) > 0 and (_number(first) is not None or _half(first) is not None)) or _attached_number(before) is not None
    for h in range(len(t) - 2, 0, -1):
        head, rest = t[:h], t[h:]
        unit, ending, v = (_unit_or_scale(rest) and _scale(rest) == 0) or rest.startswith('चोटि'), _ending(rest), _word(head)
        # 前に半端があるとき（अढाई सयभन्दा を 2500 と訳した）と、25 सयको だけ。दुई सयमा、45 हजारको は正しく訳せる
        if _scale(head) > 0 and (unit or ending) and (fraction or (_quarters(first) != 0 and _number(before) is not None)
                                                     or (head == 'सय' and _number(before) is not None and (_word(before) is None or _word(before) > 10))):
            return head + (' ' if unit else HAIR) + rest
        if _half(head) is not None and ending:
            return head + HAIR + rest
        if v is None:
            continue
        if rest in ORDINAL:  # सत्रौँ を 70 番目と訳した。बीसौँ と पचासौँ は「何十もの」の意味もある
            return f'{v}{HAIR}औँ' if not fraction and (scaled or (v > 10 and v not in (20, 50))) else t
        if not unit and not ending:
            continue
        if fraction:
            return head + (' ' if unit else HAIR) + rest
        # पाँचजना、दुईलाई は正しく訳せる。सत्रमा は会期に、असीमा は名前、सत्तरीको दशक は 70 年代
        if not scaled and (v < 11 or (not unit and (head == 'सत्र' or (decade and rest == 'को') or (head.startswith('अस') and not head.startswith('अस्') and rest in ('मा', 'ले'))))):
            return t
        return f'{v}{" " if unit else HAIR}{rest}'
    return t


# राति 38.5 थियो を「夜中の1時45分」と訳した: 度を言わない体温 -> 38.5 डिग्री थियो
BODY = re.compile(r'(?<![0-9.,:/-])((?:3[5-9]|4[0-2])\.[0-9])(?=\s*(?:$|[।,?!;]|(?:को|मा|बाट|सम्म|देखि|भन्दा|मै|मात्र|जति|र|तर|अहिले|छ|छन्|हो)(?![\u0900-\u0963\u0970-\u097F])|थि|भए|भयो|भइ|पुग|आयो|आएको|देखा|देखि|झर|घट|बढ|नाप))')
NO_BODY = re.compile(r'तौल|वजन|किलो|केजी|सुगर|चिनी|हिमोग्लोबिन|हेमाटोक्रिट|बिएमआई|बीएमआई|प्रतिशत|%|दाम|भाउ|मूल्य|रुपैयाँ|येन|डलर|लाख|उमेर|वर्ष|बर्ष|अंक|अङ्क|नम्बर|साइज|उचाइ|लम्बाइ|मिटर|लिटर|इन्च|घण्टा|मिनेट')


NO_FEVER = re.compile(r'(?:अक्सिजन|स्याचुरेसन|पल्स|नाडी|धड्कन|प्रेसर|रक्तचाप|बिपी|बीपी|श्वास)[^।,?!;]*$')
FEVER = re.compile('ज्वरो|तापक्रम|तापमान')


def _degree(t):
    if '.' not in t or NO_BODY.search(t):
        return t

    def put(m):
        other = NO_FEVER.search(t[:m.start()])   # अक्सिजन 40.5 छ
        return m[0] if other and not FEVER.search(other[0]) else m[0] + ' डिग्री'
    return BODY.sub(put, t)


# बिहान 97 थियो を「午前97時」と訳した: 時刻と読めない測った値。नाप्दा（測ると）を足すと数のまま訳す
_VALUE_VERB = r'(?:पुग|झर|घट|बढ|ओर्ल|उक्ल|(?:छ|थियो|भयो|भएको)(?![\u0900-\u0963\u0970-\u097F]))'
_READING = r'([ \t\n\x0b\f\r]+)(?=(?:(?:2[5-9]|[3-9][0-9]|[1-9][0-9]{2})(?:/[0-9]{2,3})?|[0-9]{1,2}\.[0-9])(?![0-9./:%])[ \t\n\x0b\f\r]*(?:$|[।,?!;]|भन्दा(?![\u0900-\u0963\u0970-\u097F])|(?:(?:मा|सम्म|मात्र|जति)[ \t\n\x0b\f\r]*)?' + _VALUE_VERB + r'|भए(?![\u0900-\u0963\u0970-\u097F])|आयो|आएको|देखा|देखि[यएन]|निस्क))'
READING, READING_NOW = re.compile('(?<![\u0900-\u097F])(बिहान|राति|बेलुका|साँझ|दिउँसो)' + _READING), re.compile('(?<![\u0900-\u097F])(अहिले)' + _READING)
READ_THING = re.compile('पल्स|नाडी|प्रेसर|रक्तचाप|बिपी|बीपी|सुगर|चिनी|अक्सिजन|स्याचुरेसन|ज्वरो|तापक्रम|तापमान|तौल|वजन|पिसाब|नाप्')

# बिहान 40, बेलुका 50 मान्छे थिए: 1 つを数えていれば、どれも数えている
COUNTED = re.compile(r'(?<![\u0900-\u097F])(?:बिहान|राति|बेलुका|साँझ|दिउँसो)[ \t\n\x0b\f\r]+[0-9]+[ \t\n\x0b\f\r]+(?!(?:मा|सम्म|भन्दा|मात्र|जति|र|अनि|तर|छ|थियो|भयो|भएको|भए|पनि|नै)(?![\u0900-\u0963\u0970-\u097F])|पुग|झर|घट|बढ|ओर्ल|उक्ल|आयो|आएको|देखा|देखि[यएन]|निस्क|डिग्री)[\u0900-\u0963\u0970-\u097F]')


def _reading(t):
    m = READING.search(t)
    if m is None or COUNTED.search(t):
        return t
    now = READING_NOW.search(t) is not None
    if READ_THING.search(t[:m.start()]) and not now and len(READING.findall(t)) < 2:  # पल्स राति 98 थियो は正しく訳せる
        return t
    t = READING.sub(r'\1 नाप्दा\2', t)
    return READING_NOW.sub(r'\1 नाप्दा\2', t) if now else t


EVERY = {'दिनमा', 'हप्तामा', 'महिनामा', 'घण्टामा', 'घन्टामा', 'घंटामा'}
NOT_EVERY = {'हरेक', 'प्रत्येक', 'हर', 'गत', 'पछिल्लो', 'बितेको', 'यी', 'यो', 'यति', 'त्यो', 'जम्मा'}
YOU_ENDING = {'को', 'का', 'की', 'लाई', 'ले', 'सँग', 'संग', 'सँगै', 'संगै', 'बाट', 'मा', 'हरू', 'हरु', 'हरूको', 'हरुको', 'हरूलाई', 'हरुलाई', 'हरूले', 'हरुले'}
ANSWER = {'ठिक', 'ठीक', 'बुझें', 'बुझेँ', 'हुन्छ', 'हो', 'अँ', 'हजुर', 'धन्यवाद', 'नमस्ते', 'नमस्कार'}   # हजुर ठिक छ（句読点の無い返事）: 「はい」で、「あなた」ではない
FIRST_PERSON = {'म', 'हामी', 'मैले', 'हामीले', 'मलाई', 'हामीलाई', 'मेरो', 'हाम्रो'}   # हुन्छ हजुर म आउँछु: 呼びかけで、「あなた」ではない
MEDICINE = {'औषधि', 'औषधी', 'दबाइ', 'दबाई', 'ओखती', 'गोली'}
# 文頭の हजुर のあとに敬語の動詞も問いも無ければ、返事の「はい」（हजुर तातो कानै लाउँदैन）。アプリの NeNumberNormalizer.asksYou と同じ
POLITE = re.compile('नु(?:हुन|हुँद|हुने|भय|भए|होस|होल|स्$)')
POLITE_NEXT = re.compile('^(?:हुन|हुँद|हुने|भय|भए|होस|होल)')
ASKING = {'के', 'कहाँ', 'कता', 'कति', 'कसरी', 'किन', 'कहिले', 'कुन', 'को', 'कसको', 'कसलाई', 'कस्तो'}


def _asks_you(s, spans, tok, joined, k):
    j = k
    while j < len(tok) and joined[j]:
        if POLITE.search(tok[j]) or tok[j] in ASKING:
            return True
        if tok[j].endswith('नु') and j + 1 < len(tok) and joined[j + 1] and POLITE_NEXT.search(tok[j + 1]):
            return True
        j += 1
    return j > k and s[spans[j - 1][1]:].strip().startswith('?')


def _usual(s, spans, tok, joined, repl, run_end):
    """モデルが読みちがえる、回数・間隔・敬語の「あなた」・朝と晩の言い方を、正しく読める言い方にする（数字にしたあとで見る）。"""
    w = len(tok)

    def put(k, text, end=None):
        repl[k], run_end[k] = text, k if end is None else end
    for k in range(1, w):  # 3 चोटि（3 回）は 35 分・コップなどと読まれる。3 पटक は正しく読む
        if repl[k] is None and joined[k] and tok[k].startswith('चोटि') and (_number(tok[k - 1]) is not None or tok[k - 1] == 'कति'):
            put(k, 'पटक' + tok[k][len('चोटि'):])
    for k in range(w - 3):  # दुई दिनमा एक पटक（2 日に 1 回）は 1 日 2 回と読まれる。前に हरेक があると正しく読む
        v = _number(tok[k]) if repl[k] is None or run_end[k] == k else None
        if v is None or not 2 <= v <= 60 or not (joined[k + 1] and joined[k + 2] and joined[k + 3]):
            continue
        if tok[k + 1] not in EVERY or tok[k + 2] not in ('एक', '1') or not tok[k + 3].startswith(('पटक', 'चोटि')):
            continue
        if k > 0 and joined[k] and (tok[k - 1] in NOT_EVERY or _number(tok[k - 1]) is not None):
            continue
        if k + 4 < w and joined[k + 4] and tok[k + 4] in ('मात्र', 'पनि'):  # 3 日に 1 回だけ、1 回も
            continue
        put(k, 'हरेक ' + (tok[k] if repl[k] is None else repl[k]))
    for k in range(w - 2):  # दुई-दुई घण्टामा（2 時間おき）は 2 時間 2 分と読まれる。हरेक があると正しく読む
        v = _number(tok[k])
        if v is None or v != _number(tok[k + 1]) or not 0 < v <= 60:
            continue
        if s[spans[k][1]:spans[k + 1][0]].strip() not in ('', '-', '–') or not joined[k + 2] or tok[k + 2] not in EVERY | {'मिनेटमा', 'मिनटमा'}:
            continue
        every = k > 0 and joined[k] and tok[k - 1] == 'हरेक'
        if not every and k > 0 and (_number(tok[k - 1]) is not None or (joined[k] and tok[k - 1] in NOT_EVERY)):
            continue
        put(k, ('' if every else 'हरेक ') + (tok[k] if repl[k] is None else repl[k]), k + 1)
    for k in range(1, w - 3):  # औषधि खाएको 2 घण्टा भयो（薬から 2 時間）は 2 時間飲んでいると読まれる。खाएपछि は正しく読む
        if (tok[k] == 'खाएको' and tok[k - 1] in MEDICINE and joined[k] and joined[k + 1] and joined[k + 2] and joined[k + 3] and _number(tok[k + 1]) is not None
                and tok[k + 2] in HOURS + ('मिनेट', 'मिनट') and tok[k + 3].startswith('भ')):
            put(k, 'खाएपछि')
    k = 0
    while k < w:
        if repl[k] is not None:
            k = run_end[k] + 1
            continue
        t, nxt = tok[k], tok[k + 1] if k + 1 < w and joined[k + 1] else None
        # 敬語の「あなた」（हजुर）は おととい・義理の母 などと読まれる。तपाईं は正しく読む。返事や呼びかけ（हुन्छ हजुर।）はそのまま
        if t.startswith('हजुर') and (t[4:] in YOU_ENDING or (len(t) == 4 and nxt is not None and nxt not in FIRST_PERSON and nxt not in ANSWER and not nxt.startswith(('आमा', 'बुबा')))):
            yes = len(t) == 4 and (k == 0 or not joined[k] or tok[k - 1] == 'हजुर') and not _asks_you(s, spans, tok, joined, k + 1)
            put(k, 'हजुर,' if yes else 'तपाईं' + t[4:])
        # बिहान बेलुका（朝と晩）は晩が落ちる。र（と）があると両方読む
        elif nxt is not None and ((t == 'बिहान' and (nxt.startswith('बेलुका') or nxt == 'साँझ')) or (t == 'साँझ' and nxt == 'बिहान')):
            put(k, 'बिहान र बेलुका' + (nxt[len('बेलुका'):] if nxt.startswith('बेलुका') else ''), k + 1)
        elif nxt is not None and t in ('दिउँसो', 'दिउसो') and nxt.startswith('बेलुका'):  # 朝・昼・晩
            put(k, 'दिउँसो र ' + nxt, k + 1)
        k = run_end[k] + 1 if repl[k] is not None else k + 1


def _whole(v):
    s = v.normalize()
    return format(s, 'f') if s == s.to_integral_value() else None


def _big(tok, joined, at, first, last):
    total = cur = Decimal(0)
    last_big = float('inf')
    hundred = units = last_num = False
    scales, end = 0, at
    last[0] = -1
    for k in range(at, len(tok)):
        if k > at and not joined[k]:
            break
        t = tok[k]
        sc = _scale(t)
        if sc == 0:
            v = first if (k == at and first is not None) else _number(t)
            attached = 0
            if v is None:
                v = _attached_number(t)
                if v is None:
                    break
                attached = _attached_scale(t)
            if last_num:
                break
            if k > at and t == 'छ' and not _unit_or_scale(tok[k + 1] if k + 1 < len(tok) and joined[k + 1] else None):
                break  # सुगर दुई सय छ = 200 です（206 ではない）
            if cur != 0:
                if not hundred or units or v >= HUNDRED:
                    break
                cur += v
                units = True
            else:
                cur = v
            last_num = True
            end = k
            if attached == 0:
                continue
            sc = attached
        if cur <= 0:
            ok = False
        elif sc == 100:
            ok = not hundred and cur < HUNDRED
        else:
            ok = sc < last_big
        if not ok:
            last[0] = k
            return None
        if sc == 100:
            cur *= HUNDRED
            hundred, units = True, False
        else:
            total += cur * sc
            cur = Decimal(0)
            last_big, hundred, units = sc, False, False
        last_num = False
        scales += 1
        end = k
    if scales == 0:
        return None
    s = total + cur
    last[0] = end
    return _whole(s) if 0 < s < LIMIT else None


def _normalize(text):
    s = ENDING_ON.sub(lambda m: m[0] + HAIR, _apart(_one_by_one(_amounts(HARDLY.sub('थोरै मात्र ', _digits(text))))))
    n = len(s)
    spans = []
    i = 0
    while i < n:
        if not _word_char(s[i]):
            i += 1
            continue
        j = i
        while j < n and (_word_char(s[j]) or (s[j] == '.' and j + 1 < n and _isd(s[j - 1]) and _isd(s[j + 1]))):
            j += 1
        spans.append((i, j))
        i = j
    w = len(spans)
    tok = [s[a:b] for a, b in spans]
    joined = [False] + [s[spans[k - 1][1]:spans[k][0]].isspace() or spans[k - 1][1] == spans[k][0] for k in range(1, w)]
    repl, run_end, last = [None] * w, [0] * w, [0]
    pressure = any(t.startswith(PRESSURE) for t in tok)
    k = 0
    while k < w:
        nxt = tok[k + 1] if k + 1 < w and joined[k + 1] else None
        ph = _phrase(tok, joined, k, pressure)
        if ph is not None:
            repl[k], run_end[k] = ph
            k = ph[1] + 1
            continue
        q, half = _quarters(tok[k]), _half(tok[k])
        if nxt is not None and _number(nxt) is None and (q in (1, -1) or tok[k] == 'पौन'):   # 自分の数が無い: सवा घण्टा = 1 と 4 分の 1、पौन किलो = 4 分の 3、सवा सय = 125
            r = _quarter(Decimal(1), 1 if q == 1 else -1, nxt)
            last[0] = k + 1
            if r is None and q == 1 and _scale(nxt) > 0:
                r = _big(tok, joined, k, Decimal(1) + QUARTER, last)
            if r is not None:
                repl[k], run_end[k] = r, last[0]
                k = last[0]
            k += 1
            continue
        if q or half is not None:
            num_at = k + 1 if q else k
            v = (_number(nxt) if nxt is not None else None) if q else half
            if v is None:
                k += 1
                continue
            after = tok[num_at + 1] if num_at + 1 < w and joined[num_at + 1] else None
            if after is not None and after.startswith('बजे'):
                r = None
                if not q:
                    r = f'{int(half)}:30'
                else:
                    hs = _whole(v)
                    h = int(hs) if hs is not None and len(hs) <= 2 else -1
                    if 1 <= h <= 24:
                        r = f'{h}:15' if q == 1 else f'{h}:30' if q == 2 else f'{12 if h == 1 else h - 1}:45'
                if r is not None:
                    repl[k], run_end[k] = r, num_at
                k = num_at + 1
                continue
            part = _quarter(v if q else Decimal(int(half)), q or 2, after)   # डेढ = 1 と 4 分の 2
            if part is not None:
                repl[k], run_end[k] = part, num_at + 1
                k = num_at + 2
                continue
            n = _whole(v if q else Decimal(int(half)))
            after2 = _at(tok, joined, num_at + 2)
            value = (not _unit_or_scale(after) and _valued(tok, k, num_at + 2)) or (after == 'भन्दा' and after2 in MORE)
            bare = None if _range(tok, joined, num_at + 1) else _unsaid(n, q or 2, 'अघि' if after == 'भन्दा' and after2 in BEFORE else after, value)
            if bare is None and after is not None and q != 2 and after.startswith(('भयो', 'भइ')) and (k == 0 or not joined[k] or tok[k - 1] in NOW):
                bare = _unsaid(n, q or 2, 'मा', False)  # पौने नौ भयो を 59 歳と訳した。साढे सात भयो は正しく訳せる
            if bare is not None:
                repl[k], run_end[k] = bare, num_at
                k = num_at + 1
                continue
            first = v + Decimal(q) / 4 if q else v
            r = _big(tok, joined, num_at, first, last)
            if r is not None:
                repl[k], run_end[k] = r, last[0]
            k = max(num_at, last[0]) + 1
            continue
        lone = max(_lone_hundred(tok, joined, k), _lone_thousand(tok, joined, k))
        if lone[0] > 0:
            repl[k], run_end[k] = str(lone[0]), lone[1]
            k = lone[1] + 1
            continue
        if _number(tok[k]) is None and _attached_number(tok[k]) is None:
            k += 1
            continue
        last[0] = -1
        r = _big(tok, joined, k, None, last)
        if r is not None:
            repl[k], run_end[k] = r, last[0]
            k = last[0] + 1
            continue
        if last[0] >= k:
            k = last[0] + 1
            continue
        v = _word(tok[k])
        if v is None or v < 11 or (tok[k] == 'सत्र' and not _unit_or_scale(nxt)):
            k += 1
            continue
        repl[k], run_end[k] = str(v), k
        k += 1
    _usual(s, spans, tok, joined, repl, run_end)
    out, pos, k = [], 0, 0
    while k < w:
        if repl[k] is None:
            k += 1
            continue
        out.append(s[pos:spans[k][0]] + repl[k])
        pos = spans[run_end[k]][1]
        k = run_end[k] + 1
    out.append(s[pos:])
    t = ''.join(out).replace(HAIR, '')
    return _reading(_degree(t if PRICE.search(t) else ROOM.sub(r'\1 नम्बर कोठामा ', t)))
