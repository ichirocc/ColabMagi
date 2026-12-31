"""ネパール語の数詞 -> アラビア数字（アプリと同じ前処理の写し）。

正本は MagiTranslator app/src/main/java/nie/translator/rtranslator/jane/NeNumberNormalizer.java（main fa55422c, 2027-01-01）。
アプリは ne->ja 翻訳の入口（forNeJa）で原文に必ず通す。学習と判定でも同じものを通し、アプリでモデルが見る文にそろえる。
forNeJa と同じものは for_ne_ja（英語の数の言葉・「2、3分」・単位を含む）、normalize は NeNumberNormalizer だけ。
Java の走査をそのまま写している（音声認識の評価用の asr/ne_numbers.py は別の写しで、2026-12-24 の中身）。表や規則を変えたら写し直す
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


def _after_point(t):
    """दशमलव のあとに言う数（शून्य も）。無ければ None。"""
    return 0 if t in ('शून्य', 'जिरो') else int(t) if len(t) <= 2 and _all_digits(t) else _word(t)


def _unit_or_scale(t):
    return t is not None and (_scale(t) > 0 or any(t.startswith(u) for u in UNITS))


HOURS, MEASURES, QUARTER = ('घण्टा', 'घन्टा', 'घंटा'), ('किलो', 'लिटर', 'मिटर', 'ग्राम', 'केजी', 'डिग्री'), Decimal('0.25')
PRESSURE, POINT = ('रक्तचाप', 'प्रेसर', 'बिपी', 'बीपी'), ('दशमलव', 'पोइन्ट', 'प्वाइन्ट', 'पोइण्ट')


# साढे तीन चक्की を 35 錠と訳した -> 3.5 चक्की（डेढ चक्की は正しく訳せる）
HALVES_OF = ('चक्की', 'ट्याब्लेट', 'ट्याबलेट', 'गोली', 'क्याप्सुल', 'पोका', 'प्याकेट', 'बोतल', 'गिलास', 'चम्चा', 'चम्मच', 'थोपा', 'टुक्रा', 'वटा', 'युनिट', 'एकाइ', 'मिलि', 'एमएल', 'सिसी', 'सीसी')


def _quarter(n, q, unit):
    """सवा दुई घण्टा -> 2 घण्टा 15 मिनेट、सवा दुई किलो -> 2.25 किलो、साढे सैंतीस डिग्री -> 37.5 डिग्री（साढे तीन घण्टा は語のまま）。"""
    hs = _whole(n)
    if unit is None or hs is None or len(hs) > 3 or n <= 0:
        return None
    if q == 2 and hs != '1' and unit.startswith(HALVES_OF):
        return f'{hs}.5 {unit}'
    for h in HOURS:
        if unit.startswith(h):
            if q == 2:
                return None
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


def _quarter_hundred(tok, joined, k):
    """डेढ सय 150、सवा सय 125、पौने दुई सय 175（血圧で言う）。(値, 最後の語の番号)、ちがうものは (-1, -1)。"""
    v, n, q = _half(tok[k]), _number(_at(tok, joined, k + 1)), _quarters(tok[k])
    hundreds = k + 1 if v is not None or n is None else k + 2
    if v is None and q != 0 and (n is not None or q == 1):
        v = (Decimal(1) if n is None else n) + QUARTER * q
    return (-1, -1) if v is None or _at(tok, joined, hundreds) != 'सय' else (int(v * HUNDRED), hundreds)


def _phrase(tok, joined, k, pressure):
    """モデルが読みちがえる数の言い方（語 k から）。(書き直し, 最後の語の番号)、無ければ None。"""
    n1 = _at(tok, joined, k + 1)
    if tok[k] == 'आधा' and n1.startswith('लिटर'):
        return '500 मिलिलिटर' + n1[len('लिटर'):], k + 1
    a, e = _small(tok, joined, k)
    if a < 0 and pressure:
        a, e = _quarter_hundred(tok, joined, k)
    if a < 0:
        return None
    u, u2 = _at(tok, joined, e + 1), _at(tok, joined, e + 2)
    if a <= 10 and u.startswith(('तारिख', 'गते')):
        return str(a), e
    if a < 10 and u.startswith(('चौथाइ', 'चौथाई', 'तिहाइ', 'तिहाई')):
        of = 4 if u.startswith('चौ') else 3
        return None if a >= of else (f'{a}/{of}' + u[len('चौथाइ' if of == 4 else 'तिहाइ'):], e + 1)
    if u in POINT:  # अठतीस दशमलव दुई -> 38.2
        f = _after_point(u2)
        return None if f is None else (f'{a}.{f}', e + 2)
    if u == 'बज्न' and 1 <= a <= 24:  # आठ बज्न दस मिनेट बाँकी -> 7:50 बजे
        m, z = _small(tok, joined, e + 2)
        if not 1 <= m <= 59 or not _at(tok, joined, z + 1).startswith('मिनेट') or _at(tok, joined, z + 2) != 'बाँकी':
            return None
        return f'{12 if a == 1 else a - 1}:{60 - m:02d} बजे', z + 2
    if pressure and 60 <= a <= 260:  # 血圧の話のとき: एक सय चालीस नब्बे -> 140/90
        by = u in ('बाइ', 'बाई', 'बाय')
        low, z = _small(tok, joined, e + 2 if by else e + 1)
        if low < 0 and by and u2 == 'सय':
            low, z = 100, e + 2
        if low < 30 or low >= a or low > 160 or _unit_or_scale(_at(tok, joined, z + 1)):
            return None
        return f'{a}/{low}', z
    return None


# 数の言葉に付ける語尾（पच्चिसदेखि, बिसभन्दा, दुई हजार पाँचमा）。ほかの残りは別の単語（चालिसा, बाह्रमासे, असिना）
ENDINGS = ('को', 'का', 'की', 'ले', 'लाई', 'मा', 'बाट', 'देखि', 'सम्म', 'भन्दा', 'भित्र', 'पछि', 'अघि', 'मध्ये', 'तिर', 'जति', 'मै')
AFTER_ENDING = {'', 'को', 'का', 'की', 'मा', 'बाट', 'नै', 'पनि'}
ORDINAL = {'ौँ', 'ौं', 'औँ', 'औं'}
# छ は「です」でもある: छ किलोमिटर を 1 km と訳した -> 6。日（औषधि छ दिनमा）と温度（ज्वरो छ डिग्री कति）は変えない
SIX_OF = ('किलो', 'केजी', 'ग्राम', 'मिलि', 'सेन्टि', 'मिटर', 'लिटर', 'एमएल', 'एमजी', 'प्रतिशत', 'युनिट', 'तला', 'फिट', 'इन्च')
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
    point = before in POINT
    for h in range(len(t) - 2, 0, -1):
        head, rest = t[:h], t[h:]
        unit, ending, v = (_unit_or_scale(rest) and _scale(rest) == 0) or rest.startswith('चोटि'), _ending(rest), _after_point(head) if point else _word(head)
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
        if fraction or point:  # सैँतीस दशमलव पाँचभन्दा を「37 度 500」と訳した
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
    k = at - 1
    while k + 1 < len(tok):
        k += 1
        if k > at and not joined[k]:
            break
        t = tok[k]
        sc = _scale(t)
        if sc == 0:
            v = first if (k == at and first is not None) else _number(t)
            attached, q = 0, _quarters(t)
            if k > at and cur == 0 and not last_num and (q != 0 or _half(t) is not None):  # एक हजार डेढ सय = 1150、दुई हजार सवा तीन सय = 2325
                alone = q == 0 or _scale(_at(tok, joined, k + 1)) > 0
                v = _half(t) if q == 0 else (Decimal(1) if q == 1 else None) if alone else _number(_at(tok, joined, k + 1))
                if v is None or _scale(_at(tok, joined, k + 1 if alone else k + 2)) == 0:
                    break
                v += QUARTER * q
                if not alone:
                    k += 1
            if v is None:
                v = _attached_number(t)
                if v is None:
                    break
                attached = _attached_scale(t)
            if last_num:
                break
            if k > at and t == 'छ' and not _unit_or_scale(_at(tok, joined, k + 1)) and not _at(tok, joined, k + 1).startswith(SIX_OF):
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


# 円: अठार मान -> 180000 येन（18万）、पाँच सेन -> 5000 येन。測った値（सुगर 120 मान）は、お金の言葉がそばに無ければ変えない
TEN_THOUSANDS = re.compile(r'(?<![\u0900-\u097F0-9.,:/-])(?:((?:एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस|दश|[0-9]{1,4}(?:\.[0-9]{1,2})?))([ \t\n\x0b\f\r]*[-–][ \t\n\x0b\f\r]*|[ \t\n\x0b\f\r]+देखि[ \t\n\x0b\f\r]+|[ \t\n\x0b\f\r]+))?(?:(?:(सवा|साढे|साडे|पौने)[ \t\n\x0b\f\r]+(?=[\u0900-\u0963\u0970-\u097F0-9.]))?((?:एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस|दश|[0-9]{1,4}(?:\.[0-9]{1,2})?)|(?:(?<=सवा[ \t\n\x0b\f\r])|(?<=साढे[ \t\n\x0b\f\r])|(?<=साडे[ \t\n\x0b\f\r])|(?<=पौने[ \t\n\x0b\f\r]))[\u0900-\u0963\u0970-\u097F]{2,12})|(डेढ))[ \t\n\x0b\f\r]*मान(?:[ \t\n\x0b\f\r]+(?:([1-9]000)|((?:एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस|दश|[0-9]{1,4}(?:\.[0-9]{1,2})?))[ \t\n\x0b\f\r]+सेन)(?![\u0900-\u0963\u0970-\u097F]))?(?:[ \t\n\x0b\f\r]+येन)?(?=(?:को|का|की|ले|लाई|मा|भन्दा|सम्म|देखि|जति|पनि|नै|बाट|चाहिँ)?(?![\u0900-\u0963\u0970-\u097F]))(?![ \t\n\x0b\f\r]+(?:बहादुर|सिंह|कुमार|प्रसाद|माया|सम्मान|राख))')
THOUSANDS = re.compile(r'(?<![\u0900-\u097F0-9.,:/-])((?:एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस|दश|[0-9]{1,4}(?:\.[0-9]{1,2})?))[ \t\n\x0b\f\r]*सेन(?:[ \t\n\x0b\f\r]+येन)?(?=(?:को|का|की|ले|लाई|मा|भन्दा|सम्म|देखि|जति|पनि|नै|बाट|चाहिँ)?(?![\u0900-\u0963\u0970-\u097F]))')
MEASURED_VALUE = re.compile(r'सुगर|चिनी|ग्लुकोज|रक्तचाप|प्रेसर|बिपी|बीपी|अक्सिजन|स्याचुरेसन|हिमोग्लोबिन|युरिक|क्यालोरी|सोडियम|पोटासियम|क्याल्सियम|भिटामिन|पल्स|नाडी|ज्वरो|तापक्रम|तापमान|कोलेस्ट्रोल|क्रिएटिनिन|जाँच|परीक्षण|रिपोर्ट')
PRICE_BEFORE = re.compile(r'(?:मेसिन|खर्च|शुल्क|भाडा|तलब|दाम|मूल्य|पैसा)[^।.!?,]*$')
PRICE_AFTER = re.compile(r'^(?:को|का|की|ले|मा|भन्दा|सम्म|देखि|जति|पनि|नै|बाट|चाहिँ)?[ \t\n\x0b\f\r]*(?:(?:बढी|कम|जति|मात्र|मात्रै)[ \t\n\x0b\f\r]+)?(?:येन|पर्छ|पर्यो|पर्ने|लाग्|तिर्|तिरे|तिरिन|खर्च|शुल्क|भाडा|पैसा|किन्|किने)')


def _ten_thousands(t):
    if 'मान' in t:
        measured = MEASURED_VALUE.search(t) is not None
        out, pos = '', 0
        for m in TEN_THOUSANDS.finditer(t):
            if (measured and not m[0].endswith('येन') and 'सेन' not in m[0]
                    and not PRICE_BEFORE.search(t[:m.start()]) and not PRICE_AFTER.search(t[m.end():])):
                continue
            if m[5] is None and _number(m[4]) is None:
                continue
            more = Decimal(m[6]) if m[6] else _number(m[7]) * 1000 if m[7] else Decimal(0)
            much = Decimal('1.5') if m[5] else _number(m[4]) + QUARTER * (_quarters(m[3]) if m[3] else 0)
            yen = _whole(much * 10000 + more)
            if yen is None or much <= 0:
                continue
            out += t[pos:m.start()]
            if m[1] is not None:  # बीस पच्चीस मान、20-25 मान: 20万から25万。ほかの数はそのまま前に残す
                least = _number(m[1])
                rng = 0 < least < much and (m[2].strip() != '' or much <= least * 2)
                out += f'{_whole(least * 10000)} देखि ' if rng else m[1] + m[2]
            out += yen + ' येन'
            pos = m.end()
        t = out + t[pos:]
    if 'सेन' not in t:
        return t
    out, pos = '', 0
    for m in THOUSANDS.finditer(t):
        yen = _whole(_number(m[1]) * 1000)
        if yen is not None:
            out += t[pos:m.start()] + yen + ' येन'
            pos = m.end()
    return out + t[pos:]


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
            elif not q and int(half) == 2 and _scale(after or '') == 0:
                repl[k], run_end[k] = 'साढे दुई', k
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
        if tok[k] == 'छ' and nxt is not None and nxt.startswith(SIX_OF):
            repl[k], run_end[k] = '6', k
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
    t = _ten_thousands(''.join(out).replace(HAIR, ''))
    return _reading(_degree(t if PRICE.search(t) else ROOM.sub(r'\1 नम्बर कोठामा ', t)))


# ---------------------------------------------------------------------------------------------------------------
# アプリの NeEnglishNumbers・NeNumberPairs の写し（main fa55422c, 2027-01-01）。理由と例は Java に書いてある。
# 英語の数の言葉（फाइभ हन्ड्रेड -> 500、वान ट्वेन्टी बाइ एटी -> 120/80）、小数、डेढ एमजी -> 1.5、単位（300 सिसी -> 300 एमएल）、
# 「2、3分」（दुई तीन मिनेट -> 2-3 मिनेट）。語の表と正規表現は magi-text/src/rules/tables.tsv から作った。
_E_WORD = '[\u0900-\u0963\u0970-\u097f\u200c\u200d]+'
_E_VALUE = {'इलेभन': 11, 'इलेभेन': 11, 'इलेवेन': 11, 'एइट': 8, 'एइटि': 80, 'एइटिन': 18, 'एइटी': 80, 'एइटीन': 18, 'एट': 8, 'एटिन': 18, 'एटी': 80, 'एटीन': 18, 'एट्टी': 80, 'एलेभेन': 11, 'जिरो': 0, 'जेरो': 0, 'टु': 2, 'टुवेन्टि': 20, 'टुवेन्टी': 20, 'टुवेल्भ': 12, 'टुवेल्व': 12, 'टू': 2, 'टेन': 10, 'ट्वान्टि': 20, 'ट्वान्टी': 20, 'ट्वेण्टी': 20, 'ट्वेन्टि': 20, 'ट्वेन्टी': 20, 'ट्वेल्भ': 12, 'ट्वेल्व': 12, 'थर्टि': 30, 'थर्टिन': 13, 'थर्टी': 30, 'थर्टीन': 13, 'थाउजन': 1000, 'थाउजन्ड': 1000, 'थाउजेन': 1000, 'थाउजेन्ट': 1000, 'थाउजेन्ड': 1000, 'थाउसेन्ड': 1000, 'थ्रि': 3, 'थ्री': 3, 'नाइन': 9, 'नाइनटि': 90, 'नाइनटिन': 19, 'नाइनटी': 90, 'नाइनटीन': 19, 'नाइन्टि': 90, 'नाइन्टिन': 19, 'नाइन्टी': 90, 'नाइन्टीन': 19, 'फर्टि': 40, 'फर्टी': 40, 'फाइब': 5, 'फाइभ': 5, 'फाइव': 5, 'फाईभ': 5, 'फिफ्टि': 50, 'फिफ्टिन': 15, 'फिफ्टी': 50, 'फिफ्टीन': 15, 'फोर': 4, 'फोर्टि': 40, 'फोर्टिन': 14, 'फोर्टी': 40, 'फोर्टीन': 14, 'वान': 1, 'सिक्स': 6, 'सिक्सटि': 60, 'सिक्सटिन': 16, 'सिक्सटी': 60, 'सिक्सटीन': 16, 'सिक्स्टि': 60, 'सिक्स्टिन': 16, 'सिक्स्टी': 60, 'सिक्स्टीन': 16, 'सेभन': 7, 'सेभन्टी': 70, 'सेभेन': 7, 'सेभेनटिन': 17, 'सेभेनटी': 70, 'सेभेनटीन': 17, 'सेभेन्टि': 70, 'सेभेन्टिन': 17, 'सेभेन्टी': 70, 'सेभेन्टीन': 17, 'सेवेन': 7, 'हण्ड्रेड': 100, 'हन्डरेड': 100, 'हन्डेड': 100, 'हन्ड्रेट': 100, 'हन्ड्रेड': 100}
_E_TIMES = {'ट्रिपल': 3, 'डबल': 2}
_E_NTH = {'एट्थ': 8, 'थर्ड': 3, 'नाइन्थ': 9, 'फर्स्ट': 1, 'फिफ्थ': 5, 'फोर्थ': 4, 'सिक्स्थ': 6, 'सेकेन्ड': 2, 'सेभेन्थ': 7}
_E_PART = {'अढाइ': 10, 'अढाई': 10, 'आधा': 2, 'डेढ': 6, 'पौने': -1, 'सवा': 1, 'साडे': 2, 'साढ़े': 2, 'साढे': 2}
_E_POINT = set('दशमलब दशमलव दसमलब दसमलव पोइण्ट पोइन्ट पोईन्ट प्वाइण्ट प्वाइन्ट प्वाईन्ट'.split())
_E_BY = set('ओभर बाइ बाय'.split())
_E_HALF = set('हाफ'.split())
_E_AND = set('एंड एण्ड एन्ड'.split())
_E_TO = set('टु टू'.split())
_E_OH = set('ओ ओह'.split())
_E_QUARTER = set('क्वाटर क्वार्टर'.split())
_E_ZERO = set('शुन्ना शुन्य शून्य सुन्ना सुन्य सून्य'.split())
_E_SCALE = set('लाख सय हजार'.split())
_E_OR = set('अथवा कि देखि या र वा हैन होइन'.split())
_E_LABEL = set('अक्सिजन उमेर एचबी एज एसपिओटु एसपीओटु ओटिपी कोठा कोड क्रिएटिनिन ग्रेड ग्लुकोज ज्वरो टेम्परेचर डोज तापक्रम तौल नंबर नम्बर नाडी पल्स पिनकोड पेज पोटासियम पौने प्रेसर फिभर फ्लोर बिपी बीपी बेड युनिट यूनिट रक्तचाप रुम रूम रेट लेभल लेभेल वार्ड वेट सवा साडे साढ़े साढे सुगर सोडियम स्केल स्कोर स्टेज स्याचुरेसन हार्टबिट हार्टरेट हिमोग्लोबिन'.split())
_E_TAKEN = set('औषधि गोली चक्की ट्याबलेट ट्याब्लेट'.split())
_E_CLOCK = set('अघि एएम तिर देखि पछि पिएम पीएम बजे बाट मा सम्म'.split())
_E_ENDINGS = tuple('सम्ममा सम्मको देखिको भन्दा सम्म देखि वटा ओटा जना बाट पछि अघि तिर लाई को का की के मा ले नै'.split())
_E_UNITS = tuple('मिनेट मिनट सेकेन्ड घण्टा घन्टा आवर दिन डेज हप्ता विक महिना मन्थ साल वर्ष बर्ष इयर बजे पटक टाइम्स चोटि जना वटा ओटा पिस कप गिलास ग्लास लिटर एमएल मिलि सीसी सिसी सिसि एमजी मिग्रा माइक्रो ग्राम किलो केजी पर्सेन्ट परसेन्ट प्रतिशत डिग्री डिग्रिज ट्याब्लेट ट्याबलेट चक्की गोली क्याप्सुल ड्रप थोपा युनिट यूनिट मिटर सेन्टिमिटर सेन्टी माइल एमएम सिएम सीएम रुपैयाँ रुपियाँ येन डलर सय हजार लाख करोड तला फ्लोर चम्चा स्पुन बोतल प्याकेट पोका पर्सन पेसेन्ट मान्छे मानिस स्टेप फिट इन्च एम्पुल भायल पफ एएम पीएम पिएम'.split())
_E_COUNTED = tuple('मिनेट मिनट सेकेन्ड घण्टा घन्टा आवर दिन डेज हप्ता विक महिना मन्थ साल वर्ष बर्ष इयर बजे पटक टाइम्स चोटि जना वटा ओटा पिस कप गिलास ग्लास ट्याब्लेट ट्याबलेट चक्की गोली क्याप्सुल चम्चा स्पुन बोतल प्याकेट'.split())
_E_AMOUNT = tuple('एमजी मिग्रा मिलिग्राम मिलि एमएल सीसी सिसी सिसि माइक्रो एमसिजी एमसीजी ग्राम किलो केजी लिटर युनिट यूनिट पर्सेन्ट परसेन्ट प्रतिशत डिग्री मिटर सेन्टि सेन्टी एमएम सिएम सीएम'.split())
_E_TIME = tuple('अहिले बज्यो बज्छ टाइम समय आउनु आउँछ जानु जाने भेट सुरु शुरु मिटिङ'.split())
_E_OWN = tuple('शून्य एक दुई तीन चार पाँच छ सात आठ नौ'.split())
_E_CC = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])([0-9]+(?:\.[0-9]+)?|एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस) ?(?:सिसी|सीसी|सिसि|सि\.? ?सि\.?|सी\.? ?सी\.?)(?! ?(?:टिभी|टीभी|टिभि|क्याम))(?=(?![^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])[\s\S]|$|को|का|मा|ले|भन्दा|सम्म|देखि|बाट|जति|नै)''')
_E_BOTTLES = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])([1-3]|एक|दुई|तीन) (?:सिसी|सीसी|सिसि|सि\.? ?सि\.?|सी\.? ?सी\.?)(?= (?:तेल|अचार|मह|सिरप|सिरफ))''')
_E_MICRO = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])([0-9]+(?:\.[0-9]+)?|एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस) ?(?:एमसीजी|एमसिजी|एम ?सी ?जी|एम ?सि ?जी)(?=(?![^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])[\s\S]|$|को|का|मा|ले|भन्दा|सम्म|देखि|बाट|जति|नै)''')
_E_IU = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])([0-9]+(?:\.[0-9]+)?|एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस) ?(?:आइ ?यु|आई ?यु|आइ ?यू|आई ?यू)(?=(?![^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])[\s\S]|$|को|का|मा|ले|भन्दा|सम्म|देखि|बाट|जति|नै)''')
_E_POWDER = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])([0-9]+(?:\.[0-9]+)?|एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस) ?पुरिया(?=(?![^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])[\s\S]|$|को|का|मा|ले|भन्दा|सम्म|देखि|बाट|जति|नै)''')
_E_DROP = re.compile(r'''(?<!एक )(?<!दुई )(?<!तीन )(?<!चार )(?<!पाँच )(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])([0-9]+(?:\.[0-9]+)?|एक|दुई|तीन|चार|पाँच|छ|सात|आठ|नौ|दस) ?(?:ड्रप(?:्?स)?|थोपा)(?=(?![^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])[\s\S]|$|को|का|मा|ले|भन्दा|सम्म|देखि|बाट|जति|नै)''')
_E_BODY = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?:आँखा|आखाँ|आँखाँ|आखा|कान|नाक|आई ड्रप)''')
_E_EACH = re.compile(r'''(?<![^\W\d_])(?<![\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])(?<![0-9.,/])(?<!सय )(?<!हजार )(?<!लाख )(?<!दशमलव )(?<!नम्बर )(?<!रुम )(?<!कोठा )(?<!बेड )(दुई|तीन|चार|पाँच|छ) ([0-9]+(?:\.[0-9]+)?|दस) ?(एमजी|एम\.? ?जी\.?|मिलिग्राम|मिग्रा|माइक्रोग्राम)( ?(?:को|का))?( (?:ट्याब्लेट|ट्याबलेट|चक्की|गोली|क्याप्सुल))?(?=(?![^\W\d_]|[\u0300-\u036f\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963])[\s\S]|$)''')
_P_PAIR = re.compile(r'''(?<![\u0900-\u097F0-9.,:/-])([\u0900-\u0963\u0970-\u097F]+|[0-9]{1,2})[ \t\n\x0b\f\r]+([\u0900-\u0963\u0970-\u097F]+|[0-9]{1,2})(?=[ \t\n\x0b\f\r]+([\u0900-\u0963\u0970-\u097F]+))''')
_P_NAMED = re.compile(r'''(?:कोठा|रुम|रूम|बेड|नम्बर|वार्ड|तला|चक्की|गोली|ट्याब्लेट|ट्याबलेट|दशमलव|पोइन्ट|सय|हजार|लाख|साढे|साडे|सवा|पौने)[ \t\n\x0b\f\r]+$''')
_P_COUNTED = re.compile(r'''^(?:मिनेट|मिनट|सेकेन्ड|घण्टा|घन्टा|घंटा|दिन|हप्ता|महिना|वर्ष|बर्ष|साल|जना|वटा|ओटा|पटक|चोटि|चोटी|बजे|चक्की|ट्याब्लेट|ट्याबलेट|गोली|क्याप्सुल|चम्चा|गिलास|कप|थोपा|मिटर|किलो|केजी|लिटर|मिलि|एमएल|एमजी|ग्राम|सय|हजार|लाख|रुपैयाँ|पाइला|तला)''')
_P_NUMBER_BEFORE = re.compile(r'''([\u0900-\u0963\u0970-\u097F]+|[0-9]+)[ \t\n\x0b\f\r]+$''')


def for_ne_ja(text):
    """アプリの NeNumberNormalizer.forNeJa: 訳す前の数の直しを全部、アプリと同じ順で。"""
    if not text:
        return text
    return _units(normalize(_pairs(_english(text))))


def _e_glued(s):
    """ट्वेन्टीफाइभ: 十の位と一の位を 1 語で書いた形。"""
    for k in range(5, len(s) - 2):
        tens, one = _E_VALUE.get(s[:k]), _E_VALUE.get(s[k:])
        if tens is not None and 20 <= tens <= 90 and one is not None and 1 <= one <= 9:
            return tens + one
    return None


def _e_known(s):
    return (s in _E_VALUE or _e_glued(s) is not None or s in _E_POINT or s in _E_BY or s in _E_HALF or s in _E_TIMES or s in _E_NTH)


class _W:
    """1 語: 位置、中の数の語、付いた語尾。"""

    def __init__(self, a, b, s):
        self.a, self.b = a, b
        self.all = self.word = s.replace('\u200c', '').replace('\u200d', '')
        self.ending = ''
        if not _e_known(self.all):
            for e in _E_ENDINGS:
                if self.all.endswith(e) and len(self.all) > len(e) and _e_known(self.all[:-len(e)]):
                    self.word, self.ending = self.all[:-len(e)], e
                    break

    @property
    def value(self):
        v = _E_VALUE.get(self.word)
        v = _e_glued(self.word) if v is None else v
        return -1 if v is None else v

    @property
    def digit(self):
        return 0 <= self.value <= 9

    @property
    def tens(self):
        return 20 <= self.value <= 90 and self.value % 10 == 0

    @property
    def nepali(self):
        v = 0 if self.word in _E_ZERO else _word(self.word)
        return -1 if v is None else v

    def split(self):
        if self.value < 0 and not self.ending and self.nepali < 0:
            for e in _E_ENDINGS:
                if self.all.endswith(e) and len(self.all) > len(e):
                    self.word = self.all[:-len(e)]
                    if self.nepali >= 0:
                        self.ending = e
                        return self
                    self.word = self.all
        return self


def _e_tail(x):
    return '' if x in ('', 'मा') else x if x in _E_ENDINGS else None


def _blank(s):
    return all(c <= ' ' for c in s)


class _Said:
    """read は (書き直し, 次の語の番号, 語尾を書かない, 前の数字につなぐ) か None。数は (値, 次の語の番号) か None。"""

    def __init__(self, t):
        self.t = t
        self.w = [_W(m.start(), m.end(), m[0]) for m in re.finditer(_E_WORD, t)]

    def between(self, i):
        return self.t[self.w[i - 1].b:self.w[i].a]

    def joined(self, i):
        return 0 < i < len(self.w) and not self.w[i - 1].ending and self.between(i) in (' ', '-', '  ')

    def unit(self, i):
        if not 1 <= i < len(self.w) or not _blank(self.between(i)):
            return False
        x = self.w[i].all
        return not x.startswith(('दिनु', 'दिन्')) and x.startswith(_E_UNITS)

    def counted(self, i):
        return self.unit(i) and self.w[i].all.startswith(_E_COUNTED)

    def amount(self, i):
        return self.unit(i) and not self.w[i].all.startswith('मिलिय') and self.w[i].all.startswith(_E_AMOUNT)

    def point(self, i):
        return self.joined(i) and self.w[i].word in _E_POINT and self.joined(i + 1)

    def is_by(self, i):
        return self.joined(i) and self.w[i].word in _E_BY

    def is_to(self, i):
        return self.w[i].word in _E_TO

    def in_front(self, at):
        m = re.search(r'([0-9०-९]+)( +)$', self.t[:at])
        if not m or len(m[2]) > 2 or len(m[1]) > 3 or self.t[:m.start()].endswith(('.', ',', ':', '/', '-')):
            return -1
        return int(m[1])

    def by_scale(self, i):
        return self.joined(i + 1) and (self.w[i + 1].value in (100, 1000) or self.w[i + 1].all in _E_SCALE)

    def scale(self, i):
        return self.joined(i) and self.w[i].value in (100, 1000)

    def read(self, i):
        w, a = self.w, self.w[i]
        before = w[i - 1] if i > 0 and _blank(self.between(i)) else None
        label = before is not None and before.all in _E_LABEL
        taken = before is not None and before.all in _E_TAKEN
        if a.word in _E_HALF:
            return ('आधा', i + 1, 0, 0) if not a.ending and (self.unit(i + 1) or taken) else None
        if a.word in _E_QUARTER:
            return ('1/4', i + 1, 0, 0) if not a.ending and (self.counted(i + 1) or taken) else None
        if a.all in _E_PART:
            return self.part(i)
        own = self.nepali(i) if a.value < 0 else None
        if own and not self.scale(i + 1):
            v, at = own
            f = self.fraction(at + 1, v) if self.point(at) else None
            if f is None or (v > 0 and f[1] - at == 2 and w[at + 1].value < 0 and f[0][0] != '0' and f[0][-1] != ',' and not w[at].word.startswith('दस')):
                return None
            return f'{v}.{f[0]}', f[1], 0, 0
        if not own and a.value < 0 and a.word not in _E_TIMES and a.word not in _E_POINT:
            return None
        s, k, count, twice = '', i, 0, False
        while k < len(w) and (k == i or self.joined(k)):
            x = w[k]
            follows = self.joined(k + 1) and w[k + 1].digit
            if x.word in _E_TIMES and not x.ending and follows:
                n = _E_TIMES[x.word]
                s, count, k, twice = s + str(w[k + 1].value) * n, count + n, k + 2, True
                continue
            oh = k > i and x.all in _E_OH and follows
            if (not oh and not x.digit) or self.by_scale(k):
                break
            s, count, k = s + ('0' if oh else str(x.value)), count + 1, k + 1
        run = int(s) if 2 <= count <= 3 and not twice else -1
        middle_to = run >= 0 and count == 3 and self.is_to(i + 1)
        rng = middle_to and a.value < w[i + 2].value
        if run >= 0 and self.point(k):
            f = self.fraction(k + 1, w[i + 2].value if rng else run)
            if f and rng:
                return f'{a.value}-{w[i + 2].value}.{f[0]}', f[1], 0, 0
            if f and 30 <= run <= 250:
                return f'{run}.{f[0]}', f[1], 0, 0
            if count == 2:
                return None
        if run >= 50 and self.is_by(k):
            m = self.lower(k + 1)
            if m:
                return f'{run}/{m[0]}', m[1], 0, 0
        if count >= 3 or twice:
            if rng and self.unit(i + 3):
                return f'{a.value}-{w[i + 2].value}', i + 3, 0, 0
            if middle_to and a.value == w[i + 2].value:
                return f'{a.value}対{a.value}', i + 3, 0, 0
            return s, k, 0, 0
        if a.word in _E_TIMES:
            return None
        if a.word in _E_POINT:
            if not self.joined(i + 1):
                return None
            digits = self.in_front(a.a)
            f = self.fraction(i + 1, max(digits, 0))
            if f is None:
                return None
            if digits >= 0:
                return ('.' + f[0], f[1], 0, 1) if f[1] - i > 2 or w[i + 1].value >= 0 else None
            alone = before is None or (before.value < 0 and before.nepali < 0 and before.all not in _E_SCALE)
            return ('0.' + f[0], f[1], 0, 0) if self.unit(f[1]) and self.in_front((before or a).a) < 0 and alone else None
        return self.counting(i, label)

    def counting(self, i, label):
        w, a = self.w, self.w[i]
        n = self.number(i)
        if n is None:
            return None
        v, e = n
        sure = e - i >= 2 or (v >= 11 and v not in (80, 100, 1000))
        if self.point(e):
            f = self.fraction(e + 1, v)
            if f:
                return f'{v}.{f[0]}', f[1], 0, 0
        if self.joined(e) and w[e].all in _E_AND:
            q = e + 2 if self.joined(e + 1) and w[e + 1].all in ('अ', 'ए') else e + 1
            if self.joined(q) and w[q].word in _E_HALF:
                return f'{v}.5', q + 1, 0, 0
        if e - i == 1 and self.joined(e):
            nth = _E_NTH.get(w[e].word)
            if (nth, v) in ((4, 1), (4, 3), (3, 1), (3, 2)):
                return f'{v}/{nth}', e + 1, 0, 0
            if 1 <= v <= 12:
                r = self.o_clock(e, v) or self.half_day(e, v, '')
                if r:
                    return r
        upper, by = v, e
        if 1 <= v <= 2 and self.joined(e):
            m = self.number(e)
            if m and 10 <= m[0] <= 99:
                upper, by = v * 100 + m[0], m[1]
        if upper >= 50 and self.is_by(by):
            m = self.lower(by + 1)
            if m:
                return f'{upper}/{m[0]}', m[1], 0, 0
        if self.joined(e) and self.is_to(e) and not w[e].ending and self.joined(e + 1):
            m = self.said(e + 1)
            if m and m[0] > v and (v >= 10 or m[0] >= 10) and (self.unit(m[1]) or v >= 11):
                return f'{v}-{m[0]}', m[1], 0, 0
        if self.joined(e) and not self.by_scale(e):
            m = self.number(e)
            r = self.beside(i, label, v, *m) if m else None
            if r:
                return r
        if e - i == 2 and w[e - 1].word in _E_NTH and w[e - 1].ending == 'मा':
            return f'{v} तारिख', e, 0, 0
        return (str(v), e, 0, 0) if sure or label or self.unit(e) or a.ending in ('वटा', 'जना', 'ओटा') or self.is_or(e) else None

    def o_clock(self, e, v):
        w = self.w
        q = e + 1 if w[e].all in _E_OH and self.joined(e + 1) and w[e + 1].all.startswith('क्लक') else e
        x = 'ओ' + w[q].all if q > e else w[e].all
        rest = _e_tail(x[len('ओक्लक'):]) if x.startswith('ओक्लक') else None
        if rest is None:
            return None
        return f'{v} बजे{rest}', q + 2 if not rest and self.joined(q + 1) and w[q + 1].all == 'मा' else q + 1, 1, 0

    def beside(self, i, label, v, m, end):
        w, ending = self.w, self.w[end - 1].ending
        units = self.unit(end)
        if 1 <= v <= 12 and m in (15, 30, 45) and not label:
            r = self.half_day(end, v, f':{m}')
            if r:
                return r
            nxt = w[end].all if end < len(w) else ''
            if ending in _E_CLOCK or (nxt in _E_CLOCK and not ending):
                said = not ending and nxt.startswith('बजे')
                return f"{v}:{m}{'' if said else ' बजे'}{'' if ending == 'मा' else ending}", end, 1, 0
            if not units and not any(x.all in _E_LABEL for x in w[max(0, i - 4):i]) and (v > 2 or any(x.all.startswith(_E_TIME) for x in w)):
                return f'{v}:{m} बजे', end, 0, 0
        if v <= 9 and m == v and self.counted(end):
            return f'{_E_OWN[v]} {_E_OWN[v]}', end, 0, 0
        if (v <= 9 and m <= 10 and m == v + 1) or (v, m) in ((5, 10), (10, 12), (10, 15), (10, 20)):
            return f'{v}-{m}', end, 0, 0
        if v in (19, 20) and 10 <= m <= 99:
            return str(v * 100 + m), end, 0, 0
        then = self.number(end) if self.joined(end) else None
        year = m in (19, 20) and then is not None and then[0] >= 10
        if 1 <= v <= 9 and 10 <= m <= 99 and not year:
            if v >= 2 and not label and m in (10, 15, 20) and self.joined(end) and w[end].all.startswith(('एमजी', 'मिग्रा', 'मिलिग्राम')):
                return f'{_E_OWN[v]} {m}', end, 0, 0
            one = v * 100 + m
            to = self.said(end + 1) if self.joined(end) and self.is_to(end) and self.joined(end + 1) else None
            return (f'{one}-{to[0]}', to[1], 0, 0) if to and to[0] > one else (str(one), end, 0, 0)
        if units and not label and v < m <= 9:
            return f'{v}-{m}', end, 0, 0
        return (f'{v}{m}', end, 0, 0) if v <= 9 and m <= 9 and v != m and (label or units) else None

    def part(self, i):
        w, more = self.w, _E_PART[self.w[i].all]   # 4 分の何
        if more >= 5 or w[i].all == 'आधा':
            if not self.amount(i + 1) or (more == 2 and w[i + 1].all.startswith(('लिटर', 'किलो', 'केजी', 'ग्राम', 'मिटर'))):
                return None
            return {2: '0.5', 6: '1.5'}.get(more, '2.5'), i + 1, 0, 0
        n = self.number(i + 1) if self.joined(i + 1) else None
        if n is None and self.joined(i + 1) and w[i + 1].nepali > 0:
            n = w[i + 1].nepali, i + 2
        if n is None:
            return ('1.25' if more > 0 else '0.75', i + 1, 0, 0) if more != 2 and self.amount(i + 1) else None
        if not 1 <= n[0] <= 99 or not self.amount(n[1]):
            return None
        return f'{n[0]}.5' if more == 2 else f'{n[0]}.25' if more > 0 else f'{n[0] - 1}.75', n[1], 0, 0

    def is_or(self, e):
        w = self.w
        on = w[e - 1].ending == 'देखि' and e < len(w) and self.between(e) == ' '
        q = e if on else e + 1
        if not on and not (self.joined(e) and w[e].all in _E_OR and self.joined(q)):
            return False
        m = self.number(q)
        return m is not None and (m[0] >= 11 or self.unit(m[1]))

    def half_day(self, i, hour, minutes):
        if not self.joined(i):
            return None
        x, e = self.w[i].all, i + 1
        if x in ('ए', 'पी', 'पि') and self.joined(e):
            x, e = x + self.w[e].all, e + 1
        am = x.startswith('एएम')
        rest = _e_tail(x[len('एएम') if am else len('पीएम'):]) if am or x.startswith(('पीएम', 'पिएम')) else None
        if rest is None:
            return None
        if am:
            part = 'राति' if hour == 12 or hour <= 3 else 'बिहान'
        else:
            part = 'दिउँसो' if hour == 12 or hour <= 4 else 'बेलुका' if hour <= 7 else 'राति'
        if not rest and self.joined(e) and self.w[e].all == 'मा':
            e += 1
        return f'{part} {hour}{minutes} बजे{rest}', e, 1, 0

    def lower(self, i):
        if not self.joined(i):
            return None
        w, m = self.w, self.number(i)
        if m and m[0] < 20 and w[i].digit and self.joined(i + 1) and w[i + 1].digit:
            m = w[i].value * 10 + w[i + 1].value, i + 2
            if m[0] < 20 and self.joined(i + 2) and w[i + 2].digit:
                m = m[0] * 10 + w[i + 2].value, i + 3
        return m if m and 20 <= m[0] <= 200 else None

    def nepali(self, i):
        w, v, e = self.w, self.w[i].nepali, i + 1
        if w[i].all == 'सय':
            v = 100
        elif 1 <= v <= 9 and self.joined(e) and w[e].all == 'सय':
            v, e = v * 100, e + 1
        else:
            return None if v < 0 else (v, e)
        r = w[e].nepali if self.joined(e) else -1
        return (v + r, e + 1) if r > 0 else (v, e)

    def fraction(self, i, whole):
        """「点」の後: 1 けたずつ、または 1 つの数。(数字, 次の語の番号) か None。"""
        w, f, q = self.w, '', i
        body = 34 <= whole <= 43 or 94 <= whole <= 108
        while q < len(w) and (q == i or self.joined(q)) and len(f) < 4:
            x = w[q].split()
            d = x.value if x.digit else x.nepali
            if (not 0 <= d <= 9 or self.by_scale(q)
                    or (q > i and (x.word == 'छ' or (whole > 0 and (body or d in (1, 2)) and self.joined(q + 1) and self.two(q + 1) is not None)))):
                break
            f, q = f + str(d), q + 1
        if len(f) > 1 and ((self.counted(q) and (body or f[-1] != '5')) or self.point(q)):
            return f[:-1] + ',', q - 1
        if len(f) == 1 and whole == 0 and self.joined(q):
            m = self.two(q)
            if m and self.unit(m[1]) and not self.counted(m[1]):
                f, q = f + str(m[0]), m[1]
        if f:
            return f, q
        if i >= len(w):
            return None
        m = self.two(i)
        if m is None and whole == 0:
            m = self.nepali(i)
            m = m if m and m[0] >= 100 else None
        return (str(m[0]), m[1]) if m else None

    def two(self, i):
        m = self.small(i)
        if m is None and self.w[i].split().nepali >= 0:
            m = self.w[i].nepali, i + 1
        return m if m and 10 <= m[0] <= 99 else None

    def number(self, i):
        h = self.hundreds(i)
        if h and h[0] < 1000 and self.joined(h[1]) and self.w[h[1]].value == 1000:
            e = h[1] + 1
            rest = self.hundreds(e) if self.joined(e) else None
            return (h[0] * 1000 + rest[0], rest[1]) if rest and rest[0] < 1000 else (h[0] * 1000, e)
        return h

    def hundreds(self, i):
        s = self.small(i)
        if s is None:
            v = self.w[i].value if i < len(self.w) else -1
            return (v, i + 1) if v == 1000 else self.rest(v, i + 1) if v == 100 else None
        return self.rest(s[0] * 100, s[1] + 1) if 0 < s[0] < 100 and self.joined(s[1]) and self.w[s[1]].value == 100 else s

    def rest(self, v, e):
        w = self.w
        q = e + 1 if self.joined(e) and w[e].all in _E_AND else e
        if not self.joined(q):
            return v, e
        to = self.number(q + 1) if self.is_to(q) and self.joined(q + 1) else None
        r = None if (to and to[0] >= 10) or self.up_to(q) else self.small(q)
        if r is None and to is None and w[q].all != 'छ' and w[q].nepali > 0:
            r = w[q].nepali, q + 1
        return (v, e) if r is None or (r[0] <= 9 and self.counted(r[1])) else (v + r[0], r[1])

    def small(self, i):
        if i >= len(self.w):
            return None
        x = self.w[i]
        v = x.value
        if 0 <= v <= 19 or (20 < v < 100 and not x.tens):
            return v, i + 1
        if v < 0 and 1 <= x.nepali <= 9 and x.all != 'छ' and self.scale(i + 1):
            return x.nepali, i + 1
        if not x.tens:
            return None
        if self.joined(i + 1):
            y = self.w[i + 1]
            if y.digit and y.value > 0 and not (self.joined(i + 2) and self.w[i + 2].value == 100) and not self.up_to(i + 1):
                return v + y.value, i + 2
            if y.word in _E_NTH:
                return v + _E_NTH[y.word], i + 2
            if 1 <= y.nepali <= 9 and y.all != 'छ' and (self.amount(i + 2) or self.point(i + 2)):
                return v + y.nepali, i + 2
        return v, i + 1

    def said(self, i):
        n = self.number(i)
        m = self.number(i + 1) if n and 1 <= n[0] <= 9 and n[1] == i + 1 and self.joined(i + 1) else None
        return (n[0] * 100 + m[0], m[1]) if m and 10 <= m[0] <= 99 else n

    def up_to(self, i):
        if not self.is_to(i) or not self.joined(i + 1):
            return False
        nxt = self.w[i + 1].value
        if nxt >= 10:
            return nxt != 1000
        m = self.said(i + 1) if nxt == 1 else None
        return m is not None and m[0] >= 100 and not self.is_by(m[1])


def _english(t):
    """NeEnglishNumbers.toDigits"""
    s = _Said(t)
    w = s.w
    if not any(x.value >= 0 or x.word in _E_HALF or x.word in _E_POINT or x.word in _E_QUARTER or x.all in _E_PART for x in w):
        return t
    out, done, number, i = '', 0, '', 0
    while i < len(w):
        if w[i].all == 'एन' and s.joined(i + 1) and 1 <= w[i + 1].value <= 5 and not (s.joined(i + 2) and w[i + 2].value >= 0):
            out += f'{t[done:w[i].a]}N{w[i + 1].value}{w[i + 1].ending}'   # 日本語の試験 N3
            done, i = w[i + 1].b, i + 2
            continue
        r = s.read(i)
        if r is None:
            i += 1
            continue
        digits, end, whole, glued = r
        a = done + len(t[done:w[i].a].rstrip(' ')) if glued else w[i].a
        if (0 < done < a and _blank(t[done:a]) and digits[0].isdecimal() and out[-1:].isdecimal()
                and ('.' in number or '/' in digits or s.unit(end))):
            out += ','
        out += t[done:a] + digits + ('' if whole else w[end - 1].ending)
        number, done, i = digits, w[end - 1].b, end
    return out + t[done:]


def _units(t):
    """NeEnglishNumbers.units: モデルが別の物と読む単位。"""
    for p, unit in ((_E_BOTTLES, 'बोतल'), (_E_CC, 'एमएल'), (_E_MICRO, 'माइक्रोग्राम'), (_E_IU, 'युनिट'), (_E_POWDER, 'प्याकेट')):
        t = p.sub(lambda m: f'{m[1]} {unit}', t)
    if _E_BODY.search(t):
        t = _E_DROP.sub(lambda m: f'{_E_OWN.index(m[1]) if m[1] in _E_OWN else m[1]} थोपा', t)
    out, pos = '', 0
    for m in _E_EACH.finditer(t):
        amount, n = '10' if m[2] == 'दस' else m[2], _E_OWN.index(m[1])
        v = float(amount)
        rng = v == n + 1 or (n == 5 and v == 10)
        if not rng and v <= n + 2:
            continue
        out += t[pos:m.start()] + (f'{n}-{amount}' if rng else f"{amount} {m[3]}{m[4] or ''}{m[5] or ''} {m[1]} वटा")
        pos = m.end(2) if rng else m.end()
    return out + t[pos:]


def _p_value(s):
    if 1 <= len(s) <= 3 and _all_digits(s):
        return int(s)
    v = 0 if s == 'शून्य' else _word(s)
    return -1 if v is None else v


def _pairs(t):
    """NeNumberPairs: दुई तीन मिनेट -> 2-3 मिनेट、नब्बे दुई प्रतिशत -> 92 प्रतिशत。"""
    out, done, at = '', 0, 0
    while True:
        m = _P_PAIR.search(t, at)
        if m is None:
            return out + t[done:]
        x, y, unit, front, to = _p_value(m[1]), _p_value(m[2]), m[3], t[done:m.start()], None
        b = _P_NUMBER_BEFORE.search(front)
        if x > 0 and y > 0 and not _P_NAMED.search(front) and not (b and _p_value(b[1]) >= 0):
            near = y == x + 1 or (x, y) in ((5, 7), (2, 4), (10, 12)) or (x >= 10 and x % 5 == 0 and (y == x + 5 or (y == x + 10 and x % 10 == 0)))
            if near and _P_COUNTED.search(unit):
                to = f'{x}-{y}'
            elif x >= 20 and x % 10 == 0 and y <= 9 and unit.startswith('प्रतिशत'):
                to = str(x + y)
        if to is None:
            at = m.end(1)
            continue
        out += front + to
        done = at = m.end(2)
