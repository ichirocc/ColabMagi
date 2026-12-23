"""ネパール語 ASR の正解テキスト正規化と、介護重要語の一致判定。依存なし（標準ライブラリのみ）。

学習・評価・TTS 原稿の全部でこの1つの正規化を使う（揃っていないと CER が水増し・過小評価される）。
"""
from __future__ import annotations

import re
import unicodedata

_DEV_DIGITS = str.maketrans('0123456789', '०१२३४५६७८९')
_ASCII_DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')
# 句読点・記号は読み上げないので空白にする（। ॥ も）
_DROP = re.compile(r'[\u0964\u0965\u00a0"“”‘’\'`´,.;:!?¡¿()\[\]{}<>«»…\-–—_/\\|*#@&%^~+=]')
# ZWJ/ZWNJ（字形を指定するだけの見えない文字）は表記ゆれの元なので「詰めて」消す。12-21 までは空白に置き換えていたため、
# गर्‍यो（した）のような語が「गर् यो」と 2 語に割れていた（OpenSLR54 の 0.6%・FLEURS 学習の 3.8% の文）
_ZW = re.compile('[\u200c\u200d]')
_RA_YA = re.compile('र् (?=य)')
_SPACE = re.compile(r'\s+')
_DEVANAGARI = re.compile(r'[\u0900-\u097f]')
_LATIN = re.compile(r'[A-Za-z]')


def normalize(text: str) -> str:
    """NFC → ZWJ/ZWNJ を詰めて消す → 数字をデーヴァナーガリー数字へ → 句読点除去 → 空白を1つに → 「र् य」を詰める。"""
    t = unicodedata.normalize('NFC', text or '')
    t = _ZW.sub('', t)
    t = t.translate(_DEV_DIGITS)
    t = _DROP.sub(' ', t)
    # 「र् य」は必ず詰める（古いラベルで学習したモデルは गर्‍यो を「गर् यो」と書く。正解側も認識結果側も同じ形にそろえる）
    return _RA_YA.sub('र्', _SPACE.sub(' ', t).strip())


_SCALES = ((10_000_000, 'करोड'), (100_000, 'लाख'), (1000, 'हजार'), (100, 'सय'))
_DIGIT_EDGE = re.compile('(?<=[0-9०-९])(?=[\u0904-\u0963])|(?<=[\u0904-\u0963])(?=[0-9०-९])')
_NUMBER = re.compile(r'(?<![\d.,:/])(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d{1,2}))?(?![\d,.:/]*\d)')


def spoken_numbers(text: str) -> str:
    """学習の正解文の数を、声で言うとおりの並びにする: 6,500 → 6 हजार 5 सय、120 → 1 सय 20、1990 → 19 सय 90、37.5 → 37 दशमलव 5。
    1 つの言葉に 1 つの数字だけが対応するので、0 の数をまちがえたり、小数点が消えたりしない（12-23 に見つけた誤り: 6,500 が「6 500」、37.5 が
    「37 5」という正解で学習していて、公開したモデルは 40,000 を 4000、35.4 を 35、201 を 2001 と書いた）。アプリの数の直し（NeNumberNormalizer）が
    「1 सय 20」を 120 に、「37 दशमलव 5」を 37.5 に戻す。
    1100〜1999 は、桁区切りが無ければ年の読み方（सत्र सय पचपन्न）。FLEURS の録音 60 本で、ほかの読み方は無かった。
    変えないもの: 時刻や比（9:30、3/2）、0 で始まる数、8 桁以上（年が 2 つ続いたもの）。"""
    def say(m):
        whole, dec, out = m[1].replace(',', ''), m[2], []
        if len(whole) > 7 or whole[0] == '0' and len(whole) > 1:
            return m[0]
        n = int(whole)
        for size, name in _SCALES[3:] if 1100 <= n < 2000 and ',' not in m[1] else _SCALES:
            if n >= size:
                out += [str(n // size), name]
                n %= size
        if n or not out:
            out.append(str(n))
        return ' '.join(out + (['दशमलव', dec] if dec else []))
    return _NUMBER.sub(say, unicodedata.normalize('NFC', text or '').translate(_ASCII_DIGITS))


def apart(text: str) -> str:
    """数字と、すぐ前後の字を離す（2011मा → 2011 मा、ए330 → ए 330）。"""
    return _DIGIT_EDGE.sub(' ', text or '')


def label(raw: str) -> str:
    """原文から、学習の正解文を作る。数字に付いた語尾は離す（2011मा → २ हजार ११ मा）。付いたままだと、アプリが 2011 につなげられない。
    数の言葉（पच्चिस）も数字にする。言葉と数字が混ざった正解文で教えると、同じ声を、あるときは数字、あるときは言葉で書くようになる。"""
    from asr.ne_numbers import in_digits        # 数の言葉の表は、このファイルを使う側にある
    return in_digits(normalize(spoken_numbers(apart(raw))))


def normalize_v1(text: str) -> str:
    """12-21 までの正規化（ZWJ/ZWNJ を空白にしていた）。保存済みラベルの直し表を作るためだけに残す。"""
    t = unicodedata.normalize('NFC', text or '')
    t = t.translate(_DEV_DIGITS)
    t = _DROP.sub(' ', _ZW.sub(' ', t))
    return _SPACE.sub(' ', t).strip()


_LABEL_FIX: dict | None = None


def repair(text: str) -> str:
    """古い正規化で保存したラベル（データ準備の出力）を、今の正規化に合わせて直す。
    1) 直し表（label_fix.py が公開の原文から作る「古いラベル → 正しいラベル」。環境変数 ASR_LABEL_FIX の json）があれば引く
    2) 無くても、いちばん多い割れ方「र् य」（गर्‍यो・पर्‍यो・पुर्‍याउन など）と、数の書き方（label）は規則で直す
       （本当に「र्」で終わる語の次に「य」で始まる語が来る例は OpenSLR54・FLEURS・アプリの言い回し集に 0 件）"""
    global _LABEL_FIX
    if _LABEL_FIX is None:
        import json
        import os
        p = os.environ.get('ASR_LABEL_FIX', '')
        try:
            _LABEL_FIX = json.load(open(p, encoding='utf-8')) if p and os.path.exists(p) else {}
        except (OSError, ValueError):
            _LABEL_FIX = {}
    if not text:
        return text
    t = _LABEL_FIX.get(text)
    return t if t is not None else label(text)


def is_speakable_nepali(text: str) -> bool:
    """TTS 原稿・学習に使える文か（ラテン文字なし・デーヴァナーガリーを含む）。"""
    return bool(_DEVANAGARI.search(text or '')) and not _LATIN.search(text or '')


def cer_counts(ref: str, hyp: str) -> tuple[int, int]:
    """(編集距離, 参照の文字数)。空白は1文字として数える（語境界の誤りも誤りにする）。"""
    r, h = list(ref), list(hyp)
    if not r:
        return len(h), 0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1], len(r)


# 介護重要語（仕様書 §5 の例＋表記ゆれ）。キー = 代表表記、値 = 同じ語とみなす表記
CARE_TERMS = {
    'चाक': ['चाक'],                       # お尻
    'प्याड': ['प्याड'],                   # パッド
    'बेड': ['बेड'],                       # ベッド
    'खुट्टा': ['खुट्टा'],                 # 足
    'दायाँ': ['दायाँ', 'दाहिने', 'दायाँपट्टि'],  # 右
    'बायाँ': ['बायाँ', 'देब्रे', 'बायाँपट्टि'],   # 左
    'ह्विलचेयर': ['ह्विलचेयर', 'ह्वीलचेयर', 'व्हीलचेयर', 'ह्वीलचियर'],  # 車椅子
}


def term_hits(ref: str, hyp: str, terms: dict | None = None) -> list[tuple[str, bool]]:
    """ref に出てくる重要語ごとに (語, hyp にも出たか)。表記ゆれはどれか1つ出れば一致。"""
    terms = terms or CARE_TERMS
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    out = []
    for key, forms in terms.items():
        forms_n = [normalize(f) for f in forms]
        if any(f in ref_n for f in forms_n):
            out.append((key, any(f in hyp_n for f in forms_n)))
    return out


# 介護重要語 第 2 版（Stage 3 の報酬と評価で数える）。第 1 版の 7 語に、12-19 の実ログで訂正のあった語（正しい言い方の側:
# फर्कनु 向く・सफा きれい・मिलाउनु 直す・अब 今度は・उठ् 上がる・सकियो できました）と、介護の基本語（体の部位・向き・動作・物・
# 状態・排泄・バイタル）を足したもの。つづりはアプリの辞書（言い回し集・用語集）に合わせてある。
# 照合は「語の頭から」: 語幹（फर्क・उठ・बस など）は活用形（फर्कनुहोस्・उठाउनुहोस्・बसेर）にも当たり、語の途中（दोकान の कान）には当たらない。
CARE_TERMS_V2 = {
    'चाक': ['चाक'], 'प्याड': ['प्याड'], 'बेड': ['बेड'], 'खुट्टा': ['खुट्टा'],
    'दायाँ': ['दायाँ', 'दाहिने'], 'बायाँ': ['बायाँ', 'देब्रे'],
    'ह्विलचेयर': ['ह्विलचेयर', 'ह्वीलचेयर', 'व्हीलचेयर', 'ह्वीलचियर'],
    'फर्क': ['फर्क'], 'सफा': ['सफा'], 'मिलाउ': ['मिलाउ'], 'अब': ['अब'], 'उठ': ['उठ'], 'सकियो': ['सकियो', 'सक्यो'],
    'कम्मर': ['कम्मर'], 'पिठ्युँ': ['पिठ्युँ', 'पिठ्यूँ'], 'टाउको': ['टाउको'], 'हात': ['हात'], 'घुँडा': ['घुँडा'], 'काँध': ['काँध'],
    'पेट': ['पेट'], 'छाती': ['छाती'], 'मुख': ['मुख'], 'आँखा': ['आँखा'], 'कान': ['कान'], 'घाँटी': ['घाँटी'], 'दाँत': ['दाँत'],
    'छाला': ['छाला'], 'औंला': ['औंला', 'औँला'],
    'माथि': ['माथि'], 'तल': ['तल'], 'अगाडि': ['अगाडि'], 'पछाडि': ['पछाडि'], 'छेउ': ['छेउ'],
    'बस': ['बस'], 'सुत': ['सुत'], 'समात': ['समात'], 'फेर्': ['फेर्'], 'पुछ': ['पुछ'], 'निल': ['निल'], 'तान': ['तान'],
    'हिँड': ['हिँड', 'हिंड'], 'नुहाउ': ['नुहाउ'], 'पर्ख': ['पर्ख'],
    'डाइपर': ['डाइपर'], 'ओछ्यान': ['ओछ्यान'], 'शौचालय': ['शौचालय'], 'ट्वाइलेट': ['ट्वाइलेट'], 'औषधि': ['औषधि', 'औषधी'],
    'पानी': ['पानी'], 'खाना': ['खाना'], 'चिया': ['चिया'], 'लुगा': ['लुगा'], 'जुत्ता': ['जुत्ता'], 'कुर्सी': ['कुर्सी'], 'रुमाल': ['रुमाल'],
    'दुख': ['दुख'], 'ज्वरो': ['ज्वरो'], 'खोकी': ['खोकी'], 'वाकवाकी': ['वाकवाकी'], 'चिसो': ['चिसो'], 'तातो': ['तातो'],
    'गाह्रो': ['गाह्रो'], 'ठिक': ['ठिक', 'ठीक'], 'बिस्तारै': ['बिस्तारै', 'विस्तारै'], 'फेरि': ['फेरि'],
    'पिसाब': ['पिसाब'], 'दिसा': ['दिसा'], 'तापक्रम': ['तापक्रम'], 'रक्तचाप': ['रक्तचाप'], 'प्रेसर': ['प्रेसर'], 'सास': ['सास'],
}
_START_CACHE: dict = {}


def has_term(text_norm: str, forms: list[str]) -> bool:
    """正規化済みの文に、語の頭から始まる形で forms のどれかが出るか。"""
    for f in forms:
        rx = _START_CACHE.get(f)
        if rx is None:
            rx = _START_CACHE[f] = re.compile('(?<![\u0900-\u097f])' + re.escape(normalize(f)))
        if rx.search(text_norm):
            return True
    return False


def term_hits_v2(ref: str, hyp: str, terms: dict | None = None) -> list[tuple[str, bool]]:
    """ref に出てくる重要語（第 2 版・語の頭から照合）ごとに (語, hyp にも出たか)。"""
    terms = terms or CARE_TERMS_V2
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    return [(key, has_term(hyp_n, forms)) for key, forms in terms.items() if has_term(ref_n, forms)]


def care_side(ref: str) -> str:
    """介護重要語の評価発話を 探索 / 確認 に分ける（原稿の文で決まる。同じ文の別話者・別の言い方は必ず同じ側）。
    探索側は発話ごとの誤りを見てデータ作りに使ってよい。確認側は採否の判定専用で、数字しか見ない。"""
    import hashlib
    # 保存時の形（古い正規化）で決める。呼ぶ側は、直す前の文（ref0）があればそれを渡す
    h = int(hashlib.md5(normalize_v1(ref).encode('utf-8')).hexdigest()[:8], 16)
    return 'explore' if h % 2 == 0 else 'confirm'
