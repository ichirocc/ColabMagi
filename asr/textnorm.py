"""ネパール語 ASR の正解テキスト正規化と、介護重要語の一致判定。依存なし（標準ライブラリのみ）。

学習・評価・TTS 原稿の全部でこの1つの正規化を使う（揃っていないと CER が水増し・過小評価される）。
"""
from __future__ import annotations

import re
import unicodedata

_DEV_DIGITS = str.maketrans('0123456789', '०१२३४५६७८९')
# 句読点・記号は読み上げないので消す（। ॥ も）。ZWJ/ZWNJ は表記ゆれの元なので消す
_DROP = re.compile(r'[\u0964\u0965\u200c\u200d\u00a0"“”‘’\'`´,.;:!?¡¿()\[\]{}<>«»…\-–—_/\\|*#@&%^~+=]')
_SPACE = re.compile(r'\s+')
_DEVANAGARI = re.compile(r'[\u0900-\u097f]')
_LATIN = re.compile(r'[A-Za-z]')


def normalize(text: str) -> str:
    """NFC → 数字をデーヴァナーガリー数字へ → 句読点除去 → 空白を1つに。"""
    t = unicodedata.normalize('NFC', text or '')
    t = t.translate(_DEV_DIGITS)
    t = _DROP.sub(' ', t)
    return _SPACE.sub(' ', t).strip()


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


def care_side(ref: str) -> str:
    """介護重要語の評価発話を 探索 / 確認 に分ける（原稿の文で決まる。同じ文の別話者・別の言い方は必ず同じ側）。
    探索側は発話ごとの誤りを見てデータ作りに使ってよい。確認側は採否の判定専用で、数字しか見ない。"""
    import hashlib
    h = int(hashlib.md5(normalize(ref).encode('utf-8')).hexdigest()[:8], 16)
    return 'explore' if h % 2 == 0 else 'confirm'
