"""Stage 3 用データの原稿を決める（文字だけの処理。音声の部品に依存しない＝どこでも試験できる）。rl_data.py が使う。

アプリ（MagiTranslator）の辞書から:
  正例の原稿   言い回し集のネパール語側（文）と、用語集のネパール語側（短い語句）
  負例の原稿   日本語の数字・カウント・短い返事・介護の声かけ（一般的な言い方）と、言い回し集の日本語側
を取り出し、アプリ自身の表（ヒンディー語の混入を直す ne_word_fix.tsv・捨てる ne_hindi_reject.txt）でふるいにかける。
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import textnorm  # noqa: E402

APP_FILES = {
    'phrases': ['dictionaries/phrases.tsv', 'app/src/main/assets/jane/phrases_builtin.tsv'],
    'terms_ne_first': ['dictionaries/ne_ja_terms.tsv', 'app/src/main/assets/jane/terms_builtin_ne_ja.tsv',
                       'app/src/main/assets/jane/terms_extra_ne_ja.tsv'],
    'terms_ja_first': ['dictionaries/ja_ne_terms.tsv', 'app/src/main/assets/jane/terms_builtin_ja_ne.tsv'],
    'word_fix': ['app/src/main/resources/jane/ne_word_fix.tsv'],
    'hindi_reject': ['app/src/main/resources/jane/ne_hindi_reject.txt'],
    'short_replies': ['app/src/main/resources/jane/short_replies.txt'],
}
MAX_LABEL = 140  # これより長い文は 12 秒に収まらないので合成しない

_DEV = '\u0900-\u097f'
_DEVA_ONLY = re.compile(f'^[{_DEV} ]+$')
_PAREN = re.compile(r'[（(][^）)]*[）)]')
_DEV_DIGITS = str.maketrans('0123456789', '०१२३४५६७८९')
_JA = re.compile(r'[\u3040-\u30ff\u4e00-\u9fff]')


def h01(s: str) -> float:
    """prep_data.h01 と同じ（Stage 1 と同じ文が同じ側に取り置かれるように）。"""
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def parse_tsv(text: str) -> list[list[str]]:
    out = []
    for line in text.splitlines():
        line = line.rstrip('\r')
        if not line.strip() or line.startswith('#'):
            continue
        out.append(line.split('\t'))
    return out


def _word_re(pat: str) -> re.Pattern:
    """アプリ（NeWordFix / NanoJaNe）と同じ照合: 前後がデーヴァナーガリーでない位置だけ（語の途中には当てない）。"""
    b = '\u0900-\u0963\u0966-\u097F'
    return re.compile(f'(?<![{b}])(?:{pat})(?![{b}])')


def word_fixer(tsv: str):
    """アプリの ne_word_fix.tsv（誤り<TAB>正しい語。ヒンディー語の混入など）を当てる関数を返す。"""
    rules = [(_word_re(re.escape(r[0])), r[1]) for r in parse_tsv(tsv) if len(r) >= 2 and r[0]]

    def fix(s: str) -> str:
        for rx, right in rules:
            s = rx.sub(lambda _m, right=right: right, s)
        return s
    return fix


def hindi_rejecter(txt: str):
    """アプリの ne_hindi_reject.txt（1 行 1 語・正規表現可）に当たる文を見つける関数を返す。"""
    pats = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            pats.append((line, _word_re(line)))
        except re.error:
            continue

    def hit(s: str) -> str:
        for name, rx in pats:
            if rx.search(s):
                return name
        return ''
    return hit


def speak_pair(raw: str) -> tuple[str, str] | None:
    """(合成音声に渡す文, 正解ラベル)。読めない文は None。
    読み上げと正解がずれないようにする: 括弧の注記は両方から消す。小数点は「दशमलव」と書く（声はそう読む。句読点を消すと
    37.5 が「37 5」になってしまう）。数字の間の : / - は空白に。合成には抑揚のために , ? ! । だけ残す。"""
    t = unicodedata.normalize('NFC', raw or '').replace('\u200c', '').replace('\u200d', '')
    t = _PAREN.sub(' ', t).translate(_DEV_DIGITS)
    t = re.sub(r'(?<=[०-९])\.(?=[०-९])', ' दशमलव ', t)
    t = re.sub(r'(?<=[०-९])[:/\-–—~〜](?=[०-९])', ' ', t)
    label = textnorm.normalize(t)
    if not label or not _DEVA_ONLY.match(label):
        return None
    say = re.sub(r'\s+', ' ', re.sub(f'[^{_DEV}\\s,?!]', ' ', t)).strip()
    return say, label


def split_alternatives(term: str) -> list[str]:
    """用語の「हाँडे (मम्प्स)」のような併記を 2 語に分ける。語幹の印 ~ が付くものは単独では言えないので除く。"""
    term = term.strip()
    if not term or term.endswith('~'):
        return []
    out = [_PAREN.sub(' ', term).strip()]
    out += [m.strip('（()） ') for m in _PAREN.findall(term)]
    return [x for x in out if x]


def clean_ja(s: str) -> str:
    """日本語側の文を合成用に整える。記号・括弧の注記・伏せ字入りは使わない。"""
    s = unicodedata.normalize('NFKC', s or '').strip()
    s = _PAREN.sub('', s)
    if not s or not _JA.search(s) or re.search(r'[A-Za-z〇○●◯×]|[\u0900-\u097f]', s):
        return ''
    return re.sub(r'\s+', '', s)


def ja_generic() -> list[tuple[str, str]]:
    """日本語の数字・カウント・短い声かけ（一般的な言い方。個人のログの文は入れない）。(文, 種類)"""
    out = [(str(n), 'number') for n in range(0, 101)]
    out += [(f'{n}回', 'number') for n in (1, 2, 3, 5, 10)] + [(f'{n}番', 'number') for n in (1, 2, 3, 4, 5)]
    counts = ['1、2、3', '1、2、3、4、5', 'いち、にの、さん', 'いち、に、さん、し', 'せーの', 'いっせーのーで', 'さん、はい',
              '5、4、3、2、1', 'ひとつ、ふたつ、みっつ', '6、7、8、9、10', '10、20、30', '11、12、13', '18', '40',
              'じゅうはち', 'よんじゅう', 'にじゅう', 'さんじゅうろく', 'ひゃく']
    out += [(c, 'count') for c in counts]
    vitals = ['36度5分', '36度8分です', '37度2分', '37度5分あります', '体温は36度4分です', '血圧は120の80です', '上が130、下が85です',
              '脈は72です', '酸素は98です', '7時です', '10時半です', '3時になりました', '12時です', '8時30分', '300ミリリットル',
              '半分食べました', '全部食べました', '2回出ました', '1回です']
    out += [(v, 'vital') for v in vitals]
    calls = ['はい', 'はーい', 'はいはい', 'うん', 'ええ', 'そうそう', 'そうです', 'いいえ', 'ちょっと待って', '待ってください', 'オッケー',
             'よいしょ', 'どっこいしょ', 'もう一回', 'もう少し', 'あと少し', 'ゆっくり', 'ゆっくりでいいですよ', '大丈夫ですか', '痛くないですか',
             'いいですよ', 'できました', '終わりました', 'ありがとう', 'ありがとうございます', 'すみません', 'お願いします', 'おはようございます',
             'お疲れさまです', '失礼します', '右', '左', '上', '下', 'こっち', 'そっち', 'ここ', 'そこ', 'はい、どうぞ', 'はい、いいですよ',
             'あのー', 'えーと', 'うーんと', 'なるほど', 'わかりました', '了解です']
    # 現場ログ（12-21）で多かった型: 相づち・短い聞き返し・念押し。文そのものは入れず、同じ型の一般的な言い方だけ足す
    calls += ['ん', 'んー', 'うんうん', 'うん、うん', 'えー', 'えっ', 'え?', 'あっ', 'あー', 'おっ', 'へえ', 'ふーん', 'ほら', 'よし',
              'そうね', 'そうだね', 'そうなの', '何?', 'なになに', 'ほんと?', 'わかった?', 'わかってる?', 'いい?', 'ね?', 'でしょ?',
              'はいはいはい', 'あ、はい', 'ええと、ね', 'ちょっとね', 'うふふ', 'あはは', 'ははは']
    out += [(c, 'reply') for c in calls]
    return out


def build_texts(files: dict[str, str], exclude: set | None = None, held: set | None = None,
                max_ja: int = 2500, seed: int = 11) -> dict:
    """アプリの辞書の中身（{パス: 文字列}）から、合成する原稿を決める。音声は扱わない純粋な関数（試験しやすくするため）。
    exclude: 学習に入れてはいけない文（FLEURS の評価文など）。held: 必ず評価側に回す文（Stage 1 で取り置いた介護文）。"""
    exclude, held = exclude or set(), held or set()
    fix = word_fixer('\n'.join(files.get(p, '') for p in APP_FILES['word_fix']))
    rej = hindi_rejecter('\n'.join(files.get(p, '') for p in APP_FILES['hindi_reject']))
    inv, stats = [], {'drop': {}}

    def drop(kind, raw, why):
        stats['drop'][why] = stats['drop'].get(why, 0) + 1
        inv.append({'kind': kind, 'raw': raw, 'use': '', 'why': why})

    sents, seen, ja_side = [], set(), []
    for p in APP_FILES['phrases']:
        for r in parse_tsv(files.get(p, '')):
            if len(r) < 2:
                continue
            j = clean_ja(r[0])
            if j:
                ja_side.append(j)
            raw = fix(r[1])
            sp = speak_pair(raw)
            if sp is None:
                drop('sent', r[1], 'unspeakable')
                continue
            say, label = sp
            if label in seen:
                continue
            seen.add(label)
            if len(label) > MAX_LABEL:
                drop('sent', r[1], 'too_long')
            elif rej(label):
                drop('sent', r[1], 'hindi:' + rej(label))
            elif label in exclude:
                drop('sent', r[1], 'in_eval_text')
            else:
                side = 'eval' if (label in held or h01('care:' + label) < 0.10) else 'train'
                sents.append({'label': label, 'say': say, 'side': side, 'file': os.path.basename(p)})
                inv.append({'kind': 'sent', 'raw': r[1], 'use': side, 'label': label})
    terms, tseen = [], set(seen)
    cols = [(p, 0) for p in APP_FILES['terms_ne_first']] + [(p, 1) for p in APP_FILES['terms_ja_first']]
    for p, col in cols:
        for r in parse_tsv(files.get(p, '')):
            if len(r) <= col:
                continue
            for alt in split_alternatives(fix(r[col])):
                sp = speak_pair(alt)
                if sp is None:
                    drop('term', alt, 'unspeakable')
                    continue
                say, label = sp
                if label in tseen:
                    continue
                tseen.add(label)
                if not (2 <= len(label) <= 40):
                    drop('term', alt, 'length')
                elif rej(label):
                    drop('term', alt, 'hindi:' + rej(label))
                else:
                    terms.append({'label': label, 'say': say, 'file': os.path.basename(p)})
                    inv.append({'kind': 'term', 'raw': alt, 'use': 'train+eval', 'label': label})
    # 日本語（負例の原稿）: 一般的な数字・返事 ＋ アプリの短い返事 ＋ 言い回し集の日本語側（短い文を優先）
    ja = list({t: (t, k) for t, k in reversed(ja_generic())}.values())[::-1]  # 同じ文は最初の 1 つだけ
    have = {t for t, _ in ja}
    for line in '\n'.join(files.get(p, '') for p in APP_FILES['short_replies']).splitlines():
        s = clean_ja(line) if not line.startswith('#') else ''
        if s and s not in have:
            have.add(s)
            ja.append((s, 'reply'))
    rng = random.Random(seed)
    pool = sorted({j for j in ja_side if 2 <= len(j) <= 40} - have)
    rng.shuffle(pool)
    pool.sort(key=lambda s: len(s) > 20)  # 短い文（現場の声かけに近い）を先に
    ja += [(s, 'phrase') for s in pool[:max_ja]]
    stats.update(sent_train=sum(1 for s in sents if s['side'] == 'train'), sent_eval=sum(1 for s in sents if s['side'] == 'eval'),
                 terms=len(terms), ja=len(ja), ja_by_kind={k: sum(1 for _, kk in ja if kk == k) for k in sorted({k for _, k in ja})})
    return {'sents': sents, 'terms': terms, 'ja': ja, 'inventory': inv, 'stats': stats}


def reward_terms(sents: list[dict], min_support: int = 2) -> dict:
    """報酬と評価で数える重要語。textnorm.CARE_TERMS_V2（手で選んだ介護の基本語）のうち、言い回し集の学習側の文に
    min_support 回以上出てくるものだけ（出てこない語は合成音声の文脈が無く、学べない・測れない）。"""
    labels = [s['label'] for s in sents if s['side'] == 'train']
    out, support = {}, {}
    for key, forms in textnorm.CARE_TERMS_V2.items():
        n = sum(1 for lab in labels if textnorm.has_term(lab, forms))
        support[key] = n
        if n >= min_support:
            out[key] = forms
    return {'terms': out, 'support': support}
