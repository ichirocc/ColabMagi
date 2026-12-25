"""同じ音・近い音の別の言葉に書かれた介護の用語（体交→太鼓、整容→静養、誤嚥→ご縁）を、音とモデルの確率の両方が合うときだけ直す。

アプリに入れる版は Rust（asr/app_terms/terms.patch の rtranslator-native/src/sound_repair.rs）。これは録音を調べるための、同じ計算の Python 版。
1. モデルの確率: 用語の書き方を CTC の確率に当てはめ、同じ時間のいちばん確かな書き方との差を出す（0 = モデル自身の書き方）。
2. 音: その時間に書かれた字の読み（kanji_yomi.tsv）と用語の読みとの、音素の違い（用語の音素 1 つあたり）。
差 + 用語ごとの上乗せ − LAMBDA × 音の違い が THETA 以上なら直す。sound_guard.txt の普段の言葉は、上乗せなしで STRONG 以上のときだけ直す。書き換える所が普段の言葉の
切れ端（年賀状の「賀状」）のときも同じ。1 文字だけの所（「整」）と、ひらがなだけの所（「がす」）は、音の違いが ONE までのときだけ直す。
普段の言葉でないもの（「調布材」）が、用語とほぼ同じ音（VERY_NEAR まで）なら SAME を足す。
sound_context.tsv は、すぐ後ろに続く言葉で用語のほうだと分かる組（「正式します」とは言わない）。当てはまれば CUE を足し、普段の言葉でも直す。
"""
from __future__ import annotations

import functools
import math
import os
import re

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app_terms')
THETA, LAMBDA, STRONG, CUE, FAR, ONE, SLACK = -16.0, 20.0, -6.0, 6.0, 0.3, 0.1, 4
SAME, VERY_NEAR, LONGEST = 3.0, 0.08, 6
SMALL = 'ゃゅょぁぃぅぇぉャュョァィゥェォー'
KATAKANA = re.compile('[ァ-ヺー]+')
MORA = {'シ': 'Si', 'ジ': 'Ji', 'ヂ': 'Ji', 'チ': 'Ci', 'ツ': 'cu', 'ヅ': 'zu', 'フ': 'fu', 'ヤ': 'ya', 'ユ': 'yu', 'ヨ': 'yo', 'ワ': 'wa', 'ヲ': 'o',
        'ン': 'N', 'ッ': 'Q', 'ー': 'H', 'ヴ': 'bu'}
for _row, _c in (('カキクケコ', 'k'), ('ガギグゲゴ', 'g'), ('サシスセソ', 's'), ('ザジズゼゾ', 'z'), ('タチツテト', 't'), ('ダヂヅデド', 'd'), ('ナニヌネノ', 'n'),
                 ('ハヒフヘホ', 'h'), ('バビブベボ', 'b'), ('パピプペポ', 'p'), ('マミムメモ', 'm'), ('ラリルレロ', 'r'), ('アイウエオ', '')):
    for _k, _v in zip(_row, 'aiueo'):
        MORA.setdefault(_k, _c + _v)
NEAR = {frozenset(x) for x in 'kg sz td hb hp bp mn nN mN rd rn SJ CJ sS zJ cz tC SC cs ct kt pk gd bd fh dz iu ei ou Sh bm gN kh gr ny'.split()}


def is_kana(c):
    return 'ぁ' <= c <= 'ゖ' or 'ァ' <= c <= 'ー'


@functools.lru_cache(None)
def cuts_katakana(plain, a, z):
    """a〜z の始まりか終わりが、片仮名の続きの途中にあるか（サツマイモ の マイ）。片仮名の言葉は、途中だけを用語に直さない。"""
    return any(0 < b < len(plain) and KATAKANA.fullmatch(plain[b - 1:b + 1]) for b in (a, z))


def phonemes(kana):
    o = []
    for c in kana:
        c = chr(ord(c) + 0x60) if 'ぁ' <= c <= 'ゖ' else c
        v = {'ャ': 'a', 'ァ': 'a', 'ュ': 'u', 'ゥ': 'u', 'ョ': 'o', 'ォ': 'o', 'ィ': 'i', 'ェ': 'e'}.get(c)
        if v:
            if len(o) > 1 and o[-1] in 'iueo':
                o.pop()
                if c in 'ャュョ' and o[-1] in 'kgnhbpmr':
                    o.append('y')
            o.append(v)
        else:
            o += MORA.get(c, '')
    return tuple(o)


def lengthened(before, x):
    """前の母音を伸ばすだけの母音（オウ、エイ、同じ母音）は、長い音の印にそろえる。"""
    return 'H' if x in 'aiueo' and (x == before or before + x in ('ou', 'ei')) else x


def joined(p):
    out = []
    for x in p:
        out.append(lengthened(out[-1] if out else '', x))
    return tuple(out)


def swap(a, b):
    return 0.0 if a == b else 0.5 if frozenset((a, b)) in NEAR else 1.0


def skip(a):
    return 0.4 if a in 'HQy' else 0.8 if a == 'N' else 1.0


def rows(name):
    return [r.split('\t') for r in open(os.path.join(HERE, name), encoding='utf-8').read().split('\n') if r and r[0] != '#']


def one_reading() -> list[list[str]]:
    """用語の表から、1 つ目の読みで、短くない用語だけ（音だけの直しが使う表）。比べるとき用"""
    seen = set()
    return [r for r in rows('sound_terms.tsv') if len(joined(phonemes(r[1]))) >= SHORT and not (r[0] in seen or seen.add(r[0]))]


SHORT = 4       # 音がこれより少ない用語（座位、臥位）は、似た普通の言葉が多すぎるので、音だけの直しには使わない


class SoundTerms:
    def __init__(self, vocab, terms=None, guard=None, cues=None):
        self.vocab = vocab
        ids = {}
        for i, v in enumerate(vocab):
            if v and v[0] != '<':
                ids.setdefault(v, i)
        longest = max(map(len, ids))

        def cut(s):
            out = []
            while s:
                k = next((k for k in range(min(longest, len(s)), 0, -1) if s[:k] in ids), None)
                if k is None:
                    return None
                out.append(ids[s[:k]])
                s = s[k:]
            return out

        self.readings = {r[0]: [phonemes(x) for x in r[1].split(' ')] for r in rows('kanji_yomi.tsv')}
        self.guard = {r[0] for r in (guard or rows('sound_guard.txt'))}
        self.cues = {(x, r[1]): tuple(r[2].split('|')) for r in (cues or rows('sound_context.tsv')) for x in r[0].split('|')}
        self.terms, self.forms, self.kana, self.later = [], [], [], []      # later = 文と音で選ぶ仕組みだけが使う行（2 つ目の読み、短い用語）
        for word, kana, spell, allow in terms or rows('sound_terms.tsv'):           # 読みが 2 つある用語（喘鳴 = ゼンメイ、ゼイメイ）は、2 行ある
            seqs = [(s, q) for s, q in ((s, cut(s)) for s in (spell or word).split('|')) if q]
            snd = joined(phonemes(kana))
            if seqs:
                self.forms += [(len(self.terms), q) for _, q in seqs]
                self.later.append(len(snd) < SHORT or any(t[0] == word for t in self.terms))
                self.terms.append((word, snd, len(kana), float(allow or 0), tuple(s for s, _ in seqs)))
                self.kana.append(kana)
        self.n = np.array([2 * len(q) - 1 for _, q in self.forms])
        self.tok = np.full((len(self.forms), self.n.max()), len(vocab))        # 偶数番目 = 字、奇数番目 = 字の間の空き
        self.jump = np.zeros_like(self.tok, bool)                               # 空きを飛ばして次の字へ進めるか（同じ字が続くときは進めない）
        for k, (_, q) in enumerate(self.forms):
            self.tok[k, 0:2 * len(q):2] = q
            self.jump[k, 2:2 * len(q):2] = [a != b for a, b in zip(q, q[1:])]

    def align(self, lp):
        """用語の書き方ごとに、いちばん良い当てはめの（差、始まり、終わり）。差は 0 以下なので、始まりはいつでも新しく取り直してよい。"""
        f, w = self.tok.shape
        lim = (3 * (self.n + 1) + 10)[:, None]
        dp, st = np.full((f, w), -np.inf), np.zeros((f, w), int)
        gap, s, e = np.full(f, -np.inf), np.zeros(f, int), np.zeros(f, int)
        last, idx = self.n - 1, np.arange(f)
        for t, row in enumerate(lp):
            add = row[self.tok] - row.max()
            a, b = dp.copy(), st.copy()
            up = dp[:, :-1] > a[:, 1:]
            a[:, 1:][up], b[:, 1:][up] = dp[:, :-1][up], st[:, :-1][up]
            up = self.jump[:, 2:] & (dp[:, :-2] > a[:, 2:])
            a[:, 2:][up], b[:, 2:][up] = dp[:, :-2][up], st[:, :-2][up]
            a[t - b >= lim] = -np.inf
            dp, st = a + add, b
            dp[:, 0], st[:, 0] = add[:, 0], t
            end = dp[idx, last]
            up = end > gap
            gap[up], s[up], e[up] = end[up], st[idx, last][up], t
        return gap, s, e

    def nearest(self, text, term, s, e):
        """s〜e に書かれた字のうち、用語に音がいちばん近い並び（音の違い、始まり、終わり）。"""
        word, snd, kana, _, forms = term
        at = lambda i: s - SLACK <= text[i][1] <= e + SLACK
        plain = ''.join(c for c, _ in text)
        for f in forms:                         # 書き方のどれかが、そのまま書かれている
            f = f.replace('▁', ' ')
            a = plain.find(f)
            while a >= 0:
                if at(a) and at(a + len(f) - 1):
                    return 0.0, a, a + len(f)
                a = plain.find(f, a + 1)
        top = None
        for a in range(len(text)):
            if not at(a) or text[a][0] in SMALL:
                continue
            d = [0.0]
            for y in snd:
                d.append(d[-1] + skip(y))
            state, z, hira, other = {'': d}, a, False, False
            while z < len(text) and z <= a + kana and at(z):
                c, n = text[z][0], z + 1
                while n < len(text) and is_kana(c) and text[n][0] in SMALL:
                    n += 1
                if is_kana(c):
                    opts = [phonemes(''.join(x for x, _ in text[z:n]))]
                elif c in self.readings:
                    opts = self.readings[c]
                else:
                    break
                new = {}
                for last0, d0 in state.items():
                    for r in opts:
                        last, d = last0, d0
                        for x in r:
                            last = lengthened(last, x)
                            m = [d[0] + skip(last)]
                            for j, y in enumerate(snd):
                                m.append(min(d[j] + swap(last, y), d[j + 1] + skip(last), m[j] + skip(y)))
                            d = m
                        new[last] = [min(p, q) for p, q in zip(new[last], d)] if last in new else d
                state = new
                hira, other, z = hira or 'ぁ' <= c <= 'ゖ', other or not 'ぁ' <= c <= 'ゖ', n
                if min(map(min, state.values())) / len(snd) > FAR:
                    break
                if hira and other and ''.join(x for x, _ in text[a:z]) not in forms:      # 「が上」「井を」のような、2 つの言葉の切れ端
                    continue
                key = (round(min(d[-1] for d in state.values()) / len(snd), 5), abs(text[a][1] - s) + abs(text[z - 1][1] - e))
                if key[0] <= (ONE if z == a + 1 or not other else FAR) and (top is None or key < top[0]):
                    top = (key, a, z)
        return top and (top[0][0], top[1], top[2])

    def fragment(self, plain, a, z):
        """普段の言葉が、a〜z の始まりか終わりをまたいでいるか。"""
        return any(plain[i:j] in self.guard for b in (a, z) for i in range(max(0, b - LONGEST + 1), b) for j in range(b + 1, min(len(plain), i + LONGEST) + 1))

    def candidates(self, lp, written, floor):
        """用語になるかもしれない所: 書かれた文と、[(用語の番号, 確率の差, 音の違い, 始まり, 終わり)]。floor(用語) = 見る確率の差の下の限り。"""
        text = [(' ' if c == '▁' else c, f) for p, f in written for c in self.vocab[p]]
        plain, out = ''.join(c for c, _ in text), []
        for (k, _), gap, s, e in zip(self.forms, *self.align(lp)) if text else ():
            if gap >= floor(self.terms[k]) and self.terms[k][0] not in plain:
                near = self.nearest(text, self.terms[k], s, e)
                if near:
                    out.append((k, float(gap), *near))
        return plain, out

    def total(self, k, gap, d, cued, everyday) -> float:
        """音だけの直しでの点。THETA 以上なら直す。"""
        score = gap - LAMBDA * d
        if self.later[k] or score < STRONG and everyday and not cued:
            return -math.inf
        return score + self.terms[k][3] + CUE * cued + SAME * (d <= VERY_NEAR and not everyday)

    def repair(self, lp, written, keep=(), theta=THETA):
        """written = [(字の番号, フレーム)]。戻り値 = 直した文、直した所 [(前, 後, 確率の差, 音の違い)]"""
        plain, near = self.candidates(lp, written, lambda t: theta - t[3] - CUE - SAME)
        found = []
        for k, gap, d, a, z in near:
            term = self.terms[k]
            cued = plain[z:].startswith(self.cues.get((plain[a:z], term[0]), ('\0',)))
            total = self.total(k, gap, d, cued, plain[a:z] in self.guard or self.fragment(plain, a, z))
            if total >= theta and not cuts_katakana(plain, a, z):
                found.append((total, k, a, z, (plain[a:z], term[0], gap, d)))
        kept = []
        for w in [*keep, *(t[0] for t in self.terms)]:
            i = plain.find(w) if len(w) > 1 else -1
            while i >= 0:
                kept.append((i, i + len(w), w))
                i = plain.find(w, i + 1)
        done = []
        for _, _, a, z, fix in sorted(found, key=lambda x: (-x[0], x[1])):
            if any(a < q and p < z and w not in fix[1] for p, q, w in kept) or any((a < q and p < z) or f[1] == fix[1] for p, q, f in done):
                continue
            done.append((a, z, fix))
        for a, z, fix in sorted(done, reverse=True):
            plain = plain[:a] + fix[1] + plain[z:]
        return plain.strip(), [f for _, _, f in sorted(done)]
