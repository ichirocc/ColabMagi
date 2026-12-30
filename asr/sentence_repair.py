"""介護の用語を、文と音の両方を手がかりに直す（asr/sound_repair.py の次の形。アプリに入れる版は Rust で、これは同じ計算の手本）。

いまの直し方は、モデルが出した字の確からしさ（CTC）と読みの近さだけを見る。ここでは手がかりを 3 つ足す。
1. 文字の並びの統計（KenLM、4 文字続き。作り方は asr/ja_context.py）: 用語に置きかえた文と、もとの文の、どちらが出やすいか。
2. まわりの言葉の表（同じ文から作る）: 文のほかの所が、介護の話らしいか。その用語のそばに、よく出る言葉か（白癬なら、足、爪、塗る）。
3. 音をかなで読む小さな部品（Reader。材料は asr/ja_kana.py）: 日本語のモデルの途中の数字（1 フレーム 80 ms に 1024 個）から、音だけを 1 拍ずつ読む。
   どの用語の音がどこにあるかも分かるので、モデルが用語の字に気づいていない所（顔面と書かれた軟便）も候補になる。
候補ごとの手がかりに重み（asr/app_context/sentence_rule.tsv）を掛けて足し、線以上のものを点の高い順に直す。
統計と部品のファイルはモデルにあたるので、公開のリポジトリには置かない（利用者が認めるまで）。
"""
from __future__ import annotations

import math
import os
import re
import unicodedata

import numpy as np

from asr.ja_terms import kata, sound
from asr.sound_repair import THETA, FAR, SMALL, SoundTerms, cuts_katakana, is_kana, lengthened, phonemes, rows, skip, swap

RULE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app_context', 'sentence_rule.tsv')
# 手がかりの名前。重みの並びは numbers() の並びと同じ
NAMES = ('gap', 'dist', 'allow', 'cue', 'everyday', 'letters', 'sentence', 'word', 'read', 'read_per_sound', 'found_by_reader', 'found_by_reader_and_no_gap',
         'same_sound', 'exp(read/2)', 'exp(read/6)', 'exp(gap/6)', 'everyday*exp(read/2)', 'found*exp(read/2)', 'found*exp(read/6)', 'found*dist',
         'sentence>0', 'sentence<-6', 'word>0', 'subject', 'around',
         'same*gap', 'same*sentence', 'same*subject', 'same*around', 'same*everyday', 'everyday*around')
LOWEST = -28.0           # 字の確からしさの差を見る下の限り。これより下は「気づいていない」と同じに扱う
HEARD = -14.0            # 音の部品が用語を見つけたとみなす点
SUBJECTS, AROUND = 1 << 16, 1 << 12      # まわりの言葉の表の大きさ。2 文字の並びは多すぎるので、番号に直して、同じ番号のものはまとめて数える
SURE = 30.0              # まわりの言葉の点の限り
# 音が近くて、意味が反対の用語（健康な側とまひの側、座る・寝る・立つ）
OPPOSITE = {w: [x for x in group if x != w] for group in (('健側', '患側'), ('座位', '臥位', '立位')) for w in group}
AGREED = 0.0             # 音だけの直しも同じ用語にするときの線。ふつうの線（決まりの line）より低い。片方だけが迷う所で、書けていた用語を落とさないため
LEAD = 1.5               # 反対の用語より、これだけ点が高いときだけ直す。逆の側を書くより、直さないほうがよい
# 「更衣」は、動詞・「その」・漢字のすぐあとには来ない（叩く行為、その行為、不潔行為）。来てもよい言葉は SOON
ACTION, BEFORE_ACTION = '更衣', re.compile('([一-龯]|[たるくうすなむぐぶ]|[こそあど]の)$')
SOON = re.compile('([朝昼夕夜晩日前後中回度時分々]|また|もう|よく|早く|はやく|なるべく|しばらく)$')
STOPS = ' 、。?!？！'
MORA = re.compile('[ァ-ヴー][ャュョァィゥェォヮ]?')
# 同じ言葉の別の書き方。用語の音がそこにあっても、聞きまちがいではないので書きかえない
ALSO = {'車椅子': ('車いす', '車イス'), '褥瘡': ('じょく瘡', '褥そう'), 'せん妄': ('譫妄',), '胃ろう': ('胃瘻',), '麻痺': ('マヒ',)}


def compact(text: str) -> str:
    return unicodedata.normalize('NFKC', text).replace(' ', '')


def is_action(before: str, term: str) -> bool:
    """ここにあるのは「更衣」ではなく「行為」だと、すぐ前の字から分かるか。"""
    return term == ACTION and bool(BEFORE_ACTION.search(before)) and not SOON.search(before)


def number(a: str, b: str, size: int) -> int:
    return ((ord(a) << 16 | ord(b)) * 2654435761 & 0xFFFFFFFF) * size >> 32


def pairs(text: str) -> list[int]:
    """文にある 2 文字の並び（くり返しは 1 回）の、介護の話らしさの表での番号。# = 用語のある所で、それにかかる並びは数えない。"""
    return [number(a, b, SUBJECTS) for a, b in {*zip(text, text[1:])} if '#' not in (a, b)]


def signs(text: str) -> list[int]:
    """文にある漢字・カタカナ・数字と、それを含む 2 文字の並びの、用語ごとの表での番号（同じ番号は 1 回）。0 番は、用語ごとの始めの点で、いつも入れる。
    ひらがなだけの並びは、話の中身ではなく話し方（してください、である）を表すので、数えない。"""
    full = [c.isalnum() and not ('ぁ' <= c <= 'ゖ' or c == 'ー') for c in text]
    return sorted({0, *(number('\0', c, AROUND) for c, f in zip(text, full) if f),
                   *(number(a, b, AROUND) for a, b, f, g in zip(text, text[1:], full, full[1:]) if (f or g) and '#' not in (a, b))})


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class Reader:
    """音をかなで読む部品。1 フレームから 2 つ（40 ms ごと）の、拍ごとの確からしさを出す。"""

    def __init__(self, path: str, terms):
        z = np.load(path)
        self.w = {k: z[k] for k in z.files}
        self.units = [str(u) for u in self.w['units']]          # 0 番は「何もない」
        ids = {u: i for i, u in enumerate(self.units)}
        self.moras = [MORA.findall(sound(kata(kana))) for kana in terms]
        self.seqs = [[ids.get(m, ids.get(m[0])) for m in q] for q in self.moras]
        self.n = np.array([2 * len(q) - 1 for q in self.seqs])
        self.tok = np.zeros((len(self.seqs), self.n.max()), int)
        self.jump = np.zeros_like(self.tok, bool)
        for k, q in enumerate(self.seqs):
            self.tok[k, 0:2 * len(q):2] = q
            self.jump[k, 2:2 * len(q):2] = [a != b for a, b in zip(q, q[1:])]

    def read(self, h):
        w = self.w
        a = np.maximum((h.astype(np.float32) - w['mu']) / w['sd'] @ w['aw'].T + w['ab'], 0)
        wide = np.pad(a, ((2, 2), (0, 0)))
        y = a + np.maximum(sum(wide[i:i + len(a)] @ w['cw'][:, :, i].T for i in range(5)) + w['cb'], 0)
        return log_softmax(np.stack([y @ w['ow'][k].T + w['ob'][k] for k in (0, 1)], 1).reshape(-1, len(self.units)))

    def text(self, lp) -> str:
        best = lp.argmax(1)
        return ''.join(self.units[k] for i, k in enumerate(best) if k and (i == 0 or best[i - 1] != k))

    def ends(self, lp):
        """用語ごとに、いちばん良く当てはまる所の（点、始まり、終わり）。時間の単位は 40 ms。"""
        f, w = self.tok.shape
        limit, last, every = (4 * (self.n + 1) + 12)[:, None], self.n - 1, np.arange(f)
        dp, st = np.full((f, w), -1e9), np.zeros((f, w), int)
        best, start, end = np.full(f, -1e9), np.zeros(f, int), np.zeros(f, int)
        for t, row in enumerate(lp - lp.max(1, keepdims=True)):
            a, b = dp.copy(), st.copy()
            up = dp[:, :-1] > a[:, 1:]
            a[:, 1:][up], b[:, 1:][up] = dp[:, :-1][up], st[:, :-1][up]
            up = self.jump[:, 2:] & (dp[:, :-2] > a[:, 2:])
            a[:, 2:][up], b[:, 2:][up] = dp[:, :-2][up], st[:, :-2][up]
            a[t - b >= limit] = -1e9
            dp, st = a + row[self.tok], b
            new = row[self.tok[:, 0]] > dp[:, 0]
            dp[new, 0], st[new, 0] = row[self.tok[new, 0]], t
            up = dp[every, last] > best
            best[up], start[up], end[up] = dp[every, last][up], st[every, last][up], t
        return best, start, end

    def inside(self, lp, term: int, start: int, first: int, last: int) -> float:
        """1 つの用語が start 以降に始まり first〜last に終わるとしたときの、いちばん良い点。"""
        seq = self.seqs[term]
        states = [0] * (2 * len(seq) - 1)
        states[::2] = seq
        dp, best = [-1e9] * len(states), -1e9
        for t in range(max(0, start), min(last + 1, len(lp))):
            row, new = lp[t] - lp[t].max(), []
            for j, u in enumerate(states):
                p = max(dp[j], dp[j - 1]) if j else max(dp[0], 0.0)
                if j > 1 and j % 2 == 0 and u != states[j - 2]:
                    p = max(p, dp[j - 2])
                new.append(p + float(row[u]) if p > -1e8 else -1e9)
            dp = new
            if t >= first:
                best = max(best, dp[-1])
        return best


class SentenceTerms(SoundTerms):
    def __init__(self, vocab, reader: str, statistics: str, rule: str = RULE):
        import kenlm
        super().__init__(vocab)
        table = {k: float(v) for k, v in (r.rstrip('\n').split('\t') for r in open(rule, encoding='utf-8') if r[0] != '#')}
        self.line, self.const, self.weights = table['line'], table['const'], np.array([table[k] for k in NAMES])
        self.reader = Reader(reader, self.kana)
        self.statistics, self.seen = kenlm.Model(statistics), {}
        table, self.near = np.load(os.path.splitext(statistics)[0] + '.npz'), {}
        self.care, words = table['subject'] / 20, table['words'].tolist()                    # 並びの番号ごとの点。around は用語ごと
        self.around = table['around'][[words.index(t[0]) for t in self.terms]] / 20

    def likely(self, s: str) -> float:
        """文字の並びの出やすさ（自然対数）。"""
        if s not in self.seen:
            self.seen[s] = self.statistics.score(' '.join(compact(s))) * math.log(10)
        return self.seen[s]

    def beside(self, k: int, before: str, after: str) -> list[float]:
        """直す所の前と後ろが、介護の話らしいか、その用語のある文らしいか（らしくなければマイナス）。"""
        s = compact(before) + '#' + compact(after)
        if s not in self.near:
            self.near[s] = np.array(pairs(s), int), np.array(signs(s), int)
        i, j = self.near[s]
        return [float(np.clip(x.sum(), -SURE, SURE)) for x in (self.care[i], self.around[k][j])]

    def distance(self, piece: str, term: int) -> float:
        """書かれた字の読みと、用語の読みとの違い（nearest と同じ数え方）。読めない字があれば 1。"""
        snd = self.terms[term][1]
        d = [0.0]
        for y in snd:
            d.append(d[-1] + skip(y))
        state, z = {'': d}, 0
        while z < len(piece):
            n = z + 1
            while n < len(piece) and is_kana(piece[z]) and piece[n] in SMALL:
                n += 1
            options = [phonemes(piece[z:n])] if is_kana(piece[z]) else self.readings.get(piece[z])
            if options is None:
                return 1.0
            new = {}
            for before, d0 in state.items():
                for r in options:
                    last, d = before, d0
                    for x in r:
                        last = lengthened(last, x)
                        m = [d[0] + skip(last)]
                        for j, y in enumerate(snd):
                            m.append(min(d[j] + swap(last, y), d[j + 1] + skip(last), m[j] + skip(y)))
                        d = m
                    new[last] = [min(p, q) for p, q in zip(new[last], d)] if last in new else d
            state, z = new, n
        return min(1.0, min(d[-1] for d in state.values()) / len(snd))

    def places(self, lp, h, written):
        """直す候補: 書かれた文と、[(用語の番号, 始まり, 終わり, 手がかり)]"""
        plain, near = self.candidates(lp, written, lambda t: LOWEST)
        if not plain:
            return plain, []
        frame = [f for p, f in written for _ in self.vocab[p]]
        sounds, whole, out = self.reader.read(h), self.likely(plain.strip()), []

        def add(k, a, z, gap, dist, read, found):
            t = self.terms[k][0]
            piece = plain[a:z]
            out.append((k, a, z, self.numbers(k, plain, a, z, gap, dist, read, found,
                                              self.likely((plain[:a] + t + plain[z:]).strip()) - whole, self.likely(t) - self.likely(piece or ' '))))

        for k, gap, dist, a, z in near:
            if gap >= LOWEST and dist <= FAR and self.terms[k][0] not in plain:
                add(k, a, z, gap, dist, self.reader.inside(sounds, k, 2 * frame[a] - 12, 2 * frame[a] - 3, 2 * frame[z - 1] + 8), False)
        known = {(k, a, z) for k, a, z, _ in out}
        gaps = {}
        for (k, _), gap, s, e in zip(self.forms, *self.align(lp)):
            if gap > gaps.get(k, (-1e9,))[0]:
                gaps[k] = (float(gap), int(s), int(e))
        for k, (read, start, end) in enumerate(zip(*self.reader.ends(sounds))):
            if read <= HEARD or self.terms[k][0] in plain:
                continue
            cut = self.cut(k, plain, frame, start / 2, end / 2, len(h), whole)
            if not cut or (k, *cut) in known or self.spelt(k, plain, *cut):
                continue
            gap, s, e = gaps[k]
            if abs(s - start / 2) >= 5 or abs(e - end / 2) >= 5:             # 字の確からしさが、別の所を指している
                gap = -40.0
            add(k, *cut, gap, self.distance(plain[cut[0]:cut[1]], k), read, True)
        return plain, out

    def cut(self, k, plain, frame, start, end, frames, whole):
        """音の部品が見つけた所（フレーム start〜end）に書かれた字の、切り出し方。文に合い、読みが近く、時間の合うものを選ぶ。"""
        t, best = self.terms[k][0], None
        for a in range(len(plain)):
            if not start - 3 <= frame[a] <= start + 3.5 or plain[a] in STOPS or plain[a] in SMALL:
                continue
            for z in range(a + 1, min(len(plain), a + len(self.reader.moras[k]) + 1) + 1):
                if plain[z - 1] in STOPS or frame[z - 1] > end + 3:
                    break
                if frame[z - 1] < end - 3.5 or z < len(plain) and plain[z] in SMALL:
                    continue
                after = frame[z] if z < len(plain) else frames
                fit = (self.likely((plain[:a] + t + plain[z:]).strip()) - whole - 30 * self.distance(plain[a:z], k)
                       - 4 * abs(frame[a] - start - 1) - 2 * abs(after - end), a, z)
                best = max(best, fit) if best else fit
        return best and best[1:]

    def spelt(self, k, plain, a, z):
        """同じ用語が、別の書き方ですでにそこにあるか。"""
        for form in ALSO.get(self.terms[k][0], ()):
            q = plain.find(form)
            while q >= 0:
                if q < z + 1 and a - 1 < q + len(form):
                    return True
                q = plain.find(form, q + 1)
        return False

    def numbers(self, k, plain, a, z, gap, dist, read, found, sentence, word):
        """手がかりを、NAMES の順に並べる。"""
        term = self.terms[k]
        piece, read, seen = plain[a:z], max(-20.0, read), max(LOWEST, gap)
        sentence, word = np.clip(sentence, -12, 12), np.clip(word, -12, 12)
        cue = plain[z:].startswith(self.cues.get((piece, term[0]), ('\0',)))
        everyday = piece in self.guard or self.fragment(plain, a, z)
        near, wide, same = math.exp(read / 2), math.exp(read / 6), dist <= .03
        subject, around = self.beside(k, plain[:a], plain[z:])
        return [seen, dist, term[3], cue, everyday, len(term[0]), sentence, word, read, read / len(term[1]), found, found and gap < LOWEST, same,
                near, wide, math.exp(seen / 6), everyday * near, found * near, found * wide, found * dist, max(sentence, 0), max(-sentence - 6, 0), max(word, 0),
                subject, around, same * seen, same * sentence, same * subject, same * around, same * everyday, everyday * around]

    def repair(self, lp, h, written, keep=()):
        """lp = CTC の確率、h = モデルの途中の数字、written = [(字の番号, フレーム)]。戻り値 = 直した文、直した所 [(前, 後, 点, 音の部品が見つけたか)]"""
        return self.choose(*self.places(lp, h, written), keep)

    def choose(self, plain, near, keep=()):
        """候補（places の答え）に重みを掛け、線以上のものを、点の高い順に直す。"""
        found, judged = [], [(k, a, z, x, float(self.weights @ np.array(x, float) + self.const)) for k, a, z, x in near]
        for k, a, z, x, score in judged:
            others = OPPOSITE.get(self.terms[k][0], ())
            doubted = any(self.terms[j][0] in others and p < z and a < q and rival > score - LEAD for j, p, q, _, rival in judged)
            line = min(AGREED, self.line) if self.total(k, *x[:2], *x[3:5]) >= THETA else self.line
            if score >= line and not doubted and not cuts_katakana(plain, a, z) and not is_action(plain[:a], self.terms[k][0]):
                found.append((score, k, a, z, (plain[a:z], self.terms[k][0], score, bool(x[NAMES.index('found_by_reader')]))))
        kept = []
        for w in [*keep, *(t[0] for t in self.terms)] if found else ():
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
