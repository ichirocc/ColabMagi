"""真ん中のマイク（日本語とネパール語を聞き分ける使い方）で、声がどちらの言葉とされるかを、アプリの実行部のまま測る。

今のアプリは、内蔵の Whisper が 1 つの音を日本語とネパール語の 2 通りに書いて点数で言葉を決め、ネパール語と決まったときだけ、ネパール語のモデルが聞き直す。
設定 parakeetFirstDual がオンなら、その前に日本語の Parakeet が聞き、確かな日本語ならそれで決める。
ネパール語の新しいモデルは、日本語の声と雑音には何も書かないように学習してある。そこで、Whisper より先に聞かせ、書いたらネパール語とする決め方と比べる。
日本語の Parakeet は、ネパール語の声にも日本語の文を書くことがある。点数はほとんどが -0.16 より下なので、そこに届かなければネパール語のモデルにも聞く。

  python -m asr.lang_app prep --shard 0/12 --out d --rl 場所 --ev 場所      試験の音。--rl = Stage 3 用データ（非公開）、--ev = asr/ja_compare.py が作る日本語の音声。
         --ends = 声の前後に、アプリの切り出しと同じような静かな間を付ける（アプリは、声の前を 1.5 秒まで残し、声が 1.3 秒とぎれたら切る）
         --real = asr/ne_real.py が作る公開の本物の声（ふだんの会話と、1 つだけ言った数も足す）。--only "talk number" = その組だけを測る
  python -m asr.lang_app pieces tokenizer.json pieces.bin                    Whisper の語彙の切れ端を、実行ファイルが読む形に直す
  （実行ファイル asr/app_lang/lang_clips.rs が、3 つのモデルの答えを d/raw.tsv に書く）
  python -m asr.lang_app score --data d --raw d/raw.tsv --tokenizer tokenizer.json --app アプリの場所 --out s0.json
  python -m asr.lang_app report s*.json --out lang_app.json

文はどこにも出さない。書き出すのは、点数・長さ・誤りの数だけ。
アプリと違う所: 録音の区切り（VAD）を通さず、名前と用語の強調も使わない。区切りが数えた「声のあった回数」の代わりに、大きさから見た声の長さを使う。
日本語の行に名前があるときにネパール語の側が厳しくなる決まりは、介護の用語の分だけを写した（今のアプリの数字が、わずかに良く出る向き）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import unicodedata
import zlib

import numpy as np

from asr import ne_numbers, textnorm, whisper_app

SR = 16000
NE_SETS = {'fleurs': '読み上げ（本物の声）', 'nefrag': '読み上げの 1〜4 秒の切れ端（本物の声）', 'neloud': '読み上げ + 人の声や生活音 5 dB（本物の声）', 'talk': 'ふだんの会話（本物の声）', 'number': '数を 1 つだけ（本物の声）', 'care': '介護の文（合成の声）', 'short': '短い言葉（合成の声）'}
JA_SETS = {'ja_conv': '会話（本物の声）', 'ja_short': '2 秒以下の短い返事（本物の声）', 'ja_read': '読み上げ', 'foreign': '読み上げの切れ端と全文', 'ja_quiet': '小さい声の会話',
           'ja_home0': '会話 + 大きな生活音', 'ja_cafe0': '会話 + 大きな人の声'}
NO_SETS = {'silence': '無音・作った雑音', 'noise': '本物の環境音', 'ja_noise': '本物の環境音・人の声のざわめき・音楽'}
SHARE = {'short': 3, 'care': 2, 'foreign': 2, 'silence': 4, 'number': 3}       # 多い組は、番号で選んで何分の 1 かにする


def prep(shard: str, out: str, rl: str, ev: str, ends: bool = False, real: str = '', only: str = ''):
    import random
    import soundfile as sf
    from asr.ja_compare import fit, mix
    from asr.ne_input import room
    k, n = map(int, shard.split('/'))
    whisper_app.prep(shard, out, rl)
    rng, pick, rows = np.random.default_rng(100 + k), random.Random(100 + k), []
    loud = [f"{ev}/{e['wav']}" for e in map(json.loads, open(ev + '/list.jsonl', encoding='utf-8')) if e['set'] == 'noise' and '/noise_music' not in e['wav']]
    for r in json.load(open(out + '/list.json', encoding='utf-8')):
        if len(r['files']) > 1 or r.get('side') == 'explore' or zlib.crc32(r['id'].encode()) % SHARE.get(r['set'], 1):
            continue          # 29 秒を超える録音は、アプリでも 2 つに分かれる
        rows.append(r)
        if r['set'] == 'fleurs':
            x = np.fromfile(r['files'][0], '<f4')
            m = int(SR * rng.uniform(1, 4))
            cut = max((x[a:a + m] for a in rng.integers(0, max(1, len(x) - m), 5)), key=lambda y: float(np.mean(y ** 2)))      # 声の無い所を避ける
            f = f"{out}/nefrag_{r['id']}.f32"
            cut.tofile(f)
            rows.append({'files': [f], 'id': r['id'], 'set': 'nefrag', 'ref': None, 'dur': round(len(cut) / SR, 3)})
            if zlib.crc32(r['id'].encode()) % 2:
                f = f"{out}/neloud_{r['id']}.f32"
                mix(x, fit(sf.read(pick.choice(loud), dtype='float32')[0], len(x), pick), 5).astype('<f4').tofile(f)
                rows.append({**r, 'files': [f], 'set': 'neloud'})
    kinds = {s[3:] for s in (*JA_SETS, *NO_SETS) if s.startswith('ja_')}
    for j, line in enumerate(x for x in open(ev + '/list.jsonl', encoding='utf-8') if json.loads(x)['set'] in kinds):
        if j % n == k:
            e = json.loads(line)
            x, f = sf.read(f"{ev}/{e['wav']}", dtype='float32')[0], f"{out}/ja_{e['set']}_{j}.f32"
            np.asarray(x, '<f4').tofile(f)
            rows.append({'files': [f], 'id': str(j), 'set': 'ja_' + e['set'], 'ref': None, 'dur': e['dur']})
    for i, r in enumerate(json.load(open(real + '/list.json', encoding='utf-8')) if real else ()):
        if i % n == k and r['kind'] in ('talk', 'number') and r['dur'] < 27 and not zlib.crc32(str(i).encode()) % SHARE.get(r['kind'], 1):
            f = f"{out}/{r['kind']}_{i}.f32"
            (np.fromfile(f"{real}/{r['file']}", '<i2').astype('<f4') / 32768).tofile(f)
            rows.append({'files': [f], 'id': str(i), 'set': r['kind'], 'ref': textnorm.normalize(r['ref']), 'dur': r['dur']})
    rows = [r for r in rows if not only or r['set'] in only.split()]
    for r in rows if ends else ():
        if r['set'] not in (*NO_SETS, 'neloud', 'ja_home0', 'ja_cafe0'):      # 大きな雑音を足した組は、静かな間があるはずがないので、そのまま
            y = room(np.fromfile(r['files'][0], '<f4'), zlib.crc32(r['id'].encode()))
            y.astype('<f4').tofile(r['files'][0])
            r['dur'] = round(len(y) / SR, 3)
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    open(out + '/list.txt', 'w').write('\n'.join(r['files'][0] for r in rows) + '\n')
    print({s: sum(r['set'] == s for r in rows) for s in (*NE_SETS, *JA_SETS, *NO_SETS)})


def pieces(tokenizer: str, out: str):
    tok = whisper_app.Detokenizer(tokenizer)
    with open(out, 'wb') as f:
        for i in range(max(tok.piece) + 1):
            b = bytes(tok.byte[c] for c in tok.piece.get(i, ''))
            f.write(bytes([len(b)]) + b)


def java_text(src: str, start: str) -> str:
    """Java のソースの、start から後ろに並ぶ文字列をつないで返す（決まりの中身を写さず、アプリから読むため）。"""
    s, out = src[src.index(start) + len(start):], ''
    k = 0
    while s[k] not in ',;)}':
        if s.startswith('//', k):
            k = s.index('\n', k)
        elif s[k] == '"':
            j = k + 1
            while s[j] != '"':
                j += 2 if s[j] == '\\' else 1
            out, k = out + s[k + 1:j], j
        k += 1
    return out.replace('\\\\', '\\')


class Rules:
    """Recognizer.java の、2 言語の行から言葉を決める決まり（1 行目 = 日本語、2 行目 = ネパール語）。"""

    def __init__(self, app: str):
        voice = app + '/app/src/main/java/nie/translator/rtranslator/voice_translation/neural_networks/voice/'
        res = app + '/app/src/main/resources/jane/'
        src = open(voice + 'Recognizer.java', encoding='utf-8').read()
        self.tail = re.compile(java_text(src, 'SUBTITLE_TAIL = java.util.regex.Pattern.compile('))
        self.tag_only = re.compile(java_text(src, 'SOUND_TAG_ONLY = java.util.regex.Pattern.compile('), re.I)
        arb = open(voice + 'AsrArbiter.java', encoding='utf-8').read()
        self.care = re.findall(r'"([^"]+)"', arb[arb.index('CARE_WORDS = {'):].split('}')[0])
        lines = lambda f: [x.strip() for x in open(res + f, encoding='utf-8') if x.strip() and x[0] != '#']  # noqa: E731
        self.replies = set(lines('short_replies.txt'))
        self.made_up = [re.compile(x.replace(r'\p{IsHan}', '[\u4e00-\u9fff々]').replace(r'\p{IsKatakana}', '[\u30a0-\u30ff]')) for x in lines('whisper_made_up.txt')]
        # 数字は、読んだソースと合っているかを確かめてから使う
        for name, v, f in (('NE_MIN_LEAD', '0.1', src), ('NE_MIN_LEAD_OVER_JA', '0.4', src), ('NE_MIN_SCORE_OVER_JA', '-1.2', src), ('NO_SPEECH_THRESHOLD', '0.6', src),
                           ('LOGPROB_THRESHOLD', '-1.0', src), ('FIRST_DUAL_MIN_SCORE', '-0.3', open(voice + 'ParakeetJa.java', encoding='utf-8').read()),
                           *((a, b, open(voice + 'PhraseSplit.java', encoding='utf-8').read()) for a, b in (
                               ('NOISE_MAX_CHARS', '4'), ('NOISE_MAX_SCORE', '-0.8'), ('REPLY_MIN_SCORE', '-1.6'), ('DUAL_NOISE_MAX_MILLIS', '2500'),
                               ('DUAL_NOISE_MAX_SCORE', '-1.2'), ('NE_RETRANSCRIBE_MIN_SCORE', '-1.2'), ('DUAL_EMPTY_MAX_SPEECH_READS', '7')))):
            if not re.search(rf'\b{name} = {re.escape(v)};', f):
                raise SystemExit(f'アプリの {name} が {v} ではありません（決まりが変わっています）')

    def clean(self, t: str) -> str:
        t = re.sub(r'<\|[^>]*\|>\s*', '', t).strip().replace('...', '')
        if any(p.search(t) for p in self.made_up) or re.search('[♪♫♬🎵🎶]', t) or self.tag_only.match(t):
            return ''
        return self.tail.sub('', t).strip()

    def noise(self, t: str, s: float) -> bool:
        raw = t.strip()
        if re.match(r'[\[(（【♪♫]|<\|', raw):
            raw = re.sub(r'[\[(（【][^\])）】]*[\])）】]|<\|[^|]*\|>|[♪♫]', '', raw).strip()
            if not raw or t.strip()[0] in '♪♫<':
                return True
        if raw and not any(c.isalnum() for c in raw):
            return True
        raw = re.sub(r'[\s。、．，.,!?！？]', '', raw)
        return 0 < len(raw) <= 4 and s < -0.8 and not (raw in self.replies and s >= -1.6)

    def japanese(self, t: str) -> bool:
        return any(unicodedata.name(c, '').startswith(('CJK', 'HIRAGANA', 'KATAKANA', 'IDEOGRAPHIC')) for c in t)

    def row_ja(self, t: str, s: float) -> str:
        if not t or self.noise(t, s) or (re.match(r'^\s*(?:「[^「」]*」[\s、。,.!?！？]*)+$', t) and s < -1.0):
            return ''
        letters = [c for c in t if c.isalpha()]
        if s < -1.0 and sum(c.isalnum() for c in t) <= 2:
            return ''
        ok = ('CJK', 'HIRAGANA', 'KATAKANA', 'IDEOGRAPHIC', 'LATIN', 'FULLWIDTH LATIN', 'HALFWIDTH KATAKANA')
        return '' if any(not unicodedata.name(c, '').startswith(ok) for c in letters) else t

    def language(self, sec: float, ja: tuple, ne: tuple) -> tuple[str, str]:
        """内蔵の Whisper の 2 行（文, 点数, 無音らしさ）から: 'ja'、'ne'（ネパール語のモデルが聞き直す）、''（何も使わない）。
        2 つ目は、ネパール語ではないと先に分かっているとき（ネパール語の行を捨てる）の答え。"""
        (t1, s1, n1), (t2, s2, n2) = ja, ne
        q1, q2 = n1 > 0.6 and s1 < -1.0, n2 > 0.6 and s2 < -1.0
        t1, t2 = '' if q1 else self.row_ja(t1, s1), '' if q2 else t2
        if t2 and not t1 and s1 >= s2:
            t2 = ''
        wins = s2 > s1
        if sec <= 2.5 and s1 < -1.2 and s2 < -1.2:
            return '', ''
        alone = 'ja' if t1 else ''
        if wins and s2 < -1.2:
            wins, t2 = False, ''
        if wins and t1 and (s2 - s1 < (0.4 if any(w in t1 for w in self.care) else 0.1)):
            wins, t2 = False, ''
        if wins and not (q1 and q2):
            return 'ne', alone
        return 'ja' if t1 and (not t2 or s1 >= s2) else 'ne_base' if t2 else '', alone


def voiced(x: np.ndarray) -> float:
    """声らしい大きさのある長さ（秒）。"""
    f = np.sqrt(np.mean(x[:len(x) // 320 * 320].reshape(-1, 320) ** 2, axis=1) + 1e-12)
    return round(float(np.sum(f > max(0.1 * f.max(), 0.002))) * 0.02, 2) if len(f) else 0.0


def score(data: str, raw: str, tokenizer: str, app: str, out: str):
    tok, rules = whisper_app.Detokenizer(tokenizer), Rules(app)
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))}
    todo = json.load(open(data + '/list.json', encoding='utf-8'))
    done = [r for r in todo if len(got.get(r['files'][0], ())) == 18]
    print(f'{len(todo)} 本のうち {len(done)} 本を測りました')
    res = []
    for r in done:
        x = got[r['files'][0]]
        rows = [('' if h == '1' else rules.clean(tok([int(t) for t in ids.split(',') if t])), float(s) / max(1, int(c)), float(q)) for ids, s, c, q, h in (x[8:13], x[13:18])]
        t, s = x[1].strip(), float(x[2])
        hyp = textnorm.normalize(x[4])
        d, n = textnorm.cer_counts(ne_numbers.shown(r['ref']), ne_numbers.shown(hyp)) if r['ref'] else (0, 0)
        res.append({'set': r['set'], 'id': r['id'], 'dur': r['dur'], 'voiced': voiced(np.fromfile(r['files'][0], '<f4')),
                    'ja_sure': bool(t) and s >= -0.3 and rules.japanese(t) and not rules.noise(t, s), 'ja_chars': len(t), 'ja_score': s,
                    'ne_chars': len(hyp), 'ne_score': float(x[5]), 'd': d, 'n': n, 'exact': int(bool(r['ref']) and hyp == r['ref']),
                    **dict(zip(('whisper', 'whisper_ja'), rules.language(r['dur'], *rows))),
                    'rows': [[int(bool(a[0])), round(a[1], 3), round(a[2], 3)] for a in rows],
                    'ms': [int(x[3]), int(x[6]), int(x[7])]})
    json.dump(res, open(out, 'w'))


SURE = -0.3      # アプリの決まり（ParakeetJa.sure）: 日本語のモデルの点数がこれ以上なら、日本語で確か


def decide(r: dict, rule: str) -> tuple[str, int]:
    """決め方 rule での (言葉, かかる時間 ms)。J(-0.16) = 日本語のモデルの点数が -0.16 に届かなければ、ネパール語のモデルにも聞く。
    N(-0.5) = ネパール語のモデルの点数が -0.5 に届かなければ、その場ではネパール語と決めない（Whisper もネパール語と言えば、その文を使う）。
    S(-0.06,0.25) = 短い声（SHORT 秒まで）では、確かな日本語でも、-0.06 に届かなければネパール語のモデルにも聞き、その点数が日本語より 0.25 低い所までならネパール語とする。
    W? = 2 つのモデルがどちらも何も書かなければ、そこで終わる。"""
    ja, ne, w = r['ms']
    first = [x for x in rule.split('+') if x[0] not in 'WS']          # Whisper より先に聞くモデルの順
    short = re.search(r'S\(([-\d.]+),([-\d.]+)\)', rule)
    line = {x[0]: float(x[2:-1]) for x in first if '(' in x}
    asks = any(x[0] == 'N' for x in first)
    ms = 0
    for x in first:
        ms += ja if x[0] == 'J' else ne
        if x[0] == 'J' and r['ja_sure'] and r['ja_score'] >= line.get('J', SURE):
            if short and r['voiced'] <= SHORT and r['ja_score'] < float(short[1]):
                ms += ne
                if r['ne_chars'] and r['ne_score'] >= r['ja_score'] - float(short[2]):
                    return 'ne', ms
            return 'ja', ms
        if x[0] == 'N' and r['ne_chars'] and r['ne_score'] >= line.get('N', -99):
            return 'ne', ms
    if first and first[0][0] == 'J' and r['ja_sure']:                 # ネパール語のモデルは何も書かなかったか、不確か: 今までどおり日本語
        return 'ja', ms
    if 'W' not in rule:
        return 'ja' if r['ja_chars'] else '', ms
    if any(x[0] == 'J' for x in first) and not r['ja_chars'] and r['voiced'] <= 0.84:    # PhraseSplit.emptyShortInDual（声が約 0.12 秒 × 7 回以下）
        return '', ms
    if 'W?' in rule and not r['ja_chars'] and not r['ne_chars']:
        return '', ms
    ms += w
    lang = r['whisper_ja'] if asks and not r['ne_chars'] else r['whisper']     # 先に聞いて何も書かなければ、ネパール語ではない
    if lang == 'ne':
        return 'ne' if r['ne_chars'] else '', ms + (0 if asks else ne)
    return lang, ms + (ja if lang == 'ja' and not any(x[0] == 'J' for x in first) else 0)


LINE = -0.16     # half() = 0 の音声で選んだ線。1 の音声で確かめる
SHORT, SURER, BEHIND = 1.2, -0.06, 0.25       # 短い返事や数。日本語のモデルは、短いネパール語の 6 本に 1 本を、日本語の短い言葉として、かなり確かに書く。これも half() = 0 で選んだ
TAKE = -0.5      # これより低い点数の、ネパール語のモデルの文は、4〜6 割の字が違う。本物の録音（日本語の声）でも 1 本、-0.61 の文が出た
RULES = {'W': '今のアプリ（初めの設定。Whisper が決める）', 'J+W': '今のアプリ（日本語を先に聞く設定）',
         'J+N+W': '日本語 → 確かでなければネパール語のモデル → Whisper', f'J({LINE})+N+W': f'同じ順で、日本語が {LINE} に届かなければネパール語のモデルにも聞く',
         f'J({LINE})+N+W?': 'さらに、どちらも何も書かなければ、そこで終わる',
         f'J({LINE})+N({TAKE})+W?': f'さらに、ネパール語の文の点数が {TAKE} に届かなければ、その場では決めない（いまのアプリ、magi.439）',
         f'J({LINE})+S({SURER},{BEHIND})+N({TAKE})+W?': f'さらに、声が {SHORT} 秒までなら、日本語が {SURER} に届かないときもネパール語のモデルに聞く（アプリに渡す変更）', f'J({LINE})+N': 'その順で、Whisper は使わない', 'N+J+W': 'ネパール語のモデル → 日本語 → Whisper', 'N+W': 'ネパール語のモデル → Whisper'}


def half(r: dict) -> int:
    return hashlib.md5(f"{r['set']}|{r['id']}".encode()).digest()[0] & 1


def report(files: list[str], out: str):
    rows = sorted((r for f in files for r in json.load(open(f))), key=lambda r: (r['set'], r['id']))
    by = {s: [r for r in rows if r['set'] == s] for s in (*NE_SETS, *JA_SETS, *NO_SETS)}
    pct = lambda a, b: f'{100 * a / max(1, b):5.1f}%'  # noqa: E731
    for title, sets in (('ネパール語の声', NE_SETS), ('日本語の声', JA_SETS), ('声の無い音', NO_SETS)):
        print(f'\n######## {title} ########')
        for s, name in sets.items():
            rs = by[s]
            if not rs:
                print(f'{name}: 測れていません')
                continue
            print(f'\n{name}: {len(rs)} 本、長さの中央 {statistics.median(r["dur"] for r in rs):.1f} 秒')
            for rule, what in RULES.items():
                a = [decide(r, rule) for r in rs]
                c = {k: sum(x[0] == k for x in a) for k in ('ne', 'ja', 'ne_base', '')}
                line = f'  ネパール語 {pct(c["ne"] + c["ne_base"], len(rs))}  日本語 {pct(c["ja"], len(rs))}  なし {pct(c[""], len(rs))}  時間の中央 {statistics.median(x[1] for x in a):5.0f} ms'
                n = sum(r['n'] for r in rs)
                if n:      # ネパール語とされなかった声は、全部の文字が誤り
                    line += f'  文字の誤り {pct(sum(r["d"] if x[0] == "ne" else r["n"] for r, x in zip(rs, a)), n)}'
                print(line, ' ', what)
            both = sum(r['ja_sure'] and r['ne_chars'] > 0 for r in rs)
            print(f'  日本語のモデルが確かとした {pct(sum(r["ja_sure"] for r in rs), len(rs))}、ネパール語のモデルが書いた {pct(sum(r["ne_chars"] > 0 for r in rs), len(rs))}、両方 {both} 本')
    for what, rule, lines in (('日本語のモデルを確かとする線を変えると（日本語 → 届かなければネパール語のモデル → Whisper）', 'J({})+N+W', (SURE, -0.25, -0.2, -0.18, LINE, -0.14, -0.12, -0.1, -0.05, 9.0)),
                              ('短い声で、日本語を確かとする線を変えると', f'J({LINE})+S({{}},{BEHIND})+N({TAKE})+W?', (LINE, -0.1, -0.08, -0.07, SURER, -0.05, -0.04, -0.02, 0.0)),
                              ('ネパール語のモデルの文を、その場で受け取る線を変えると（いまのアプリの順）', f'J({LINE})+N({{}})+W?', (-9.0, -0.6, TAKE, -0.45, -0.4, -0.35, -0.3, -0.25, -0.2))):
        print(f'\n######## {what}########')
        for h, name in ((0, '線を選ぶ半分'), (1, '確かめる半分')):
            print(name)
            for line in lines:
                c = {s: [decide(r, rule.format(line))[0] == 'ne' for r in by[s] if half(r) == h] for s in (*NE_SETS, *JA_SETS, *NO_SETS)}
                print(f'  {line:5.2f}: ネパール語とされたのは、' + '、'.join(f'{s} {100 * sum(v) / max(1, len(v)):.1f}%' for s, v in c.items()))
    json.dump(rows, open(out, 'w'))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep')
    for x in ('--shard', '--out', '--rl', '--ev'):
        p.add_argument(x, required=True)
    p.add_argument('--ends', action='store_true')
    p.add_argument('--real', default='')
    p.add_argument('--only', default='')
    p = sub.add_parser('pieces'); p.add_argument('tokenizer'); p.add_argument('out')
    p = sub.add_parser('score')
    for x in ('--data', '--raw', '--tokenizer', '--app', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+'); p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.shard, a.out, a.rl, a.ev, a.ends, a.real, a.only)
    elif a.cmd == 'pieces':
        pieces(a.tokenizer, a.out)
    elif a.cmd == 'score':
        score(a.data, a.raw, a.tokenizer, a.app, a.out)
    else:
        report(a.files, a.out)


if __name__ == '__main__':
    main()
