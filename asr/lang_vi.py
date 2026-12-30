"""真ん中のマイク（日本語とベトナム語を聞き分ける使い方）で、声がどちらの言葉とされ、何と書かれるかを、アプリの実行部のまま測る。

今のアプリは、日本語の Parakeet が先に聞き（設定 parakeetFirstDual）、確かな日本語でなければ、内蔵の Whisper が日本語とベトナム語の 2 通りに書いて点数で言葉を決める。
VietASR（asr/app_patches/for_app_vi）を入れるときの、2 つの使い方を比べる:
  文だけ  言葉は今までどおりに決め、ベトナム語と決まった声の文だけを、VietASR が書いたものにする
  先に    日本語のモデルの点数が低ければ、Whisper より先に VietASR にも聞き、その点数が高ければベトナム語と決める（Whisper は動かさない）
「先に」は 12-24 にアプリに入った（線は APP）。12-26 からの問いは、確かな日本語と書かれても、声の響きがベトナム語なら（asr/lang_probe.py の判定。アプリの
sound_language.rs）、確かでないものとして扱うと、短いベトナム語の取り違えが減るか。
VietASR は、日本語の声にもベトナム語の文を書くことがある。そこで点数の線を引く（12-23 に、音の半分で選び、残りの半分で確かめた）。

  python -m asr.lang_vi prep --shard 0/36 --out d --ev 場所       試験の音。--ev = asr/ja_compare.py が作る日本語の音声
  （実行ファイル asr/app_vi/lang_vi_clips.rs が、3 つのモデルの答えを d/raw.tsv に書く）
  python -m asr.lang_vi score --data d --raw d/raw.tsv --tokenizer tokenizer.json --app アプリの場所 --out s0.json
  python -m asr.lang_vi report s*.json --out lang_vi.json

文はどこにも出さない。書き出すのは、点数・長さ・誤りの数だけ。音はどれも評価にだけ使い、配らない（非商用のものがある）。
アプリと違う所: 録音の区切り（VAD）と、名前や用語の強調を通さない。画面側の言葉の判定（ML Kit）の代わりに、ベトナム語の行は、ベトナム語だけの字があるかを見る。
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import unicodedata
import zlib

import numpy as np

from asr import lang_app, vi_compare, vi_text, whisper_app

SR = 16000
VI_SETS = {'read': '読み上げ', 'care': '医療の話し言葉', 'dialect': '方言', 'frag': '1〜4 秒の切れ端', 'short': '1〜3 語の返事（読み上げを語の切れ目で切った）', 'loud': '読み上げと医療 + 人の声や生活音 5 dB'}
JA_SETS = {'ja_conv': '会話', 'ja_short': '2 秒以下の短い返事', 'ja_read': '読み上げ', 'ja_quiet': '小さい声の会話', 'ja_home0': '会話 + 大きな生活音', 'ja_cafe0': '会話 + 大きな人の声'}
NO_SETS = {'silence': '無音・作った雑音', 'ja_noise': '本物の環境音・人の声のざわめき・音楽'}
SHARE = {'conv': 2, 'read': 2, 'quiet': 2, 'home0': 2, 'cafe0': 2}      # 日本語の音は、短い返事と雑音のほかは半分だけ使う
MACHINES = 6
SURE = -0.3                                                             # アプリの決まり（ParakeetJa.FIRST_DUAL_MIN_SCORE）
APP = (SURE, -0.3, 3)                                                   # いまのアプリの線（VietAsr.TAKE_FROM・TAKE_WORDS）
OVER_SURE = -.2                                                          # VietAsr.TAKE_OVER_SURE
ROW_FROM = -1.0                                                          # VietAsr.ROW_FROM（12-29）: Whisper がベトナム語とした声でも、VietASR がこれより低い点数なら何も使わない
WRONG = ('wrong', 'marks', 'tone', 'missing', 'extra')


def short_piece(cut, x: np.ndarray, ref: str, made: int, g: random.Random):
    """公開モデルが正しく書けた読み上げを、語の始まりの時刻で 1〜3 語に切る（文の初めと終わりは避ける）。"""
    words = vi_text.norm(ref).split()
    r = cut.result(x, again=False)
    if vi_text.norm(r.text).split() != words or len(words) < 4:
        return None
    starts = [t for tok, t in zip(r.tokens, r.timestamps) if tok.startswith((' ', '▁'))]
    if len(starts) != len(words):
        return None
    n = 1 + made % 3
    i = g.randrange(1, len(words) - n)
    return x[int((starts[i] - .05) * SR):int((starts[i + n] - .02) * SR)], ' '.join(words[i:i + n])


def prep(shard: str, out: str, ev: str, pub: str | None = None):
    import soundfile as sf
    from asr.ja_compare import fit, mix
    from asr.ne_input import room
    k = int(shard.split('/')[0])
    vi_compare.prep(shard, out)
    rng, pick, rows = np.random.default_rng(300 + k), random.Random(300 + k), []
    clips = [json.loads(x) for x in open(ev + '/list.jsonl', encoding='utf-8')]
    noises = [f"{ev}/{e['wav']}" for e in clips if e['set'] == 'noise' and '/noise_music' not in e['wav']]

    def add(kind, name, x, ref=None):
        if kind not in (*NO_SETS, 'loud', 'ja_home0', 'ja_cafe0'):       # アプリの切り出しと同じように、声の前後に静かな間を付ける。大きな雑音を足した組は、間も雑音なので付けない
            x = room(x, zlib.crc32(name.encode()))
        f = f'{out}/{kind}__{name}.f32'
        x.astype('<f4').tofile(f)
        rows.append({'file': f, 'id': name, 'set': kind, 'ref': ref, 'dur': round(len(x) / SR, 2)})

    cut = None
    if pub:                                                              # 12-30: 1〜3 語の返事。切れ目は元の公開モデルの時刻（asr/vi_short.py と同じ切り方。測る v4 ではない）
        from asr.vi_short import Hear
        cut = Hear(pub)
    for r in json.load(open(out + '/list.json', encoding='utf-8')):
        x = np.fromfile(r['file'], '<f4')
        for c in ('a', 'b') if cut and r['set'] == 'read' else ():          # 1 文から 2 本（読み上げは 1 台に 20 文ほどしかない）
            piece = short_piece(cut, x, r['ref'], sum(e['set'] == 'short' for e in rows), random.Random(r['id'] + c))
            if piece:
                add('short', r['id'] + c, *piece)
        if len(x) > 27 * SR:                                             # 静かな間を付けても 29 秒に収まるものだけ
            continue
        add(r['set'], r['id'], x, r['ref'] or None)
        if r['set'] in ('read', 'care') and len(x) > 2 * SR:
            m = int(SR * rng.uniform(1, 4))
            add('frag', r['id'], max((x[a:a + m] for a in rng.integers(0, max(1, len(x) - m), 5)), key=lambda y: float(np.mean(y ** 2))))      # 声の無い所を避ける
            if zlib.crc32(r['id'].encode()) % 3 == 0:
                add('loud', r['id'], mix(x, fit(sf.read(pick.choice(noises), dtype='float32')[0], len(x), pick), 5), r['ref'])
    use = [e for e in clips if 'ja_' + e['set'] in (*JA_SETS, *NO_SETS) and zlib.crc32(e['wav'].encode()) % SHARE.get(e['set'], 1) == k // MACHINES % SHARE.get(e['set'], 1)]
    for j, e in list(enumerate(use))[k % MACHINES::MACHINES]:
        add('ja_' + e['set'], str(j), sf.read(f"{ev}/{e['wav']}", dtype='float32')[0])
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    random.Random(k).shuffle(rows)                                       # 時間切れになっても、どの組も同じ割合で測れるように
    open(out + '/list.txt', 'w').write('\n'.join(r['file'] for r in rows) + '\n')
    print({s: sum(r['set'] == s for r in rows) for s in (*VI_SETS, *JA_SETS, *NO_SETS)})


class Rules(lang_app.Rules):
    """Recognizer.java と WalkieTalkieService.java の、日本語（1 行目）とベトナム語（2 行目）の行から言葉を決める決まり。"""

    def row_vi(self, t: str, s: float) -> str:
        if s < -1.0 and sum(c.isalnum() for c in t) <= 2 or any(c.isalpha() and not unicodedata.name(c, '').startswith('LATIN') for c in t):
            return ''
        return t

    def made_up_vi(self, t: str, s: float) -> bool:
        w = ''.join(c if c.isalnum() else ' ' for c in t.lower()).split()
        kinds = len(set(w))
        return bool(w) and (len(w) >= 3 and kinds == 1 or len(w) >= 8 and kinds * 100 <= len(w) * 35 or len(w) <= 2 and s < -0.5)

    def language(self, ja: tuple, vi: tuple) -> str:
        """Whisper の 2 行（文, 点数, 無音らしさ）から: 'ja'、'vi'、''（何も使わない）。"""
        (t1, s1, n1), (t2, s2, n2) = ja, vi
        t1 = '' if n1 > 0.6 and s1 < -1.0 else self.row_ja(t1, s1)
        t2 = '' if n2 > 0.6 and s2 < -1.0 else self.row_vi(t2, s2)
        if t2 and not t1 and (self.made_up_vi(t2, s2) or s1 >= s2):
            t2 = ''
        if t1 and t2:                                                    # 画面側: 言葉が合っている行だけを使い、両方合っていれば点数の高い行
            return 'ja' if s1 >= s2 or not own_letters(t2) else 'vi'
        return 'ja' if t1 else 'vi' if t2 and (own_letters(t2) or s2 >= -1.5) else ''


def own_letters(t: str) -> bool:
    """ベトナム語だけの字（đ・ơ・ư と、声調の記号）があるか。"""
    return any(c in 'đơư' or c in vi_text.TONES for c in unicodedata.normalize('NFD', t.lower()))


def score(data: str, raw: str, tokenizer: str, app: str, out: str):
    tok, rules = whisper_app.Detokenizer(tokenizer), Rules(app)
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))}
    todo = json.load(open(data + '/list.json', encoding='utf-8'))
    done = [r for r in todo if len(got.get(r['file'], ())) == 20]
    print(f'{len(todo)} 本のうち {len(done)} 本を測りました')
    res = []
    for r in done:
        x = got[r['file']]
        rows = [('' if h == '1' else rules.clean(tok([int(t) for t in ids.split(',') if t])), float(s) / max(1, int(c)), float(q)) for ids, s, c, q, h in (x[9:14], x[14:19])]
        t, s, words = x[1].strip(), float(x[2]), vi_text.norm(x[4]).split()
        e = {}
        if r['ref']:
            for name, hyp in (('vi', x[4]), ('whisper', rows[1][0])):
                c = vi_text.errors(r['ref'], hyp)
                e.update({name: sum(c[w] for w in WRONG), 'n': c['n']})
        res.append({'set': r['set'], 'id': r['id'], 'dur': r['dur'], 'voiced': lang_app.voiced(np.fromfile(r['file'], '<f4')),
                    'ja_sure': bool(t) and s >= SURE and rules.japanese(t) and not rules.noise(t, s), 'ja_chars': len(t), 'ja_score': s,
                    'loud': loud_seconds(np.fromfile(r['file'], '<f4')), 'vi_words': len(words), 'vi_kinds': len(set(words)), 'vi_score': float(x[5]), 'dropped': int(bool(x[7])),
                    'whisper': rules.language(*rows), 'scores': [round(a[1], 3) for a in rows], 'errors': e, 'sounds': float(x[19]), 'ms': [int(x[3]), int(x[6]), int(x[8])]})
    json.dump(res, open(out, 'w'))


def loud_seconds(x: np.ndarray) -> float:
    """TwoLanguageRule.loudSeconds: 20 ms ごとの強さが、いちばん強い所の 1/10 以上（かつ 0.002 以上）の秒数"""
    n = len(x) // 320
    level = np.sqrt((x[:n * 320].astype(np.float64).reshape(n, 320) ** 2).mean(axis=1)) if n else np.zeros(0)
    return round(0.02 * int((level > max(0.1 * (level.max() if n else 0), 0.002)).sum()), 2)


def decide(r: dict, ask: float | None = None, take: float = 0.0, words: int = 1) -> tuple[str, str, int]:
    """(言葉, 文を書いたモデル, かかる時間 ms)。ask = None なら VietASR は文だけに使う。
    ask = 日本語のモデルの点数がこれに届かなければ、VietASR にも聞く。take = VietASR の点数がこれ以上で、words 語以上書いたら、ベトナム語と決める。"""
    ja, vi, w = r['ms']
    ms, heard = ja, False
    if r['ja_sure'] and (ask is None or r['ja_score'] >= ask):
        return 'ja', 'ja', ms
    if ask is not None:
        ms, heard = ms + vi, True
        if r['vi_words'] >= words and r['vi_score'] >= take:
            return 'vi', 'vi', ms
        if r['ja_sure']:
            return 'ja', 'ja', ms
        if not r['ja_chars'] and not r['vi_words']:                      # どちらのモデルも何も書かない: 声は無かった
            return '', '', ms
    if not r['ja_chars'] and r['voiced'] <= 0.84:                         # PhraseSplit.emptyShortInDual（声が約 0.12 秒 × 7 回以下）
        return '', '', ms
    ms += w
    if r['whisper'] != 'vi':
        return r['whisper'], 'ja' if r['whisper'] else '', ms
    ms += 0 if heard else vi
    return ('vi', 'vi', ms) if r['vi_words'] and r['vi_score'] >= ROW_FROM else ('', '', ms)


def by_sound(r: dict) -> tuple[str, str, int]:
    """いまのアプリの決め方に、声の響きの判定を足したもの（Recognizer.parakeetFirstInDual）。響きがベトナム語のとき、日本語の文が確かでなければ、VietASR の 1 語で
    ベトナム語と決める。確かなら、はっきりしたベトナム語の文（OVER_SURE）だけがそれに勝つ（ベトナム語のなまりがある日本語のため。asr/vi_accent.py）。"""
    if not r['ja_chars'] or not r['sounds'] > 0:
        return decide(r, *APP)
    vi = r['vi_words'] >= APP[2] and r['vi_score'] >= OVER_SURE if r['ja_sure'] else r['vi_words']
    if vi:
        return 'vi', 'vi', r['ms'][0] + r['ms'][1]
    return ('ja', 'ja', r['ms'][0] + r['ms'][1]) if r['ja_sure'] else decide(r, *APP)


def table(rows: list[dict], rules: dict):
    pct = lambda a, b: f'{100 * a / max(1, b):5.1f}%'  # noqa: E731
    for title, sets in (('ベトナム語の声', VI_SETS), ('日本語の声', JA_SETS), ('声の無い音', NO_SETS)):
        print(f'\n######## {title} ########')
        for s, name in sets.items():
            rs = [r for r in rows if r['set'] == s]
            if not rs:
                print(f'{name}: 測れていません')
                continue
            print(f'{name}: {len(rs)} 本、長さの中央 {statistics.median(r["dur"] for r in rs):.1f} 秒')
            for what, rule in rules.items():
                a = [rule(r) for r in rs]
                line = '  ベトナム語 %s  日本語 %s  なし %s  時間の平均 %5.0f ms' % (*(pct(sum(x[0] == c for x in a), len(rs)) for c in ('vi', 'ja', '')), statistics.mean(x[2] for x in a))
                n = sum(r['errors'].get('n', 0) for r in rs)
                if n:                                                    # ベトナム語とされなかった声は、全部の語が誤り
                    line += '  語の誤り ' + pct(sum((r['errors'][x[1]] if x[0] == 'vi' else r['errors']['n']) for r, x in zip(rs, a) if r['errors']), n)
                print(line, ' ', what)


def sums(rows: list[dict], rule) -> dict:
    """1 つの決め方の、まとめの数（%）。ベトナム語とされなかった声は、全部の語が誤り。"""
    share = lambda sets, lang: 100 * statistics.mean(rule(r)[0] == lang for r in rows if r['set'] in sets)  # noqa: E731
    said = [(r['errors'], rule(r)) for r in rows if r['errors']]
    return {'vi': share(VI_SETS, 'vi'), 'wrong': 100 * sum(e[x[1]] if x[0] == 'vi' else e['n'] for e, x in said) / sum(e['n'] for e, _ in said),
            'ja_vi': share(JA_SETS, 'vi'), 'ja': share(JA_SETS, 'ja'), 'noise': 100 - share(NO_SETS, ''),
            **{'ms_' + k: statistics.mean(rule(r)[2] for r in rows if r['set'] in sets) for k, sets in (('vi', VI_SETS), ('ja', JA_SETS), ('no', NO_SETS))}}


def report(files: list[str], out: str):
    rows = sorted((r for f in files for r in json.load(open(f))), key=lambda r: (r['set'], r['id']))
    json.dump(rows, open(out, 'w'))
    half = [[r for r in rows if lang_app.half(r) == h] for h in (0, 1)]
    rules = {'いまのアプリ': lambda r: decide(r, *APP), '声の響きも見る': by_sound}
    for rs, name in zip(half, ('半分 1', '半分 2')):
        print(f'\n{name}: {len(rs)} 本')
        for what, rule in rules.items():
            a = sums(rs, rule)
            print(f"  ベトナム語の声: ベトナム語とされる {a['vi']:5.1f}%  語の誤り {a['wrong']:5.1f}%  {a['ms_vi']:5.0f} ms / 日本語の声: ベトナム語とされる {a['ja_vi']:4.2f}%  日本語とされる {a['ja']:5.1f}%"
                  f"  {a['ms_ja']:5.0f} ms / 声の無い音に書く {a['noise']:4.1f}%  {a['ms_no']:5.0f} ms   {what}")
    table(rows, rules)
    for name, sets in (('ベトナム語', VI_SETS), ('日本語', JA_SETS), ('声の無い音', NO_SETS)):
        moved = collections.Counter((decide(r, *APP)[0] or 'なし', by_sound(r)[0] or 'なし') for r in rows if r['set'] in sets)
        print(f'{name}で決め方が変わった数:', {f'{a} → {b}': n for (a, b), n in moved.items() if a != b}, '/', sum(moved.values()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep')
    for x in ('--shard', '--out', '--ev'):
        p.add_argument(x, required=True)
    p.add_argument('--pub', help='元の公開の VietASR（1〜3 語の返事を切るため）')
    p = sub.add_parser('score')
    for x in ('--data', '--raw', '--tokenizer', '--app', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+'); p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.shard, a.out, a.ev, a.pub)
    elif a.cmd == 'score':
        score(a.data, a.raw, a.tokenizer, a.app, a.out)
    else:
        report(a.files, a.out)


if __name__ == '__main__':
    main()
