"""用語の直しが「文に合う言葉」を選ぶための統計（文字の並び、4 つまで）を作る。

「清拭」と「正式」のように音の同じ言葉は、音では決められない。まわりの文字との並びの、どちらがよくあるかで決める。

  python -m asr.ja_context web   --out t               公開の web の文（CC-100）から、介護の用語のある文と、ふだんの文を集める（20 分ほど）
  python -m asr.ja_context build --out t --tools BIN   会話の文（RealPersonaChat）と現場の文（asr/app_context/staff.txt）を足して、並びの統計 t/context.bin と、
                                                       まわりの言葉の表 t/context.npz を作る。BIN は KenLM の build/bin

素材: CC-100（https://data.statmt.org/cc-100/ 、登録なしで取れる Common Crawl の文）、RealPersonaChat（https://github.com/nu-dialogue/real-persona-chat 、CC BY-SA 4.0）、
現場の文は自作。できあがりに文は残らず、並びごとの確率だけになる（3 つの並びは 5 回、4 つの並びは 9 回より少ないものを捨てる）。
確かめに使う文は入れない: 会話は asr/ja_chat.py が使う 1,000 の会話を除き、現場の文は、用語のまわりが確かめの文と同じものを除く。
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import random
import re
import subprocess
import unicodedata

import numpy as np

from asr.ja_terms import HERE, SETS, sentences
from asr.sentence_repair import AROUND, SUBJECTS, compact, pairs, signs

WEB = 'https://data.statmt.org/cc-100/ja.txt.xz'
WEB_BYTES = 34_882_878_209          # ほどいた文の、始めからこの長さまでを使う（全体の半分ほど）
CARE_CAP, DAILY = 20_000, 1_200_000  # 用語 1 つあたりの文の数の上限（よくある言葉ばかりにしない）、ふだんの文の数
CHAT_TIMES, STAFF_TIMES = 3, 30     # 会話と現場の文は少ないので、くり返して数える
OTHER = re.compile('更衣室')             # 用語の字があっても、現場の話ではないことが多い言葉。その用語の、まわりの言葉の例にしない
MOST, OTHERS, USUAL = 4_000, 10_000, 30_000      # 用語ごとの表に使う文の数: その用語の文は多くてもこれだけ、ほかの用語の文、ふだんの文
BESIDE_TIMES, STRENGTH = 10, .05    # 用語ごとの表では、自作の 1 文を 10 文と数える。重みを大きくしすぎない強さ（小さいほど控えめ）
ORDER, PRUNE, NEAR = 4, (0, 2, 4, 8), 3
JAPANESE = re.compile('[ぁ-んァ-ヴー一-龥]')


def terms() -> list[str]:
    return list(dict.fromkeys(l.split('\t')[0] for l in open(f'{HERE}/app_terms/sound_terms.tsv', encoding='utf-8') if l.strip() and l[0] != '#'))


def web(out: str):
    """文を保存せずに流しながら、用語のある行と、60 行に 1 行だけを残す。"""
    os.makedirs(out, exist_ok=True)
    with open(out + '/terms.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(terms()) + '\n')
    env = os.environ | {'LC_ALL': 'C'}
    src = subprocess.Popen(f'curl -s {WEB} | xz -dc', shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    with open(out + '/care.raw', 'wb') as care, open(out + '/daily.raw', 'wb') as daily:
        sinks = [subprocess.Popen(['grep', '-a', '-F', '-f', out + '/terms.txt'], stdin=subprocess.PIPE, stdout=care, env=env),
                 subprocess.Popen(['awk', 'NR%60==7'], stdin=subprocess.PIPE, stdout=daily, env=env)]
        left = WEB_BYTES
        while left and (b := src.stdout.read(min(left, 1 << 20))):
            left -= len(b)
            for s in sinks:
                s.stdin.write(b)
        for s in sinks:
            s.stdin.close()
            s.wait()
    src.kill()
    if left:
        raise SystemExit(f'web の文が途中で切れました（あと {left} バイト）')


def clean(path: str):
    """web の行を文に分け、短すぎる文・長すぎる文・日本語の少ない文と、同じ文の 2 回目を除く。"""
    seen = set()
    for l in open(path, encoding='utf-8', errors='ignore'):
        for s in re.findall(r'[^。!?]+[。!?]*', unicodedata.normalize('NFKC', l).strip()):
            s = re.sub(r'\s+', '', s.strip(' 「」『』()【】■●・…→※★☆*-'))
            if 5 <= len(s) <= 80 and 'http' not in s and len(JAPANESE.findall(s)) >= .7 * len(s) and s not in seen:
                seen.add(s)
                yield s


def care(path: str):
    words, n = re.compile('|'.join(sorted(map(re.escape, terms()), key=len, reverse=True))), collections.Counter()
    for s in clean(path):
        t = set(words.findall(s))
        if t and any(n[x] < CARE_CAP for x in t):
            n.update(t)
            yield s


def chat():
    """会話の文。確かめに使う会話は除く。伏せ字の名前は、ふつうの名字にする。"""
    from asr.ja_chat import choose, dialogues, spoken
    all_, tested = dialogues(), {int(r['id'].split('_')[0]) for r in choose(dialogues())}
    for d, lines in enumerate(all_):
        if d not in tested:
            for l in lines:
                for s in re.findall(r'[^。!?]+[。!?]*', spoken(re.sub(r'<[A-Z]{2}>(さん|ちゃん|くん)?', '田中さん', l)).strip()):
                    s = re.sub(r'\s+', '', s.strip(' 「」『』()【】■●・…→※★☆'))
                    if 4 <= len(s) <= 90 and len(JAPANESE.findall(s)) >= .6 * len(s):
                        yield s


def places(text: str, words: list[str]) -> set[tuple[str, str, str]]:
    """用語と、その前後 NEAR 文字ずつ。"""
    return {(text[max(0, m.start() - NEAR):m.start()], w, text[m.end():m.end() + NEAR]) for w in words for m in re.finditer(re.escape(w), text)}


def staff(everything: bool = False) -> list[str]:
    """現場の話し方の文。everything = 確かめの文に近いものも入れる（確かめが終わったあと、アプリに入れる版を作るとき）。"""
    from asr.ja_read import items
    out = [l.strip() for l in open(f'{HERE}/app_context/staff.txt', encoding='utf-8') if l.strip() and l[0] != '#']
    words, exams = terms(), [s for name in SETS for s, _, _ in sentences(name)] + [r['text'] for name in ('read_aloud.tsv', 'read_aloud_2.tsv') for r in items(name)]
    tested = set() if everything else {p for s in exams for p in places(s, words)}
    return [s for s in out if not places(s, words) & tested]


def tables(web, own, daily) -> dict[str, np.ndarray]:
    """まわりの言葉の表。値は点の 20 倍を整数にしたもの。用語そのものは数えない。
    subject = 2 文字の並びが、介護の文（web と自作）に出る割合と、ふだんの文に出る割合の比（自然対数）。番号は sentence_repair.pairs。around は beside を参照"""
    names, rng = terms(), random.Random(1)
    words = re.compile('|'.join(sorted(map(re.escape, names), key=len, reverse=True)))
    care, usual, n = np.zeros(SUBJECTS), np.zeros(SUBJECTS), collections.Counter()
    near, others = {w: [] for w in names}, []
    for lines, times, beside_times in ((web, 1, 1), (own, STAFF_TIMES, BESIDE_TIMES)):
        for s in map(compact, lines):
            care[pairs(words.sub('#', s))] += times
            n['care'] += times
            for w in sorted({*words.findall(OTHER.sub('', s))}):
                n[w] += 1
                row = signs(s.replace(w, '#')), beside_times
                if beside_times > 1 or len(near[w]) < MOST:
                    near[w].append(row)
                elif (i := rng.randrange(n[w])) < MOST:            # 多すぎる用語は、どの文も同じ確からしさで残るように入れかえる
                    near[w][i] = row
    for i, s in enumerate(map(compact, daily)):
        usual[pairs(words.sub('#', s))] += 1
        n['usual'] += 1
        if i % (DAILY // USUAL) == 0:
            a = rng.randrange(max(1, len(s) - 2))
            others.append(signs(s[:a] + '#' + s[a + 2:]))            # 用語のある文と同じように、1 か所を隠す
    subject = np.log((care + 2) / (usual + 2)) + np.log(n['usual'] / n['care'])
    return {'words': np.array(names), 'subject': np.round(20 * np.clip(subject, -6, 6)).astype(np.int8), 'around': beside(near, others)}


def beside(near: dict[str, list], others: list) -> np.ndarray:
    """用語ごとの、そばの字の点（番号は sentence_repair.signs）。その用語のある文を、ふだんの文とほかの用語の文から見分ける重みを、ロジスティック回帰で求める。
    数えて割合を比べるだけだと、いっしょに出る字を何度も数え、文の書き方の違いまで点になる。"""
    from scipy.sparse import csr_matrix, diags
    from sklearn.linear_model import LogisticRegression
    rows = [r for w in near for r, _ in near[w]] + others
    x = csr_matrix((np.ones(sum(map(len, rows))), np.concatenate(rows), np.cumsum([0, *map(len, rows)])), shape=(len(rows), AROUND))
    x = x @ diags((np.arange(AROUND) > 0) * 1.0)                    # 0 番は、あとで始めの点を入れる所
    times, term = np.array([t for w in near for _, t in near[w]] + [1] * len(others), float), np.repeat(np.arange(len(near) + 1), [*map(len, near.values()), len(others)])
    out, rng = np.zeros((len(near), AROUND)), np.random.RandomState(1)
    for k in range(len(near)):
        mine, rest = np.flatnonzero(term == k), np.flatnonzero((term != k) & (term < len(near)))
        if not len(mine):
            continue
        rest = np.concatenate([rng.choice(rest, min(len(rest), OTHERS), replace=False), np.flatnonzero(term == len(near))])
        weight = times[mine] * MOST / max(times[mine].sum(), MOST / BESIDE_TIMES)       # どの用語も同じ重さ。例の少ない用語は、1 文を 10 文ぶんまで
        i, y = np.concatenate([mine, rest]), np.repeat([1, 0], [len(mine), len(rest)])
        m = LogisticRegression(max_iter=1000).fit(x[i], y, sample_weight=STRENGTH * np.concatenate([weight, np.ones(len(rest))]))
        out[k] = m.coef_[0]
        out[k, 0] = m.intercept_[0] - np.log(weight.sum() / len(rest))                 # 例の多さの違いは、点に入れない
    return np.round(20 * np.clip(out, -6, 6)).astype(np.int8)


def build(out: str, tools: str, everything: bool = False):
    count = {}
    with open(out + '/all.txt', 'w', encoding='utf-8') as f:
        for name, lines, times in (('care', care(out + '/care.raw'), 1), ('daily', clean(out + '/daily.raw'), 1), ('chat', list(chat()), CHAT_TIMES), ('staff', staff(everything), STAFF_TIMES)):
            n = 0
            for _ in range(times):
                for s in lines:
                    f.write(' '.join(compact(s)) + '\n')
                    n += 1
                    if name == 'daily' and n == DAILY:
                        break
            count[name] = n // times
    print(json.dumps(count, ensure_ascii=False))
    np.savez(out + '/context.npz', **tables(care(out + '/care.raw'), staff(everything), itertools.islice(clean(out + '/daily.raw'), DAILY)))
    subprocess.run(f"{tools}/lmplz -o {ORDER} --prune {' '.join(map(str, PRUNE))} -S 50% -T {out}/tmp --discount_fallback < {out}/all.txt > {out}/context.arpa", shell=True, check=True)
    subprocess.run([f'{tools}/build_binary', '-a', '22', '-q', '8', '-b', '8', 'trie', out + '/context.arpa', out + '/context.bin'], check=True)
    print('大きさ', os.path.getsize(out + '/context.bin'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['web', 'build'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--tools')
    ap.add_argument('--everything', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'web':
        web(a.out)
    else:
        os.makedirs(a.out + '/tmp', exist_ok=True)
        build(a.out, a.tools, a.everything)


if __name__ == '__main__':
    main()
