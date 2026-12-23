"""用語の直しが「文に合う言葉」を選ぶための統計（文字の並び、4 つまで）を作る。

「清拭」と「正式」のように音の同じ言葉は、音では決められない。まわりの文字との並びの、どちらがよくあるかで決める。

  python -m asr.ja_context web   --out t               公開の web の文（CC-100）から、介護の用語のある文と、ふだんの文を集める（20 分ほど）
  python -m asr.ja_context build --out t --tools BIN   会話の文（RealPersonaChat）と現場の文（asr/app_context/staff.txt）を足して、t/context.bin を作る。BIN は KenLM の build/bin

素材: CC-100（https://data.statmt.org/cc-100/ 、登録なしで取れる Common Crawl の文）、RealPersonaChat（https://github.com/nu-dialogue/real-persona-chat 、CC BY-SA 4.0）、
現場の文は自作。できあがりに文は残らず、並びごとの確率だけになる（3 つの並びは 5 回、4 つの並びは 9 回より少ないものを捨てる）。
確かめに使う文は入れない: 会話は asr/ja_chat.py が使う 1,000 の会話を除き、現場の文は、用語のまわりが確かめの文と同じものを除く。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import unicodedata

from asr.ja_terms import HERE, SETS, sentences

WEB = 'https://data.statmt.org/cc-100/ja.txt.xz'
WEB_BYTES = 34_882_878_209          # ほどいた文の、始めからこの長さまでを使う（全体の半分ほど）
CARE_CAP, DAILY = 20_000, 1_200_000  # 用語 1 つあたりの文の数の上限（よくある言葉ばかりにしない）、ふだんの文の数
CHAT_TIMES, STAFF_TIMES = 3, 30     # 会話と現場の文は少ないので、くり返して数える
ORDER, PRUNE, NEAR = 4, (0, 2, 4, 8), 3
JAPANESE = re.compile('[ぁ-んァ-ヴー一-龥]')


def terms() -> list[str]:
    return [l.split('\t')[0] for l in open(f'{HERE}/app_terms/sound_terms.tsv', encoding='utf-8') if l.strip() and l[0] != '#']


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
    out = [l.strip() for l in open(f'{HERE}/app_context/staff.txt', encoding='utf-8') if l.strip() and l[0] != '#']
    words = terms()
    tested = set() if everything else {p for name in SETS for s, _, _ in sentences(name) for p in places(s, words)}
    return [s for s in out if not places(s, words) & tested]


def build(out: str, tools: str, everything: bool = False):
    def spaced(s):
        return ' '.join(unicodedata.normalize('NFKC', s).replace(' ', '')) + '\n'

    count = {}
    with open(out + '/all.txt', 'w', encoding='utf-8') as f:
        for name, lines, times in (('care', care(out + '/care.raw'), 1), ('daily', clean(out + '/daily.raw'), 1), ('chat', list(chat()), CHAT_TIMES), ('staff', staff(everything), STAFF_TIMES)):
            n = 0
            for _ in range(times):
                for s in lines:
                    f.write(spaced(s))
                    n += 1
                    if name == 'daily' and n == DAILY:
                        break
            count[name] = n // times
    print(json.dumps(count, ensure_ascii=False))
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
