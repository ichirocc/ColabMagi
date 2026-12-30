"""ベトナム語のなまりがある日本語を、アプリがベトナム語と取り違えないかを測る（アプリの会話からの指摘、MagiTranslator PR 262）。

自由に使える本物の録音が見つからないので、ベトナム語の合成の声（Piper の VIVOS、65 人）に、日本語をベトナム語のつづりで読ませる。日本語の音を 1 つずつ
ベトナム語の音に置きかえたもので、なまりのいちばん強い場合に近い。本物のなまりの代わりにはならない。声のモデルは CC BY-NC-SA 4.0 なので、測るだけで配らない。

  python -m asr.vi_accent make --shard 0/3 --voice 場所 --out d     音を作る（asr/lang_vi.py の prep と同じ形で書く）
  python -m asr.vi_accent report s*.json --others lang_vi.json      決め方ごとに、日本語・ベトナム語・何も書かないの数

決まり（測る前に決めた）: なまりのある日本語をベトナム語とする割合が「今のアプリ」より 1 点より多く増えない決め方のうち、短いベトナム語の取り違えを
いちばん減らすもの（--others の、前に測ったベトナム語の声）を使う。
12-27 の結果（実行 52005263785）: 最初の案（近い響き、または 1 語）も、アプリの会話の案（確かな日本語には clear）も線を超えた。同じ音を見てから、確かな日本語には
響き 0 超・3 語以上・-0.2 以上を求める形に狭め（いまの lang_vi.by_sound）、話す人を半分に分けても線の中にあることを見た。
"""
from __future__ import annotations

import argparse
import json
import os
import zlib

import numpy as np

from asr import lang_vi

SR = 16000
SPEAKERS = [s for s in range(65) if s not in (1, 9, 17, 25, 33, 41, 49, 57)]      # 除いた 8 人は、机上で先に見た声
SAID = """
はい、わかりました。|ha i oa ca ri ma si ta
おはようございます。|ô ha dô gô da i ma xư
お疲れ様です。|ô chư ca rê xa ma đê xư
大丈夫です。|đa i giô bu đê xư
ありがとうございます。|a ri ga tô gô da i ma xư
すみません、もう一度お願いします。|xư mi ma xên mô i chi đô ô nê ga i si ma xư
はい、そうです。|ha i xô đê xư
いいえ、まだです。|i ê ma đa đê xư
今、行きます。|i ma i ki ma xư
ちょっと待ってください。|chốt tô mát tê cư đa xa i
トイレに行きますか。|tô i rê ni i ki ma xư ca
お薬を飲みましたか。|ô cư xư ri ô nô mi ma si ta ca
痛いところはありますか。|i ta i tô cô rô oa a ri ma xư ca
熱が三十八度あります。|nê chư ga xan giu ha chi đô a ri ma xư
血圧は百三十です。|kê chư a chư oa hia cư xan giu đê xư
ご飯は全部食べました。|gô han oa dên bu ta bê ma si ta
お風呂に入りましょう。|ô phư rô ni ha i ri ma sô
車椅子に移ります。|cư rư ma i xư ni u chư ri ma xư
昨日の夜は眠れましたか。|ki nô nô dô rư oa nê mu rê ma si ta ca
おむつを交換しました。|ô mu chư ô cô can si ma si ta
水を飲みたいと言っています。|mi dư ô nô mi ta i tô ít tê i ma xư
田中さんが転びました。|ta na ca xan ga cô rô bi ma si ta
看護師さんを呼んでください。|can gô si xan ô dôn đê cư đa xa i
明日は休みです。|a si ta oa da xư mi đê xư
どこですか。|đô cô đê xư ca
終わりました。|ô oa ri ma si ta
お願いします。|ô nê ga i si ma xư
わかりません。|oa ca ri ma xên
ゆっくり食べてください。|diút cư ri ta bê tê cư đa xa i
日本語は難しいです。|ni hôn gô oa mu dư ca si i đê xư
"""


def make(shard: str, voice: str, out: str):
    from piper import PiperVoice, SynthesisConfig
    from scipy.signal import resample_poly

    from asr.ne_input import room
    k, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    tts, rows = PiperVoice.load(voice), []
    lines = [x.split('|') for x in SAID.strip().splitlines()]
    for s in SPEAKERS[k::n]:
        for j, (_, spelled) in enumerate(lines):
            if (s + j) % 2:                                              # 1 人に半分ずつ
                continue
            parts = list(tts.synthesize(spelled, SynthesisConfig(speaker_id=s, length_scale=0.87)))
            x = np.concatenate([p.audio_float_array for p in parts]).astype(np.float32)
            x = resample_poly(x, SR, parts[0].sample_rate).astype(np.float32)
            name = f'{s}_{j}'
            x = room(x * (0.5 / max(1e-3, float(np.abs(x).max()))), zlib.crc32(name.encode()))
            f = f'{out}/ja_accent__{name}.f32'
            x.astype('<f4').tofile(f)
            rows.append({'file': f, 'id': name, 'set': 'ja_accent', 'ref': None, 'dur': round(len(x) / SR, 2)})
    json.dump(rows, open(out + '/list.json', 'w', encoding='utf-8'))
    open(out + '/list.txt', 'w').write('\n'.join(r['file'] for r in rows) + '\n')
    print(len(rows), '本')


def first(r: dict, near: float = -3) -> tuple[str, str, int]:
    """PR 262 の最初の案: 響きがベトナム語なら 1 語で決める。それに近いだけなら、確かな日本語の文よりはっきりしたベトナム語の文を取る。"""
    if r['ja_chars'] and r['sounds'] > 0:
        return ('vi', 'vi', sum(r['ms'][:2])) if r['vi_words'] else lang_vi.decide(r | {'ja_sure': False}, *lang_vi.APP)
    return guarded(r, near)


def guarded(r: dict, near: float = -3) -> tuple[str, str, int]:
    """確かな日本語の文があれば、響きがベトナム語でも、はっきりしたベトナム語の文（いまのアプリの線）を求める。"""
    if r['ja_sure'] and r['sounds'] > near:
        clear = r['vi_words'] >= lang_vi.APP[2] and r['vi_score'] >= lang_vi.APP[1]
        return ('vi', 'vi', sum(r['ms'][:2])) if clear else ('ja', 'ja', sum(r['ms'][:2]))
    return lang_vi.by_sound(r)


RULES = {'今のアプリ': lambda r: lang_vi.decide(r, *lang_vi.APP), '最初の案': first, '確かな日本語には clear': guarded, 'いまの案': lang_vi.by_sound}


def report(files: list[str], others: str):
    rows = [r for f in files for r in json.load(open(f))]
    old = json.load(open(others))
    sets = {'なまりのある日本語': rows, '同、確かな日本語の文が出たもの': [r for r in rows if r['ja_sure']],
            'ベトナム語 4 秒まで': [r for r in old if r['set'] in lang_vi.VI_SETS and r['dur'] - 1.7 <= 4], '日本語': [r for r in old if r['set'] in lang_vi.JA_SETS]}
    for name, rs in sets.items():
        print(f'\n{name}: {len(rs)} 本、響きが 0 を超える {sum(r["sounds"] > 0 for r in rs)} 本')
        for what, rule in RULES.items():
            a = [rule(r) for r in rs]
            n = [sum(x[0] == c for x in a) for c in ('ja', 'vi', '')]
            print(f'  日本語 {n[0]:4d}  ベトナム語 {n[1]:4d}  なし {n[2]:3d}  平均 {sum(x[2] for x in a) / max(1, len(a)):5.0f} ms   {what}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('make')
    for x in ('--shard', '--voice', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('report')
    p.add_argument('files', nargs='+')
    p.add_argument('--others', required=True)
    a = ap.parse_args()
    make(a.shard, a.voice, a.out) if a.cmd == 'make' else report(a.files, a.others)


if __name__ == '__main__':
    main()
