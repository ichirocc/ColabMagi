"""アプリの「用語の強調」（介護の用語を聞き取りやすくする加点）の効果を測る。

  python -m asr.ja_terms voice  --out voice --shard 0/3        介護の文（asr/app_terms/sentences.txt）を VOICEVOX で声にする（--text everyday = 音の近い普通の言葉の文）
  python -m asr.ja_terms list   --ev ev --voice voice --out x --shard 0/4   静か・雑音ありの音声と、普通の会話の音声を並べる（--sets 普通の言葉,… = その組だけ）
  python -m asr.ja_terms report --out x                                      用語の正解率と、普通の会話での間違い（x/list.json と x/out.jsonl）

声は VOICEVOX（四国めたん、春日部つむぎ、玄野武宏、青山龍星、No.7、雀松朱司、麒ヶ島宗麟。_b の文は、
ずんだもん、雨晴はう、白上虎太郎、冥鳴ひまり、九州そら、もち子さん、剣崎雌雄、小夜/SAYO、栗田まろん、_e の文は、
ちび式じい、猫使アル、猫使ビィ、Voidoll、ぞん子、中部つるぎ、離途、黒沢冴白、ユーレイちゃん、東北ずん子、東北きりたん、東北イタコ）。測るためだけに使う。声によっては、出した音を機械学習に使うことを断っているので、
何かを学ばせるときは asr/open_voice.py の声を使う。ナースロボ＿タイプＴは、ほかの AI に聞かせることも断っているので、12-24 から使わない。
文字にするのは、アプリの実行部に asr/app_terms/parakeet_terms.rs を足したもの（1 回の計算で設定を何通りも試す）。
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import unicodedata
import urllib.parse
import urllib.request

import numpy as np

SR = 16000
HERE = os.path.dirname(os.path.abspath(__file__))
VOICES = (2, 8, 11, 13, 29, 52, 53)
VOICES_B = (3, 10, 12, 14, 16, 20, 21, 46, 67)
VOICES_D = (9, 23, 27, 43, 51, 54, 55, 58, 61, 68, 69, 74)
VOICES_E = (42, 56, 59, 89, 90, 94, 99, 100, 102, 107, 108, 109)
PER_SENTENCE = 3
# 印を付けた言葉がそのまま出たかを数える組。_b は、直し方を決めたあとに確かめるための別の文と声。_c は、表に足した用語。_d は、全部を決めたあとに 1 回だけ測る文と声。
# _e は、文に合う言葉を選ぶ仕組みを決めたあとに 1 回だけ測る文と声。_f は、利用者が自分で足す言葉（名前、施設、薬）。_g は、その直し方を決めたあとに確かめる別の言葉
SETS = {'sentences': ('静か', '雑音'), 'everyday': ('普通の言葉', '普通の言葉+雑音'),
        'sentences_b': ('B 静か', 'B 雑音'), 'everyday_b': ('B 普通の言葉', 'B 普通の言葉+雑音'),
        'sentences_c': ('C 静か', 'C 雑音'), 'everyday_c': ('C 普通の言葉', 'C 普通の言葉+雑音'),
        'sentences_d': ('D 静か', 'D 雑音'), 'everyday_d': ('D 普通の言葉', 'D 普通の言葉+雑音'),
        'sentences_e': ('E 静か', 'E 雑音'), 'everyday_e': ('E 普通の言葉', 'E 普通の言葉+雑音'),
        'sentences_f': ('F 静か', 'F 雑音'), 'everyday_f': ('F 普通の言葉', 'F 普通の言葉+雑音'),
        'sentences_g': ('G 静か', 'G 雑音'), 'everyday_g': ('G 普通の言葉', 'G 普通の言葉+雑音')}
MARK = re.compile(r'([\[{])([^|\]}]+)\|([^\]}]+)[\]}]')
# 実際の人の会話と読み上げ（公開の音声。asr/ja_compare.py が作る）。用語は出てこないので、余計な書き換えを数える
SPEECH = {'conv': '会話', 'short': '短い返事', 'home0': '会話+雑音', 'read': '読み上げ', 'cafe0': '会話+人の声', 'cafe10': '会話+人の声 10 dB', 'home10': '会話+雑音 10 dB'}


def sentences(name='sentences'):
    """[(正解の文, [用語の書き方…], 読みに直す部品)]"""
    out = []
    for l in open(f'{HERE}/app_terms/{name}.txt', encoding='utf-8'):
        l = l.strip()
        if l and l[0] != '#':
            out.append((MARK.sub(lambda m: m[2].split('/')[0], l), [m[2].split('/') for m in MARK.finditer(l) if m[1] == '['], l))
    return out


def kata(s):
    return ''.join(chr(ord(c) + 96) if 'ぁ' <= c <= 'ゖ' else c for c in s)


ROWS = {'ア': 'アカサタナハマヤラワガザダバパャァ', 'イ': 'イキシチニヒミリギジヂビピィ', 'ウ': 'ウクスツヌフムユルグズヅブプュゥヴ',
        'エ': 'エケセテネヘメレゲゼデベペェ', 'オ': 'オコソトノホモヨロヲゴゾドボポョォ'}
VOWEL = {c: v for v, cs in ROWS.items() for c in cs}


def sound(s):
    """長い音の書き方をそろえる（セイシキ = セエシキ = セーシキ）。"""
    out = ''
    for c in s:
        v = VOWEL.get(out[-1]) if out else None
        if c == 'ー' and v:
            c = v
        elif c == 'イ' and v == 'エ':
            c = 'エ'
        elif c == 'ウ' and v == 'オ':
            c = 'オ'
        out += c
    return out.replace('ヅ', 'ズ').replace('ヂ', 'ジ')


def voice(out, shard, name, url='http://127.0.0.1:50021'):
    def post(path, body=None, **q):
        r = urllib.request.Request(f'{url}/{path}?{urllib.parse.urlencode(q)}', data=json.dumps(body).encode() if body else b'', headers={'Content-Type': 'application/json'})
        return urllib.request.urlopen(r, timeout=120).read()

    i0, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    voices, step = (VOICES, 3) if name in ('sentences', 'everyday') else (VOICES_D, 5) if name.endswith('_d') else (VOICES_E, 5) if name.endswith('_e') else (VOICES_B, 4)
    kana = 0
    for i, (_, _, raw) in enumerate(sentences(name)):
        for j in range(PER_SENTENCE):
            k = i * PER_SENTENCE + j
            if k % n != i0:
                continue
            v = voices[(i + j * step) % len(voices)]
            # 漢字のまま読ませ、読みが違う用語だけ片仮名にする
            plain = MARK.sub(lambda m: m[2].split('/')[0], raw)
            heard = sound(re.sub(r"[^ァ-ヴー]", '', json.loads(post('audio_query', text=plain, speaker=v))['kana']))

            def pick(m):
                nonlocal kana
                ok = sound(kata(m[3])) in heard
                kana += not ok
                return m[2].split('/')[0] if ok else kata(m[3])
            q = json.loads(post('audio_query', text=MARK.sub(pick, raw), speaker=v))
            q.update(outputSamplingRate=SR, outputStereo=False, speedScale=(1.0, 1.15, 1.3)[j])     # 現場の話し方は速め
            open(f'{out}/{i:03d}_{v}.wav', 'wb').write(post('synthesis', q, speaker=v))
    print('片仮名で読ませた用語', kana)


def listing(ev, vdir, out, shard, only=''):
    import soundfile as sf
    from asr.ja_compare import fit, load, mix
    i0, n = map(int, shard.split('/'))
    os.makedirs(out, exist_ok=True)
    rng = random.Random(1)
    noise = [sf.read(p, dtype='float32')[0] for k in ('cafe', 'home') for p in sorted(glob.glob(f'{ev}/wav/noise_{k}_*.wav'))]
    rows = []
    for name, (quiet, noisy) in SETS.items():
        sents = sentences(name)
        for p in sorted(glob.glob(f'{vdir}/{name}/*.wav')):
            i = int(os.path.basename(p)[:3])
            x = sf.read(p, dtype='float32')[0]
            x = x * (0.05 / np.sqrt(np.mean(x ** 2) + 1e-9))
            for kind, y in ((quiet, x), (noisy, mix(x, fit(rng.choice(noise), len(x), rng), 5))):
                rows.append(({'set': kind, 'id': f'{kind}_{os.path.basename(p)[:-4]}', 'ref': sents[i][0], 'terms': sents[i][1]}, y))
    for kind, name in SPEECH.items():
        for r in load(ev):
            if r['set'] == kind:
                rows.append(({'set': name, 'id': f"{name}_{os.path.basename(r['wav'])[:-4]}", 'ref': r['text'], 'terms': []}, f"{ev}/{r['wav']}"))
    keep = [r for r in rows if not only or r[0]['set'] in only.split(',')][i0::n]
    with open(f'{out}/files.tsv', 'w', encoding='utf-8') as f:
        for r, x in keep:
            x = sf.read(x, dtype='float32')[0] if isinstance(x, str) else x
            np.asarray(x, '<f4').tofile(f"{out}/{r['id']}.f32")
            f.write(f"{r['id']}\t{out}/{r['id']}.f32\n")
    json.dump([r for r, _ in keep], open(f'{out}/list.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(collections.Counter(r['set'] for r, _ in keep))


def norm(s):
    return re.sub(r'[\s\W_]', '', unicodedata.normalize('NFKC', s)).lower()


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a):
        diag, d[0] = d[0], i + 1
        for j, y in enumerate(b):
            diag, d[j + 1] = d[j + 1], min(diag + (x != y), d[j] + 1, d[j + 1] + 1)
    return d[-1]


def report(dirs, fix=None):
    """設定ごとに、用語の正解率（静か・雑音）と、普通の会話での文字の間違い。fix = 文の一覧を直して返す関数（アプリの後処理）"""
    ref, hyp = {}, {}
    for d in dirs:
        ref.update({r['id']: r for r in json.load(open(f'{d}/list.json', encoding='utf-8'))})
        hyp.update({r['id']: r['text'] for r in map(json.loads, open(f'{d}/out.jsonl', encoding='utf-8'))})
    names = list(next(iter(hyp.values())))
    table = {}
    for v in names:
        ids = [i for i in ref if i in hyp]
        text = [hyp[i][v] for i in ids]
        text = dict(zip(ids, fix(text) if fix else text))
        c = collections.Counter()
        for i in ids:
            r, h = ref[i], norm(text[i])
            for forms in r['terms']:
                c[r['set'], 'n'] += 1
                c[r['set'], 'hit'] += any(norm(f) in h for f in forms)
            g = norm(r['ref'])
            c[r['set'], 'err'] += distance(g, h)
            c[r['set'], 'len'] += len(g)
        marked = [s for pair in SETS.values() for s in pair]
        table[v] = {**{f'{s} 言葉': 100 * c[s, 'hit'] / c[s, 'n'] for s in marked if c[s, 'n']},
                    **{f'{s} 文字の誤り': 100 * c[s, 'err'] / c[s, 'len'] for s in (*marked, '会話', '短い返事', '会話+雑音') if c[s, 'len']}}
    return table


def words(name):
    """利用者が足す言葉として渡す形。[(言葉, 読み)]"""
    return list(dict.fromkeys((m[2].split('/')[0], kata(m[3])) for _, _, raw in sentences(name) for m in MARK.finditer(raw)))


def sound_lines(pairs):
    """音で直す表（sound_terms.tsv）の行。漢字がモデルに無い言葉もあるので、読みの書き方でも確率を見る"""
    hira = lambda s: ''.join(chr(ord(c) - 96) if 'ァ' <= c <= 'ヶ' else c for c in s)
    return [f"{w}\t{r}\t{'|'.join(dict.fromkeys((w, hira(r), r)))}\t0" for w, r in pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['voice', 'list', 'report'])
    ap.add_argument('--ev')
    ap.add_argument('--voice')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--text', default='sentences', choices=list(SETS))
    ap.add_argument('--sets', default='')
    a = ap.parse_args()
    if a.cmd == 'report':
        t = report([a.out])
        for v, r in t.items():
            print(f'{v:10s}', '  '.join(f'{k} {x:.2f}' for k, x in r.items()))
    else:
        voice(a.out, a.shard, a.text) if a.cmd == 'voice' else listing(a.ev, a.voice, a.out, a.shard, a.sets)


if __name__ == '__main__':
    main()
