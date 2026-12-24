"""学習に使ってよい機械の声: 公開のモデル Kokoro-82M に、日本語の文を読ませる。

VOICEVOX の声には、出した音を機械学習に使うことを断っているもの（ナースロボ＿タイプＴ、玄野武宏、青山龍星、雀松朱司、麒ヶ島宗麟など）がある。
そこで VOICEVOX は測るためだけに使い、何かを学ばせるときの機械の声は、こちらで作る。

モデル: Kokoro-82M v1.0（Apache-2.0、https://huggingface.co/hexgrad/Kokoro-82M）。kokoro-onnx が GitHub で配っている ONNX の形を使う。
日本語の声は 5 つで、うち 4 つは声庭（Koniwa、https://github.com/koniwa/koniwa ）のテレビ西日本の朗読（CC BY 3.0）から作られている。
文の読みは OpenJTalk（pyopenjtalk）で決める。
"""
from __future__ import annotations

import os
import re

import numpy as np

from asr.ja_terms import MARK, SR, kata, sound

FILES = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
RATE = 24000
VOICES = ('jf_alpha', 'jf_gongitsune', 'jf_nezumi', 'jf_tebukuro', 'jm_kumo')
SPEAKERS = 15               # 5 つの声と、2 つずつを半分ずつ混ぜた 10 の声
SPEEDS, PITCHES = (1.0, 1.15, 1.3), (.92, 1.0, 1.09)
# モデルの記号の番号（日本語の音に要るものだけ）
IDS = {',': 3, '.': 4, '!': 5, '?': 6, ' ': 16, 'ʣ': 18, 'ʥ': 19, 'ʦ': 20, 'ʨ': 21, 'ᵝ': 22, 'a': 43, 'b': 44, 'd': 46, 'e': 47, 'h': 50, 'i': 51, 'j': 52,
       'k': 53, 'm': 55, 'n': 56, 'o': 57, 'p': 58, 's': 61, 't': 62, 'v': 64, 'z': 68, 'β': 75, 'ɕ': 77, 'ç': 78, 'ɡ': 92, 'ɨ': 101, 'ɯ': 110, 'ŋ': 112,
       'ɲ': 114, 'ɴ': 115, 'ɸ': 118, 'ɾ': 125, 'ʔ': 148, 'ː': 158, 'ʲ': 164}
# かなの行ごとの音（ア段からオ段）。モデルが学習したときの書き方（misaki 0.7）に合わせる
ROWS = {'アイウエオ': 'a i ɯ e o', 'カキクケコ': 'ka kʲi kɯ ke ko', 'ガギグゲゴ': 'ɡa ɡʲi ɡɯ ɡe ɡo', 'サシスセソ': 'sa ɕi sɨ se so', 'ザジズゼゾ': 'ʣa ʥi zɨ ʣe ʣo',
        'タチツテト': 'ta ʨi ʦɨ te to', 'ダヂヅデド': 'da ʥi zɨ de do', 'ナニヌネノ': 'na ɲi nɯ ne no', 'ハヒフヘホ': 'ha çi ɸɯ he ho', 'バビブベボ': 'ba bʲi bɯ be bo',
        'パピプペポ': 'pa pʲi pɯ pe po', 'マミムメモ': 'ma mʲi mɯ me mo', 'ヤユヨ': 'ja jɯ jo', 'ラリルレロ': 'ɾa ɾʲi ɾɯ ɾe ɾo', 'ワヲヴ': 'βa o vɯ'}
KANA = {k: v for row, vs in ROWS.items() for k, v in zip(row, vs.split())}
SMALL = {'ャ': 'a', 'ュ': 'ɨ', 'ョ': 'o', 'ァ': 'a', 'ィ': 'i', 'ゥ': 'ɯ', 'ェ': 'e', 'ォ': 'o'}
STOPS = {'、': ',', '。': '.', '？': '?', '！': '!', ',': ',', '.': '.', '?': '?', '!': '!'}
BEFORE = (('mpb', 'm'), ('kɡ', 'ŋ'), ('ɲʨʥ', 'ɲ'), ('ntdɾz', 'n'))        # ん の音は、すぐ後の音で変わる


def phonemes(kana: str) -> str:
    """1 語の片仮名を、モデルの音の記号にする。"""
    out: list[str] = []
    for i, c in enumerate(kana):
        if c in SMALL and i and kana[i - 1] in KANA:
            head = re.sub('[aiɯɨeo]$', '', KANA[kana[i - 1]])
            if kana[i - 1] == 'ウ':
                head = 'β'
            elif kana[i - 1] in 'クグ':
                head += 'ᵝ'
            elif kana[i - 1] in 'テデ' or kana[i - 1] in 'フツ' and c in 'ィュョ':        # ティ、フィ、フュ
                head += 'ʲ' if c in 'ィュョ' else ''
            out[-1] = head + SMALL[c]
        elif c in SMALL:
            out.append(SMALL[c])
        elif c == 'ー':
            out.append('ː')
        elif c == 'ッ':
            out.append('ʔ')
        elif c == 'ン':
            after = KANA.get(kana[i + 1], ' ')[0] if i + 1 < len(kana) else ' '
            out.append(next((n for heads, n in BEFORE if after in heads), 'ɴ'))
        elif c in KANA:
            out.append(KANA[c])
    return ''.join(out)


def long(kana: str) -> str:
    """読みがなの長い音を、話すときの形にする（セイシキ → セーシキ、コウイ → コーイ）。"""
    return re.sub(r'(?<=[エケセテネヘメレゲゼデベペ])イ|(?<=[オコソトノホモヨロゴゾドボポョ])ウ|(?<=[ウクスツヌフムユルグズブプュ])ウ', 'ー', kana)


def reading(raw: str) -> list[tuple[str, str]]:
    """文を語に分け、[(片仮名の読み, 後ろの区切り)] にする。asr/app_terms の書き方の印（[用語|よみ]、{言葉|よみ}）があれば、その言葉は書いてある読みにする。"""
    import pyopenjtalk
    plain, marks, last = '', [], 0
    for m in MARK.finditer(raw):
        plain += raw[last:m.start()]
        word = m[2].split('/')[0]
        marks.append((len(plain), len(plain) + len(word), long(kata(m[3]))))
        plain, last = plain + word, m.end()
    plain += raw[last:]
    words, at, out = pyopenjtalk.run_frontend(plain), 0, []
    for w in words:
        a, z = at, at + len(w['string'])
        at = z
        mark = next((x for x in marks if x[0] < z and a < x[1]), None)
        kana = re.sub('[^ァ-ヴー]', '', w['pron'])
        if mark:
            if a > mark[0]:                       # 1 つの言葉が 2 語に分かれたときの、後ろの語
                continue
            if a < mark[0] or z > mark[1] and sound(mark[2]) not in sound(kana):
                raise ValueError(f'印の言葉が、ほかの字と 1 語になりました: {w["string"]}（{plain}）')
            kana = mark[2] if z <= mark[1] else kana
        if kana:
            out.append((kana, ''))
        elif out and w['string'] in STOPS:
            out[-1] = (out[-1][0], STOPS[w['string']])
    return out


def spelled(words: list[tuple[str, str]]) -> str:
    """語の間は空ける。つまる音で終わる語（手伝っ + て）だけは続ける。"""
    out = ''.join(phonemes(k) + stop + ('' if k.endswith('ッ') and not stop else ' ') for k, stop in words).strip()
    return out if out[-1:] in set(STOPS.values()) else out + '.'


class OpenVoice:
    def __init__(self, folder: str = 'kokoro', threads: int = 4):
        import onnxruntime as ort

        from asr.ja_compare import get
        for name in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
            if not os.path.exists(f'{folder}/{name}'):
                get(FILES + name, f'{folder}/{name}')
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.net = ort.InferenceSession(folder + '/kokoro-v1.0.onnx', so, providers=['CPUExecutionProvider'])
        self.styles = np.load(folder + '/voices-v1.0.bin')

    def style(self, k: int) -> np.ndarray:
        """k 番目（0〜SPEAKERS-1）の話し手。"""
        a, b = ([(a, a) for a in VOICES] + [(a, b) for i, a in enumerate(VOICES) for b in VOICES[i + 1:]])[k]
        return (self.styles[a] + self.styles[b]) / 2

    def say(self, words: list[tuple[str, str]], who: int, speed: float = 1.0, pitch: float = 1.0) -> np.ndarray:
        """16 kHz の音。pitch = 声の高さ（と、のどの大きさ）を何倍にするか。長さは speed だけで決まる。"""
        from scipy.signal import resample
        ids = [IDS[c] for c in spelled(words)][:508]
        style = self.style(who)[len(ids) - 1].astype(np.float32)
        x = self.net.run(None, {'tokens': np.array([[0, *ids, 0]], np.int64), 'style': style, 'speed': np.array([speed / pitch], np.float32)})[0].ravel()
        return resample(x, round(len(x) * SR / RATE / pitch)).astype(np.float32)
