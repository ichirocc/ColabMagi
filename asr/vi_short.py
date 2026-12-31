"""ベトナム語の 1〜3 語の短い声で、公開中の v2 と新しいモデルを比べる（v3 から、公開の前に必ず測る）。文は出さない。数字だけ。

  python -m asr.vi_short --v2 DIR --new DIR --work W

音: FLEURS の test（CC BY 4.0）の読み上げを、語の切れ目で 1〜3 語に切った本物の声（切れ目は元の公開モデルの時刻。比べる 2 つのどちらでもない）と、作った声の無い音。
聞き方はアプリと同じ: 何も書かなかったときだけ「何も書かない」の点から BLANK_LESS を引いて聞き直す（VietAsr.V2_BLANK_LESS、zipformer.rs）。

決まり（12-28、測る前に決めた）: 新しいモデルが、1 語・2 語で何も書かなかった数が v2 より TOL 本を超えて増えず、2 語・3 語の全部正しい割合が v2 より 2 点を超えて
下がらず、声の無い音に文を書いた数が v2 より増えなければ合格。
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

from asr import vi_text
from asr import vi_train as vt

SR, BLANK_LESS, TOL, PIECES, NOISE = 16000, 1.5, 3, 200, 100
PUBLIC = 'https://huggingface.co/zzasdf/viet_iter3_pseudo_label/resolve/main/'


def files(d: str) -> list[str]:
    names = ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')
    for pre in ('', 'VietASR_'):
        f = [f'{d}/{pre}{x}' for x in names]
        if all(os.path.exists(x) for x in f):
            return f
    raise SystemExit(f'{d} にモデルがありません')


class Hear:
    def __init__(self, d: str):
        import sherpa_onnx
        f = files(d)
        make = lambda p: sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f[0], decoder=f[1], joiner=f[2], tokens=f[3], num_threads=4,  # noqa: E731
                                                                        decoding_method='greedy_search', blank_penalty=p)
        self.plain, self.less = make(0.), make(BLANK_LESS)

    def result(self, x: np.ndarray, again: bool = True):
        for r in (self.plain, self.less) if again else (self.plain,):
            s = r.create_stream()
            s.accept_waveform(SR, x)
            r.decode_stream(s)
            if s.result.text.strip():
                break
        return s.result

    def __call__(self, x: np.ndarray) -> list[str]:
        return vi_text.norm(self.result(x).text).split()


def pieces(work: str, cut: Hear) -> list[tuple[np.ndarray, list[str]]]:
    """読み上げのうち、元の公開モデルが正しく書けた文を、語の始まりの時刻で 1〜3 語に切る。"""
    g, out, seen = random.Random(3), [], {'clips': 0, 'text': 0, 'starts': 0}
    for x, text in vt.fleurs('test', work, 10_000):
        seen['clips'] += 1
        ref = vi_text.norm(text).split()
        r = cut.result(x, again=False)
        if vi_text.norm(r.text).split() != ref or len(ref) < 4:
            continue
        seen['text'] += 1
        starts = [t for tok, t in zip(r.tokens, r.timestamps) if tok.startswith((' ', '▁'))]
        if len(starts) != len(ref):
            if seen['text'] <= 3:
                print('語の始まりが合わない', len(ref), len(starts), list(r.tokens)[:12], list(r.timestamps)[:5])
            continue
        seen['starts'] += 1
        n = 1 + len(out) % 3
        i = g.randrange(1, len(ref) - n)                                  # 文の初めと終わりは避ける（前後の声を切りやすい）
        a, b = int((starts[i] - .05) * SR), int((starts[i + n] - .02) * SR)
        out.append((np.concatenate([np.zeros(SR // 4, np.float32), x[a:b], np.zeros(SR // 4, np.float32)]), ref[i:i + n]))
        if len(out) >= 3 * PIECES:
            break
    print('切り出し', seen, '切れ端', len(out))
    if not out:
        raise SystemExit('切れ端が 1 本もできない（測れていない）')
    return out


def main() -> None:
    from asr import augment
    ap = argparse.ArgumentParser()
    ap.add_argument('--v2', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--public', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    clips = pieces(a.work, Hear(a.public))
    rng = np.random.default_rng(11)
    noise = [augment.silence_chunk(rng) for _ in range(NOISE)]
    res = {}
    for name, d in (('v2', a.v2), ('new', a.new)):
        h, r = Hear(d), {}
        for n in (1, 2, 3):
            got = [(h(x), w) for x, w in clips if len(w) == n]
            r[n] = {'n': len(got), 'empty': sum(not g for g, _ in got), 'right': round(100 * sum(g == w for g, w in got) / max(1, len(got)), 1)}
        r['noise'] = sum(bool(h(x)) for x in noise)
        res[name] = r
    v2, new = res['v2'], res['new']
    bad = [f'{n} 語で何も書かない数 {v2[n]["empty"]} → {new[n]["empty"]}' for n in (1, 2) if new[n]['empty'] > v2[n]['empty'] + TOL]
    bad += [f'{n} 語の全部正しい割合 {v2[n]["right"]} → {new[n]["right"]}' for n in (2, 3) if new[n]['right'] < v2[n]['right'] - 2]
    bad += [f'声の無い音に書いた数 {v2["noise"]} → {new["noise"]}'] if new['noise'] > v2['noise'] else []
    print('RESULT', json.dumps({**res, 'bad': bad}, ensure_ascii=False))
    print('✅ 合格' if not bad else '❌ ' + ' / '.join(bad))


if __name__ == '__main__':
    main()
