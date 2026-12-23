"""学習を途中で止めるかどうかの判断。検証の誤り率の並びと、今の区切りの進み具合だけで決める（依存なし）。

学習率は、始めの 1 割で上がり、そのあと終わりへ向けて下がっていく。山にいるあいだは誤りが一時的に増えたり横ばいになったりするのがふつうで、
下がり始めてから伸びることが多い。全 24 層を学習率 1e-4 で学ぶときに、山の途中で「崩れた」「頭打ち」と早合点しないようにする。
幅は、最良の誤り率に対する割合で決める（誤りが 25% のモデルでは +10 点・+4 点・0.3 点、9% のモデルでは +3.6 点・+1.4 点・0.1 点）。
"""
from __future__ import annotations


NEAR = 1.02  # 仕上げの段で「誤差の内」とみなす幅（最良との比）。この内なら、長く学んだ重みに入れ替える（train_asr.py）


def verdict(hist: list, prog: float, best: float | None = None, finishing: bool = False) -> str | None:
    """hist = 今の区切り（今の層の数での学習）の検証の誤り率を古い順に。prog = この区切りの進み具合（0〜1）。best = これまでの最良（前の区切りも含む）。
    finishing = 仕上げの段。この検証に出ない所（介護の言葉・「何も書かない」音）も学ぶので、横ばいでは止めない。ただし、半分を過ぎて
    3 回続けて最良より NEAR 倍を超えて悪ければ、最良の重みはもう入れ替わらない見込みなので、そこで終える
    （12-23: 1 段目は最良が 800 歩目、採った重みが 1,600 歩目なのに、4,872 歩まで学んだ。2 段目は最良の 1,600 歩あとに「崩れた」と数えた）。
    'DIVERGED' = 崩れた / 'PLATEAU' = 頭打ち / None = 続ける"""
    if finishing and prog >= 0.5 and len(hist) >= 4 and min(hist[-3:]) > NEAR * min(hist):
        return 'PLATEAU'
    if len(hist) >= 3:
        now = min(hist[-3:])  # 直近 3 回のうち、いちばん良い回でもこれより悪ければ
        if best is not None and now > 1.4 * best:
            return 'DIVERGED'
        if len(hist) >= 4 and now > min(hist[:-3]) * (1.4 if prog < 0.35 else 1.16):
            return 'DIVERGED'
    if not finishing and prog >= 0.6 and len(hist) >= 8 and min(hist[-6:]) > 0.988 * min(hist[:-6]):
        return 'PLATEAU'
    return None
