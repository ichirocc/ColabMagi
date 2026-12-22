"""学習を途中で止めるかどうかの判断。検証の誤り率の並びと、今の区切りの進み具合だけで決める（依存なし）。

学習率は、始めの 1 割で上がり、そのあと終わりへ向けて下がっていく。山にいるあいだは誤りが一時的に増えたり横ばいになったりするのがふつうで、
下がり始めてから伸びることが多い。全 24 層を学習率 1e-4 で学ぶときに、山の途中で「崩れた」「頭打ち」と早合点しないようにする。
"""
from __future__ import annotations


def verdict(hist: list, prog: float, best: float | None = None) -> str | None:
    """hist = 今の区切り（今の層の数での学習）の検証の誤り率を古い順に。prog = この区切りの進み具合（0〜1）。best = これまでの最良（前の区切りも含む）。
    'DIVERGED' = 崩れた / 'PLATEAU' = 頭打ち / None = 続ける"""
    if len(hist) >= 3:
        now = min(hist[-3:])  # 直近 3 回のうち、いちばん良い回でもこれより悪ければ
        if best is not None and now > best + 0.10:
            return 'DIVERGED'
        if len(hist) >= 4 and now > min(hist[:-3]) + (0.10 if prog < 0.35 else 0.04):
            return 'DIVERGED'
    if prog >= 0.6 and len(hist) >= 8 and min(hist[-6:]) > min(hist[:-6]) - 0.003:
        return 'PLATEAU'
    return None
