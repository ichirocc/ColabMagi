"""本物の話し声の学習データ作り（asr/talk_data.py）の、選び方と捨て方。"""
import os
import sys

import pytest

pytest.importorskip('soundfile')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import talk_data as td  # noqa: E402


def name(v, at, sec):
    return f'ne/{v}__U__S1---{at:08.3f}-{at + sec:08.3f}.wav', sec


def test_even_over_videos_and_time():
    names = [name('long', i * 20, 5) for i in range(100)] + [name('short', i * 20, 5) for i in range(3)] + [name('long', 5000, 15)]
    got = td.choose(names[::-1], 10)
    assert len(got) == 13 and sum('short' in n for n in got) == 3
    at = [float(n.split('---')[1].split('-')[0]) for n in got if 'long' in n]
    assert at == sorted(at) and at[0] < 200 and at[-1] > 1800 and max(at) < 5000       # 全体に広がり、長すぎるものは選ばない


def test_whole_videos_are_held_out():
    names = [name(f'v{i}', at, 5)[0] for i in range(300) for at in (0, 50)]
    out = {td.video(n) for n in names if td.held_out(n)}
    assert 10 < len(out) < 45
    assert not out & {td.video(n) for n in names if not td.held_out(n)}


def test_which_texts_are_used():
    ok = lambda t: 'x' not in t  # noqa: E731
    text = 'म आज बिहान बजार गएको थिएँ'
    assert td.verdict(text, text, 3, ok) == ''
    assert td.verdict(text, 'म आज बिहान बजार गाको थिएँ', 3, ok) == ''
    assert td.verdict(text, 'म भोलि घर गाको छु', 3, ok) == '食い違い'
    assert td.verdict('', text, 3, ok) == '何も書かなかった'
    assert td.verdict(text + ' १०', text, 3, ok) == '数の食い違い'
    assert td.verdict('आज पच्चिस जना आए', 'आज २५ जना आए', 3, ok) == ''                     # 書き方が違うだけで、同じ数
    assert td.verdict('आज पच्चिस जना आए', 'आज २६ जना आए', 3, ok) == '数の食い違い'
    assert td.verdict(text + ' x', text, 3, ok) == '書けない文字'
    assert td.verdict('हो', 'हो', 9, ok) == '速さ' == td.verdict(text, text, 0.5, ok)


def test_short_replies_between_pauses():
    np = pytest.importorskip('numpy')
    rng, sr = np.random.default_rng(0), td.pd.SR

    def sound(parts):
        """(語の数, 後ろの静かな秒) → 音と、語の時刻（1 語 0.4 秒）。"""
        x, words, t = [], [], 0.0
        for n, quiet in parts:
            x += [rng.standard_normal(int(0.4 * n * sr)) * 0.2, rng.standard_normal(int(quiet * sr)) * 0.0005]
            words += [('क' * (len(words) + k + 3), t + 0.4 * k + 0.05, t + 0.4 * k + 0.3) for k in range(n)]
            t += 0.4 * n + quiet
        return np.concatenate(x).astype(np.float32), words
    x, words = sound([(2, 0.4), (12, 0.3), (1, 0.1), (3, 0.0)])
    text = ' '.join(w for w, _, _ in words)
    got = td.pieces(x, words, text)
    assert [t.split() for _, t in got] == [[w for w, _, _ in words[:2]], [w for w, _, _ in words[14:]]]      # 12 語の所は 3.5 秒より長い。0.1 秒の間では切らない
    assert abs(len(got[0][0]) / sr - 1.0) < 0.03                                                              # 0.8 秒の声と、間の半分
    differ = [*words[:1], ('खखखख', *words[1][1:]), *words[2:]]
    assert [t for _, t in td.pieces(x, differ, text)] == [got[1][1]]                                          # 2 つの出力が違う所は使わない
    assert td.pieces(*sound([(3, 0.0)]), text) == []                                                          # 間が無い
