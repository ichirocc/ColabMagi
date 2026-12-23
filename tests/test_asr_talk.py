"""本物の話し声の学習データ作り（asr/talk_data.py）の、選び方と捨て方。"""
import os
import sys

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
    assert td.verdict(text + ' १०', text, 3, ok) == '数字'
    assert td.verdict(text + ' x', text, 3, ok) == '書けない文字'
    assert td.verdict('हो', 'हो', 9, ok) == '速さ' == td.verdict(text, text, 0.5, ok)
