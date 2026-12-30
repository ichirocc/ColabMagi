"""文に合う言葉を選ぶ統計（asr/ja_context.py）の材料の選び方。"""
from asr import ja_context as c
from asr.ja_terms import SETS, sentences


def test_staff_sentences_near_the_tests_are_left_out():
    words, tested = c.terms(), [s for name in SETS for s, _, _ in sentences(name)]
    learnt, everything = c.staff(), c.staff(everything=True)
    assert 500 < len(learnt) < len(everything) and set(learnt) < set(everything)
    near = {p for s in tested for p in c.places(s, words)}
    assert all(not c.places(s, words) & near for s in learnt)


def test_every_staff_sentence_is_one_clean_line():
    rows = c.staff(everything=True)
    assert len(rows) == len(set(rows))
    assert all(5 <= len(s) <= 60 and s[-1] in '。？' and '|' not in s for s in rows)


def test_web_lines_become_sentences(tmp_path):
    (tmp_path / 'w').write_text('清拭をします。清拭をします。「はい」\nhttp://example.com を見てください\nABCDEFG hijk\n今日は、 いい天気ですね!また来ます。\n', encoding='utf-8')
    assert list(c.clean(str(tmp_path / 'w'))) == ['清拭をします。', '今日は、いい天気ですね!', 'また来ます。']


def test_care_sentences_have_a_limit_per_term(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'CARE_CAP', 2)
    (tmp_path / 'w').write_text('\n'.join([f'清拭を{i}回しました。' for i in range(5)] + ['清拭と褥瘡の話です。', '今日は晴れです。']), encoding='utf-8')
    assert list(c.care(str(tmp_path / 'w'))) == ['清拭を0回しました。', '清拭を1回しました。', '清拭と褥瘡の話です。']
