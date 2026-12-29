from asr.ja_other_lang import summary


def test_summary_counts_below_each_line():
    s = summary([-0.1, -0.7, -1.3, -2.5], empty=3)
    assert '字を書いた 4 本、空 3 本' in s
    assert '-0.6: 3' in s and '-1.2: 2' in s and '-2.0: 1' in s


def test_summary_without_text():
    assert summary([], empty=5) == '字を書いた 0 本、空 5 本'
