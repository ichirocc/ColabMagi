import json

from asr import vi_train as v


def test_numbers_are_spelt_as_they_are_said():
    assert v.written('89 21 25 15 35.000 10 năm') == 'TÁM MƯƠI CHÍN HAI MƯƠI MỐT HAI MƯƠI LĂM MƯỜI LĂM BA MƯƠI LĂM NGHÌN MƯỜI NĂM'
    assert v.written('1945 205 12,5') == 'MỘT NGHÌN CHÍN TRĂM BỐN MƯƠI LĂM HAI TRĂM LINH NĂM MƯỜI HAI PHẨY NĂM'
    assert v.misspelt(['TÁM MƯỜI CHÍN', 'MƯỜI CHÍN', 'HAI MƯƠI']) == 1


def test_written_form():
    assert v.written('Uống 2 viên, sáng.') == 'UỐNG HAI VIÊN SÁNG'


def test_judge():
    ok = {'care': {'old': 14., 'new': 12., 'spread': [-2.5, -1.5]}, 'read': {'old': 8., 'new': 8.2}, 'dialect': {'old': 10., 'new': 9.}, 'silence': {'old': 9, 'new': 9}, 'spelt': {'old': 3, 'new': 6}}
    assert v.judge(ok) == []
    assert len(v.judge({**ok, 'care': {'old': 14., 'new': 13.9, 'spread': [-.4, .2]}, 'read': {'old': 8., 'new': 8.4}, 'silence': {'old': 9, 'new': 10}, 'spelt': {'old': 3, 'new': 25}})) == 4


def test_spread_of_errors():
    a, b = [(2, 10)] * 50, [(1, 10)] * 50
    assert v.spread(a, b) == [-10., -10.] and v.rate(a) == 20.


def test_kernel(tmp_path, monkeypatch):
    monkeypatch.setenv('KAGGLE_USERNAME', 'someone')
    v.kernel(str(tmp_path), 'abc', True)
    assert "'--short'" in (tmp_path / 'entry.py').read_text(encoding='utf-8')
    assert json.loads((tmp_path / 'kernel-metadata.json').read_text())['enable_gpu']


def test_learning_ends_with_the_steps_or_the_time():
    assert v.progress(50, 100, 10., 0., 0.) == .5
    assert v.progress(10, 100, 60., 0., 100.) == .6
    assert v.progress(10, 100, 200., 0., 100.) == 1. == v.progress(0, 100, 11., 10., 8.)
