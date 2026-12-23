"""ベトナム語の比べ方（asr/vi_text.py）: 書き方の違いは誤りにせず、語・字の記号・声調の誤りを分けて数える。"""
from asr import vi_text as V


def test_spelling_differences_are_not_errors():
    for a, b in (('Huyết áp 135 trên 80.', 'huyết áp một trăm ba mươi lăm trên tám mươi'), ('Hoà bình', 'hòa bình'), ('kỹ thuật', 'kĩ thuật'),
                 ('38,5 độ', 'ba mươi tám phẩy năm độ'), ('1.200 đồng', 'một ngàn hai trăm đồng'), ('năm 2021', 'năm hai nghìn không trăm hai mốt'),
                 ('105 viên', 'một trăm lẻ năm viên'), ('uống 24 viên', 'uống hai mươi tư viên'), ('50%', 'năm mươi phần trăm')):
        assert V.norm(a) == V.norm(b), (a, b)
        assert V.numbers(a) == V.numbers(b)


def test_errors_by_kind():
    e = V.errors('mẹ tôi bị ốm nặng', 'me tôi bị om lắm rồi')
    assert e == {'n': 5, 'wrong': 1, 'marks': 1, 'tone': 1, 'missing': 0, 'extra': 1}, e
    assert V.errors('một hai ba bốn', 'một bốn')['missing'] == 2


def test_wrong_number_is_seen():
    assert V.numbers('huyết áp 135 trên 80') != V.numbers('huyết áp 153 trên 80')
    assert V.numbers('năm nay tôi không đi') == []                                            # 年・いいえは数ではない
