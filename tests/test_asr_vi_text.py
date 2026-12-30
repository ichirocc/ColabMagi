"""ベトナム語の比べ方（asr/vi_text.py）: 書き方の違いは誤りにせず、語・字の記号・声調の誤りを分けて数える。"""
import random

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


def test_sounds_leave_out_those_the_voice_rule_was_fitted_on():
    """物音の選び方: 規則の重みを決めるのに使った音と、人の声が入る種類の街の音は入らない。毎回同じ音になる。"""
    from asr import vi_app
    rows = [{'source': 'ESC-50', 'file': f'noise/esc50/1-{i}-A-3.flac'} for i in range(300)]
    rows += [{'source': 'UrbanSound8K', 'file': f'noise/urbansound8k/{i}-{i % 10}-0-0.flac'} for i in range(1500)]
    rows += [{'source': 'WHAM! noise', 'file': f'noise/wham/{i}.flac'} for i in range(500)]
    got = vi_app.choose(rows)
    assert got == vi_app.choose(rows) and len(got) == len(set(got))
    street = [f for f in got if 'urban' in f]
    assert len(street) == 400 and not [f for f in street if f.split('-')[1] in ('2', '9')]
    g = random.Random(3)
    used = set(g.sample([r['file'] for r in rows if r['source'] == 'UrbanSound8K'], 300)) | set(g.sample([r['file'] for r in rows if 'WHAM' in r['source']], 150))
    assert not used & set(got) and 100 < sum('esc50' in f for f in got) < 200
