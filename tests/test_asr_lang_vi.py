"""日本語とベトナム語で聞く部分の、言葉の決め方（asr/lang_vi.py の decide）。アプリの変更 asr/app_patches/for_app_vi と同じ決まり。"""
import pytest

pytest.importorskip('numpy')
from asr.lang_vi import APP as LINE, by_sound, decide  # noqa: E402


def part(**k) -> dict:
    """1 つの部分: 日本語のモデルは少しだけ書いて自信が無く、VietASR はベトナム語の文を書き、Whisper はベトナム語とした。時間は日本語 500、VietASR 300、Whisper 2000 ms。"""
    return {'ja_sure': False, 'ja_chars': 4, 'ja_score': -0.9, 'vi_words': 6, 'vi_score': -0.1, 'voiced': 3.0, 'whisper': 'vi', 'ms': [500, 300, 2000], **k}


def test_vietnamese_is_taken_before_whisper():
    assert decide(part(), *LINE) == ('vi', 'vi', 800)
    assert decide(part()) == ('vi', 'vi', 2800)                          # 文だけに使うときは、Whisper が決めてから聞く


def test_sure_japanese_is_never_heard_again():
    assert decide(part(ja_sure=True, ja_score=-0.1, vi_score=-0.01, vi_words=20), *LINE) == ('ja', 'ja', 500)


def test_a_vietnamese_sound_is_heard_again():
    sure = part(ja_sure=True, ja_score=-0.1)
    assert by_sound(part(sounds=0.5, vi_words=1, vi_score=-0.6)) == ('vi', 'vi', 800)       # 日本語の文が確かでなければ 1 語でよい
    assert by_sound(sure | {'sounds': 0.5}) == ('vi', 'vi', 800)
    for weak in ({'vi_words': 2}, {'vi_score': -0.25}):                          # 確かな日本語には、はっきりした文だけが勝つ（なまりのある日本語）
        assert by_sound(sure | {'sounds': 0.5} | weak) == ('ja', 'ja', 800)
    assert by_sound(sure | {'sounds': -1}) == ('ja', 'ja', 500)
    assert by_sound(part(ja_chars=0, vi_words=2, sounds=4)) == decide(part(ja_chars=0, vi_words=2), *LINE)      # 声の無い音は、今までどおり
    assert by_sound(sure | {'sounds': float('nan')}) == ('ja', 'ja', 500)         # 判定の無い版のモデル: 今までどおり


@pytest.mark.parametrize('weak', [{'vi_words': 2}, {'vi_score': -0.31}])
def test_whisper_decides_when_vietnamese_is_short_or_unsure(weak):
    assert decide(part(**weak), *LINE) == ('vi', 'vi', 2800)             # 言葉は Whisper が決め、文は、もう聞いてある VietASR のもの
    assert decide(part(whisper='ja', **weak), *LINE) == ('ja', 'ja', 2800)


def test_nobody_spoke_when_both_models_write_nothing():
    silent = part(ja_chars=0, vi_words=0, vi_score=0.0)
    assert decide(silent, *LINE) == ('', '', 800)
    assert decide(part(ja_chars=0, vi_words=0, voiced=0.5)) == ('', '', 500)      # 短い部分は、日本語のモデルだけで決まる（今までどおり）
    assert decide(part(vi_words=0, vi_score=0.0), *LINE) == ('', '', 2800)        # 日本語のモデルが何か書いたら、Whisper も聞く
