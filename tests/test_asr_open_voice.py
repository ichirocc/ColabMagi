"""asr/open_voice.py: 学習に使ってよい機械の声に渡す、音の記号と読み。"""
import pytest

pytest.importorskip('numpy')

from asr.open_voice import IDS, KANA, SMALL, long, phonemes, reading, spelled      # noqa: E402


def test_sounds_as_the_model_learnt_them():
    said = {'キョー': 'kʲoː', 'シュクベン': 'ɕɨkɯbeɴ', 'ナンベン': 'nambeɴ', 'センニュー': 'seɲɲɨː', 'インゲ': 'iŋɡe', 'シンタイ': 'ɕintai', 'テツダッ': 'teʦɨdaʔ',
            'ウィンドー': 'βindoː', 'パーティー': 'paːtʲiː', 'フィット': 'ɸʲiʔto', 'ファン': 'ɸaɴ', 'チェック': 'ʨeʔkɯ', 'ジャグチ': 'ʥaɡɯʨi', 'ギャク': 'ɡʲakɯ'}
    assert {k: phonemes(k) for k in said} == said


def test_every_symbol_is_known_to_the_model():
    kana = [a + b for a in KANA for b in ('', *SMALL, 'ー', 'ッ', 'ン')]
    assert set(''.join(map(phonemes, kana))) <= set(IDS)


def test_long_sounds():
    assert [long(k) for k in ('セイシキ', 'コウイ', 'ショウドク', 'キュウイン', 'カユイ', 'オウギ')] == ['セーシキ', 'コーイ', 'ショードク', 'キューイン', 'カユイ', 'オーギ']


def test_marked_words_are_read_as_marked():
    pytest.importorskip('pyopenjtalk')
    words = reading('今日は[更衣|こうい]を手伝って、熱を報告してください')
    assert [k for k, _ in words][:4] == ['キョー', 'ワ', 'コーイ', 'ヲ']
    assert spelled(words) == 'kʲoː βa koːi o teʦɨdaʔte, neʦɨ o hoːkokɯ ɕi te kɯdasai.'
