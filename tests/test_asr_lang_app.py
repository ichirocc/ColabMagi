"""asr/lang_app.py: 真ん中のマイクの決め方が、アプリ（Recognizer.parakeetFirstInDual と nepaliFirstInDual）と同じに働くか。作った数字だけを使う。"""
import json

import pytest

pytest.importorskip('numpy')
from asr import lang_app as la  # noqa: E402

NOW = 'J(-0.16)+N(-0.5)+W?'      # いまのアプリの決まり


def clip(**more) -> dict:
    """日本語のモデルが不確か、ネパール語のモデルも何も書かず、Whisper は日本語と言う 1 本。"""
    return {'set': 'ja_conv', 'id': 'a', 'dur': 3.0, 'n': 0, 'd': 0, 'ms': [100, 200, 1000], 'voiced': 2.0, 'ja_sure': False, 'ja_score': -0.9, 'ja_chars': 5,
            'ne_chars': 0, 'ne_score': 0.0, 'whisper': 'ja', 'whisper_ja': 'ja', **more}


def test_sure_japanese_is_taken_at_once():
    assert la.decide(clip(ja_sure=True, ja_score=-0.1), NOW) == ('ja', 100)


def test_nepali_model_is_asked_when_japanese_is_not_quite_sure():
    r = clip(ja_sure=True, ja_score=-0.2)
    assert la.decide(r, NOW) == ('ja', 300)                                      # 何も書かなければ、今までどおり日本語
    assert la.decide({**r, 'ne_chars': 9, 'ne_score': -0.2}, NOW) == ('ne', 300)
    assert la.decide({**r, 'ne_chars': 9, 'ne_score': -0.6}, NOW) == ('ja', 300)  # 点数の低い文は、その場では受け取らない


def test_whisper_decides_the_rest():
    assert la.decide(clip(ja_chars=0), NOW) == ('', 300)                          # どちらも何も書かなければ、そこで終わる
    low = clip(ne_chars=9, ne_score=-0.6)
    assert la.decide({**low, 'whisper': 'ne'}, NOW) == ('ne', 1300)               # Whisper もネパール語と言えば、その文を使う
    assert la.decide(low, NOW) == ('ja', 1300)


def test_report_shows_what_moving_the_lines_does(tmp_path, capsys):
    rows = [clip(id=str(i), set=s, ne_chars=9, ne_score=-0.05 * i) for s in (*la.NE_SETS, *la.JA_SETS, *la.NO_SETS) for i in range(14)]
    (tmp_path / 's0.json').write_text(json.dumps(rows))
    la.report([str(tmp_path / 's0.json')], str(tmp_path / 'out.json'))
    table = capsys.readouterr().out.split('その場で受け取る線を変えると')[1]
    share = [float(x.split('ja_conv ')[1].split('%')[0]) for x in table.splitlines() if x.startswith('  -')]
    first = share[:len(share) // 2]                                               # 線を選ぶ半分。線が高いほど、受け取る文は減る
    assert first == sorted(first, reverse=True) and first[0] == 100 and first[-1] < 60
