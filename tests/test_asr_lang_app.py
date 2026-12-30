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


def test_short_replies_are_heard_by_both_models():
    rule = 'J(-0.16)+S(-0.06,0.25)+N(-0.5)+W?'
    r = clip(ja_sure=True, ja_score=-0.1, voiced=0.6, ne_chars=4, ne_score=-0.3)
    assert la.decide(r, NOW) == ('ja', 100) and la.decide(r, rule) == ('ne', 300)
    assert la.decide({**r, 'ne_score': -0.4}, rule) == ('ja', 300)                 # 日本語よりずっと点数が低い
    assert la.decide({**r, 'ne_chars': 0, 'ne_score': 0.0}, rule) == ('ja', 300)   # 何も書かない
    assert la.decide({**r, 'ja_score': -0.05}, rule) == ('ja', 100)                # はっきりした日本語には、聞き足さない
    assert la.decide({**r, 'voiced': 1.3}, rule) == ('ja', 100)
    for other in (clip(), clip(ja_chars=0), clip(ja_sure=True, ja_score=-0.2, ne_chars=9, ne_score=-0.2)):
        assert la.decide(other, rule) == la.decide(other, NOW)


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


def test_real_conversation_is_added_and_can_be_measured_alone(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    sf = pytest.importorskip('soundfile')
    ev, real, tone = tmp_path / 'ja', tmp_path / 'real', (3000 * np.sin(np.arange(32000) / 20)).astype('<i2')
    for d in (ev, real):
        d.mkdir()
    sf.write(ev / 'a.wav', tone, 16000)
    (ev / 'list.jsonl').write_text('\n'.join(json.dumps({'set': s, 'wav': 'a.wav', 'dur': 2.0}) for s in ('noise', 'conv')))
    tone.tofile(real / 'x.s16')
    (real / 'list.json').write_text(json.dumps([{'file': 'x.s16', 'kind': k, 'ref': 'आज, ठीक छ।', 'dur': d} for k, d in (('talk', 2.0), ('talk', 27.5), ('read', 2.0), ('talk', 2.0))]))

    def care_only(shard, out, rl):
        import os
        os.makedirs(out)
        tone.astype('<f4').tofile(f'{out}/c.f32')
        json.dump([{'files': [f'{out}/c.f32'], 'id': '7', 'set': 'fleurs', 'ref': 'ठीक', 'dur': 2.0}], open(f'{out}/list.json', 'w'))
    monkeypatch.setattr(la.whisper_app, 'prep', care_only)
    got = lambda out: [(r['set'], r['ref']) for r in json.load(open(tmp_path / out / 'list.json'))]  # noqa: E731
    la.prep('0/1', str(tmp_path / 'all'), '', str(ev), True, str(real))
    assert sorted({s for s, _ in got('all')} - {'neloud'}) == ['fleurs', 'ja_conv', 'ja_noise', 'nefrag', 'talk']      # neloud は、番号で半分だけに作る
    la.prep('0/1', str(tmp_path / 'talk'), '', str(ev), True, str(real), 'talk number')
    assert got('talk') == [('talk', 'आज ठीक छ')] * 2                              # 句読点を外し、27 秒を超えるものと読み上げは入れない
    assert len((tmp_path / 'talk' / 'list.txt').read_text().split()) == 2
