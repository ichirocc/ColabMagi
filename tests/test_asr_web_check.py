from asr import web_check as w


def test_keeps_only_captions_that_look_spoken():
    assert w.usable('今日はいい天気ですね', 2.5)
    assert not any(w.usable(t, 2.5) for t in ('[音楽]きょうはいいてんき', '今日はABCの日です', '東京都議会議員選挙')) and not w.usable('今日はいい天気ですね', 20)


def test_times_and_pick():
    assert w.times('abc-def-00001-00000150-00000400') == (1.5, 4.) and w.times('x') is None
    t = {f'v-{i:05d}-{i * 300:08d}-{i * 300 + 250:08d}': '今日はいい天気ですね' for i in range(40)}
    assert len(w.pick(t)) == w.PER and w.pick({}) == []


def test_report(tmp_path, capsys):
    (tmp_path / 'a.json').write_text('[{"video":"a","sec":3,"v4":[1,10,true],"v5":[0,10,true]},{"video":"b","sec":3,"v4":[9,10,true],"v5":[9,10,false]}]')
    w.report([str(tmp_path / 'a.json')])
    assert '全部 45.00%' in capsys.readouterr().out
