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


def test_material_made_before_is_read_only_when_its_stamp_fits(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setenv('MAGI_INPUT', str(tmp_path))
    d = {'learn': [(np.arange(5, dtype=np.float32) / 7, 'a b'), (np.ones(3, np.float32), 'c')], 'test_silence': [(np.zeros(4), '')], 'pick_talk': []}
    mark = v.stamp(True, 10, 0, v.V2)
    assert v.kept(mark) is None
    v.keep(d, str(tmp_path / v.MATERIAL), mark)
    got = v.kept(mark)
    assert list(got) == list(d)
    for k in d:
        assert [(x.dtype, x.tolist(), t) for x, t in got[k]] == [(x.dtype, x.tolist(), t) for x, t in d[k]]
    assert v.kept(v.stamp(True, 10, 1200, v.V2)) is None and v.kept(v.stamp(False, 10, 0, v.V2)) is None
    assert len({v.stamp(True, 10, 0, v.V2), v.stamp(True, 20, 0, v.V2), v.stamp(True, 10, 0, v.V3)}) == 3


def test_material_kernel_needs_no_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv('KAGGLE_USERNAME', 'someone')
    v.material_kernel(str(tmp_path), 'abc', ['--pieces', '1200'])
    code, meta = (tmp_path / 'entry.py').read_text(encoding='utf-8'), json.loads((tmp_path / 'kernel-metadata.json').read_text())
    assert "'material'" in code and 'import torch' not in code and 'k2' not in code
    assert not meta['enable_gpu'] and meta['dataset_sources'] == ['someone/magi-asr-vi-yodas', 'someone/magi-asr-vi-short']
    v.kernel(str(tmp_path), 'abc', False, True)
    assert json.loads((tmp_path / 'kernel-metadata.json').read_text())['kernel_sources'] == ['someone/magi-asr-vi-material']
    v.kernel(str(tmp_path), 'abc', False)
    assert json.loads((tmp_path / 'kernel-metadata.json').read_text())['kernel_sources'] == []


def test_material_cut_short_or_mixed_is_not_read(tmp_path, monkeypatch):
    import os
    import numpy as np
    monkeypatch.setenv('MAGI_INPUT', str(tmp_path))
    out, mark = str(tmp_path / v.MATERIAL), v.stamp(True, 10, 0, v.V2)
    d = {'learn': [(np.ones(5000, np.float32), 'a'), (np.ones(6000, np.float32), 'b')], 'test_read': [(np.ones(7000, np.float32), 'c')]}
    v.keep(d, out, mark)
    assert v.kept(mark) is not None
    rows = json.load(open(out + '/rows_learn.json'))                     # 一覧だけが別の回の物（長さが合わない）
    json.dump(rows[:1], open(out + '/rows_learn.json', 'w'))
    assert v.kept(mark) is None
    v.keep(d, out, mark)
    os.remove(out + '/audio_test_read.npy')                              # 取り込みが途中で切れて 1 組が無い
    assert v.kept(mark) is None
    v.keep(d, out, mark)
    real = np.lib.format.open_memmap
    def stop(*a, **k):
        raise RuntimeError('途中で止まる')
    monkeypatch.setattr(np.lib.format, 'open_memmap', stop)              # 書き直しの途中で止まったら、前の印は残らない
    try:
        v.keep(d, out, mark)
    except RuntimeError:
        pass
    monkeypatch.setattr(np.lib.format, 'open_memmap', real)
    assert v.kept(mark) is None
