"""Colab で大きな学習を動かす runner/colab_lab.py のうち、成果のまとめ方。"""
import json
import os
import sys
import tarfile

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'runner'))
import colab_lab as L  # noqa: E402
import store  # noqa: E402
import tpu_train as T  # noqa: E402


def _run(out, rid, result):
    """result = {段: {条件: 点}}。条件ごとに、重みのファイルも置く。"""
    names = sorted({n for r in result.values() for n in r})
    for n in names:
        (out / rid / n).mkdir(parents=True)
        (out / rid / n / 'adapter_model.safetensors').write_text(f'{rid}/{n}')
    (out / rid / 'result.json').write_text(json.dumps({'run': {'variants': [{'name': n} for n in names]},
                                                       'result': {ph: {n: {'score': s} for n, s in r.items()} for ph, r in result.items()}}))


def test_keeps_the_best_weights_by_the_last_stage_of_each_condition(tmp_path, monkeypatch):
    out, dst = tmp_path / 'out', tmp_path / 'dst'
    dst.mkdir()
    _run(out, 'r1', {'p2': {'a': 5.0, 'b': 0.5}, 'cpo': {'a': 1.0}})   # a は強化学習で下がった = 最後の点は 1.0。b は強化学習なし
    _run(out, 'r2', {'p1': {'c': 0.8}})
    (out / 'log_r1.txt').write_text('記録')
    for m, k in ((L, 'OUT'), (T, 'OUT')):
        monkeypatch.setattr(m, k, str(out))
    monkeypatch.setattr(T, 'read_plan', lambda root=None: {'keep': 2})
    assert [(rid, name, score) for _, score, rid, name in L.gather(str(dst))] == [('r1', 'a', 1.0), ('r2', 'c', 0.8)]
    assert (dst / 'adapter_try_lab_1.safetensors').read_text() == 'r1/a' and (dst / 'adapter_try_lab_2.safetensors').read_text() == 'r2/c'
    with tarfile.open(dst / L.REPORT) as t:
        assert {'log_r1.txt', 'rank.json', 'unfinished.json', 'r1/result.json', 'r2/result.json'} <= set(t.getnames())
    assert all(store._match(f, store.KEEP_PATTERNS) for f in os.listdir(dst))   # 保管場所に入る名前だけ
    monkeypatch.setattr(T, 'read_plan', lambda root=None: {'keep': 1, 'tag': 'hint'})
    assert [f for f, *_ in L.gather(str(dst))] == ['adapter_try_hint_1.safetensors'] and (dst / 'adapter_try_lab_1.safetensors').exists()   # 前の回の候補は残る


def test_a_run_can_start_from_a_candidate_in_the_store(monkeypatch):
    monkeypatch.setattr(T, 'WORK', '/w')
    monkeypatch.setattr(T, 'OUT', '/o')
    assert T.adapter_path('try:lab_6') == '/w/adapter_try_lab_6.safetensors'
    assert T.adapter_path('adapter_production_current') == '/w/adapter_production_current/adapter_model.safetensors'
    assert T.adapter_path('k5/digits') == '/o/k5/digits/adapter_model.safetensors'


def test_every_file_a_run_reads_is_named():
    v = {'name': 'x', 'init': 'try:lab_7', 'cpo': {'helped': {}, 'kept': True, 'mined': False}}
    assert T.wanted({'variants': [v]}) == ['adapter_try_lab_7.safetensors', T.HINTED, T.KEPT]
    assert T.wanted({'variants': [{'name': 'm', 'mix': [['try:lab_4', 0.5], ['adapter_production_current', 0.5]]}]}) == ['adapter_try_lab_4.safetensors']
    assert T.wanted({'variants': [{'name': 'p', 'init': 'adapter_production_current', 'cpo': None}]}) == []


def test_waits_for_new_material_and_stops_before_the_long_work(tmp_path, monkeypatch):
    run, calls = {'variants': [{'name': 'x', 'cpo': {'kept': True}}]}, []
    monkeypatch.setattr(T, 'WORK', str(tmp_path / 'work'))
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    monkeypatch.setattr(T.time, 'sleep', lambda s: None)
    monkeypatch.setenv('TPU_PACK', 'x')
    (tmp_path / 'work').mkdir()

    def prepare():
        (tmp_path / 'prepared').write_text('0')
        if len(calls) == 3:   # 3 回目に、新しい版が届く
            (tmp_path / 'work' / T.KEPT).write_text('')
    monkeypatch.setattr(T, 'renew', lambda: calls.append(1))
    monkeypatch.setattr(T, 'prepare', prepare)
    prepare()
    T.fetch_wanted(run)
    assert len(calls) == 3
    T.fetch_wanted(run)
    assert len(calls) == 3   # そろっていれば取り直さない
    (tmp_path / 'work' / T.KEPT).unlink()
    monkeypatch.delenv('TPU_PACK')
    with pytest.raises(FileNotFoundError, match=T.KEPT):   # 取り直せない所では、すぐに止まる
        T.fetch_wanted(run)
    assert len(calls) == 3


def test_waits_until_a_file_has_its_new_content(tmp_path, monkeypatch):
    run, calls, p = {'variants': [], 'sha': {T.HINTED: T.hashlib.sha256('新'.encode()).hexdigest()[:12]}}, [], tmp_path / 'work' / T.HINTED
    monkeypatch.setattr(T, 'WORK', str(tmp_path / 'work'))
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    monkeypatch.setattr(T.time, 'sleep', lambda s: None)
    monkeypatch.setenv('TPU_PACK', 'x')
    (tmp_path / 'work').mkdir()

    def prepare():
        (tmp_path / 'prepared').write_text('0')
        p.write_text('新' if len(calls) == 2 else '古')   # 2 回目に、新しい中身が届く
    monkeypatch.setattr(T, 'renew', lambda: calls.append(1))
    monkeypatch.setattr(T, 'prepare', prepare)
    prepare()
    T.fetch_wanted(run)
    assert len(calls) == 2
    p.write_text('古')
    monkeypatch.delenv('TPU_PACK')
    with pytest.raises(FileNotFoundError, match=T.HINTED):
        T.fetch_wanted(run)


def test_a_run_cut_short_still_hands_over_its_finished_conditions(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    _run(out, 'r0', {'mix': {'n': 0.2}})
    _run(out, 'r1', {'cpo': {'a': 1.0}})
    x = json.loads((out / 'r1' / 'result.json').read_text())
    x['run']['variants'].append({'name': 'later'})   # まだ動かしていない条件（点も重みも無い）
    (out / 'r1' / 'result.json').write_text(json.dumps(x))
    (out / 'state.json').write_text(json.dumps({'done': ['r0'], 'failed': {}}))
    (out / 'own_rows.json').write_text('{}')
    monkeypatch.setattr(T, 'OUT', str(out))
    monkeypatch.setattr(T, 'read_plan', lambda root=None: {'runs': [{'id': 'r0'}, {'id': 'r1'}, {'id': 'r2'}]})
    T.partial('r1')
    with tarfile.open(out / 'top.tar') as t:
        assert json.load(t.extractfile('unfinished.json')) == {'r1': ['later'], 'r2': ['（点がありません）']} and 'own_rows.json' in t.getnames()   # 途中の順位だと分かる
        assert {'r0/result.json', 'r1/result.json', 'r1/a/adapter_model.safetensors', 'r0/n/adapter_model.safetensors'} <= set(t.getnames())
        assert not any(n.startswith('r1/later') for n in t.getnames())
