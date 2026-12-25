"""新しい判定の問題の検査・採点・分け方（文はここで作ったもの）。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import new_gate_questions as N  # noqa: E402
import new_main as M  # noqa: E402


def q(i, src='窓を 2 つ閉めました。', ref='दुईवटा झ्याल बन्द गरें।', must=('झ्याल', '2|दुई'), never=('खोल',), **k):
    return {'id': i, 'sl': 'ja', 'tl': 'ne', 'src': src, 'ref': ref, 'category': 'x', 'must': list(must), 'never': list(never), **k}


def test_errors_accept_other_digits_and_find_the_reverse():
    assert N.errors(q('a'), '२ वटा झ्याल लगाएँ।') == []
    assert N.errors(q('a'), 'दुईवटा झ्याल खोलें।') == ['never0']
    assert N.errors(q('a'), '3 वटा ढोका लगाएँ।') == ['must0', 'must1']
    assert N.errors(q('a'), '') == ['empty']
    assert 'script' in N.errors(q('a'), '窓 झ्याल 2')


def test_repeating_is_a_fault_only_when_the_source_does_not_repeat():
    k = dict(must=['धन्यवाद'], never=[])
    assert N.errors(q('a', src='どうもどうもどうも。', **k), 'धन्यवाद ' * 4) == []
    assert N.errors(q('a', src='どうも。', **k), 'धन्यवाद ' * 4) == ['repetition']
    assert N.errors(q('a', src='どうもどうもどうも。', **k), 'धन्यवाद ' * 30) == ['repetition']


def test_faults():
    assert N.faults(q('a')) == []
    assert N.faults(q('a', must=['(']))[0] == '正規表現が読めない'
    assert '何にでも合う語がある' in N.faults(q('a', must=['झ्याल|']))
    assert N.faults(q('a', ref='ढोका 2')) == ['ref が must0 で落ちる']
    assert N.faults(q('a', must=[])) == ['must がない']


def test_check_drops_same_id_and_near_sentences():
    rows = [q('a'), q('a', src='庭の花に水をやった。'), q('b', src='窓を 2 つ閉めましたね。'), q('c', src='夕方から雨になるそうです。')]
    good, bad = N.check(rows)
    assert [r['id'] for r in good] == ['a', 'c'] and bad['id が重なる'] == ['a'] and bad['問題どうしが似ている'] == ['b']


def test_check_drops_training_sentences(tmp_path):
    p = tmp_path / 't.jsonl'
    p.write_text(json.dumps({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '窓を 2 つ閉めました', 'target': 'क'}, ensure_ascii=False) + '\n', encoding='utf-8')
    good, bad = N.check([q('a'), q('c', src='夕方から雨になるそうです。', ref='साँझ झ्याल 2')], train=[str(p)])
    assert [r['id'] for r in good] == ['c'] and bad['学習の文と似ている'] == ['a']


def test_split_and_compare():
    rows = [q(f'n{i}') for i in range(40)]
    ok, ng = 'दुईवटा झ्याल', 'ढोका'
    base = {r['id']: ng if i < 20 else ok for i, r in enumerate(rows)}
    f, p = N.split(rows, base, 10)
    assert len(f) == 10 and len(p) == 10 and all(base[r['id']] == ng for r in f)
    assert N.split(list(reversed(rows)), base, 10)[0] == list(reversed(f))   # 並び順で選ばれる問題は変わらない
    cand = dict(base, **{f[0]['id']: ok, f[1]['id']: ok, p[0]['id']: ng})
    rows10 = f + p
    r = N.compare(rows10, base, cand)
    assert (r['fixed'], r['broken'], r['net'], r['p'], r['ok']) == (2, 1, 1, 1.0, False) and (r['base_wrong'], r['base_right']) == (10, 10)
    assert N.compare(rows10, base, base)['net'] == 0 and not N.compare(rows10, base, base)['ok']
    assert N.compare(rows10, base, {k: ok for k in base})['ok']
    with pytest.raises(AssertionError):
        N.split(rows, base, 21)


def test_a_direction_that_gets_worse_fails():
    a = [q(f'a{i}') for i in range(30)]
    b = [q(f'b{i}', sl='vi') for i in range(10)]
    ok, ng = 'दुईवटा झ्याल', 'ढोका'
    v = N.verdict(a + b, [ok] * 30 + [ng] * 10, [ng] * 30 + [ok] * 10)
    assert v['net'] == 20 and v['p'] < 0.05 and v['worse_dirs'] == ['vi->ne'] and not v['ok']
    assert N.verdict(a, ['दुईवटा झ्याल खोलें'] * 30, [ng] * 30)['reversed'] == {'candidate': 30, 'baseline': 0}


def test_sign_p():
    assert M.sign_p(0, 0) == 1.0 and M.sign_p(5, 0) == 0.0625 and M.sign_p(30, 10) < 0.01


def test_questions_go_to_the_measuring_job_and_stay_out_of_training(tmp_path):
    import shutil
    import reboot_v2_pipeline as P
    import store
    import phone_gap_cpu as Q
    shutil.copy(os.path.join(os.path.dirname(P.__file__), 'reboot_v2_rules.json'), tmp_path)
    N.write(str(tmp_path / P.NEW_MAIN_FILE), [q('nb1'), q('nb2', src='夕方から雨になるそうです。')])
    zero = {k: 0 for k in Q.SETS}
    assert Q.load_items(str(tmp_path), zero) == []
    items = Q.load_items(str(tmp_path), {**zero, 'newq': 10})
    assert [x['id'] for x in items] == ['nb1', 'nb2']
    out = tmp_path / 'o.jsonl'
    N.write(str(out), [{'id': x['id'], 'pred': x['row']['ref']} for x in items])
    assert N.outputs(str(out), [x['row'] for x in items])['nb1'] == q('a')['ref']
    assert P._distill_too_similar('ja', '夕方から雨になるそうですね。', P._distill_bench_index(str(tmp_path), {}))
    assert ('ja', 'ne', '夕方から雨になるそうです。') in P.leak_keys_for_annealing(str(tmp_path), {})
    assert all(store._match(P.NEW_MAIN_FILE, p) for p in (store.PULL_PATTERNS, store.SIDE_PATTERNS, store.KEEP_PATTERNS))
