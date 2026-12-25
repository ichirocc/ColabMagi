"""新しい判定の問題の検査・採点・分け方（文はここで作ったもの）。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import new_gate_questions as N  # noqa: E402


def q(i, src='窓を 2 つ閉めました。', ref='दुईवटा झ्याल बन्द गरें।', must=('झ्याल', '2|दुई'), never=('खोल',), **k):
    return {'id': i, 'sl': 'ja', 'tl': 'ne', 'src': src, 'ref': ref, 'category': 'x', 'must': list(must), 'never': list(never), **k}


def test_errors_accept_other_digits_and_find_the_reverse():
    assert N.errors(q('a'), '२ वटा झ्याल लगाएँ।') == []
    assert N.errors(q('a'), 'दुईवटा झ्याल खोलें।') == ['never0']
    assert N.errors(q('a'), '3 वटा ढोका लगाएँ।') == ['must0', 'must1']
    assert N.errors(q('a'), '') == ['empty']
    assert 'script' in N.errors(q('a'), '窓 झ्याल 2')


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
    r = N.compare(f, p, base, cand)
    assert (r['fixed'], r['broken'], r['net'], r['p']) == (2, 1, 1, 1.0)
    assert N.compare(f, p, base, base)['net'] == 0
    with pytest.raises(AssertionError):
        N.split(rows, base, 21)
    with pytest.raises(AssertionError):
        N.compare(f, p, cand, cand)


def test_sign_p():
    assert N.sign_p(0, 0) == 1.0 and N.sign_p(5, 0) == 0.0625 and N.sign_p(30, 10) < 0.01
