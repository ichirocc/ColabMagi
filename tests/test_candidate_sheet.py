"""候補を判定へ渡すときの 1 枚（tools/candidate_sheet.py）: 終わっていない組、本番から始まった重み、元のモデルを測っていない回を見のがさない。"""
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import candidate_sheet as C  # noqa: E402


def _put(out, rid, variants, points, base=True):
    row = lambda c: {f: {'mean': {'general': c}, 'fatal': 0, 'right': 0} for f in ('train', 'app')}
    res = {n: {'diff': {f: {'general': p} for f in ('train', 'app')}, 'mx': {}, 'score': p, 'plain': p} for n, p in points.items()}
    (out / rid).mkdir(parents=True)
    (out / rid / 'result.json').write_text(json.dumps({'run': {'id': rid, 'variants': variants}, 'result': {'p2': res, 'mix': res},
                                                       'ref': {'production': row(50.0), **({C.T.BASE: row(52.0)} if base else {})}}))


def test_sheet_shows_the_base_and_where_the_weights_come_from(tmp_path):
    _put(tmp_path, 'w1', [{'name': 'a', 'init': 'new'}], {'a': 3.0})
    _put(tmp_path, 'w2', [{'name': 'b', 'init': 'w1/a'}, {'name': 'old', 'init': C.PROD}], {'b': 2.5, 'old': 1.0})
    _put(tmp_path, 'v1', [{'name': 'm', 'mix': [['w2/b', .5], ['w2/old', .5]]}], {'m': 4.0}, base=False)
    kinds = {'neg ne->ja': [10, 9], 'neg ja->ne': [10, 10], 'self ne->ja': [5, 5]}
    (tmp_path / 'own_rows.json').write_text(json.dumps({'ふつうの量': {'made': {'who.jsonl': kinds}, 'used': {'who.jsonl': 22}}}))
    got = '\n'.join(C.sheet(str(tmp_path)))
    assert 'v1/m: 本番との差 +4.00 | 元のモデルとの差 測っていない' in got and '重みの元: v1/m ← w2/b ＋ w2/old\n   ⚠️ 元のモデル以外から始まっています: adapter_production_current' in got
    assert 'w1/a: 本番との差 +3.00 | 元のモデルとの差 総合 +1.00 一般文 +1.00\n   重みの元: w1/a ← 元のモデル\n' in got   # 前のコードの結果でも、物差しから出す
    assert 'w2/old: 本番との差 +1.00 | 元のモデルとの差 総合 -1.00 一般文 -1.00 ⚠️ 元のモデルより悪い' in got
    assert 'who.jsonl: 25 行のうち 22 行を学習に使用。型: neg 19、self 5' in got


def test_sheet_shows_the_person_mistakes_beside_production(tmp_path):
    _put(tmp_path, 'w1', [{'name': 'a'}, {'name': 'b'}], {'a': 1.0, 'b': 0.5})
    p = tmp_path / 'w1' / 'result.json'
    x = json.loads(p.read_text())
    x['ref']['production'] = {f: {**d, 'me': 7, 'other': 0, 'lost': 1} for f, d in x['ref']['production'].items()}
    x['result']['mix']['a'] |= {'before': 1.4, 'who': {'train': {'me': 10, 'other': 1, 'lost': 1}, 'app': {'me': 11, 'other': 0, 'lost': 1}}}
    p.write_text(json.dumps(x))
    got = '\n'.join(C.sheet(str(tmp_path)))
    assert '   前の式の点 +1.40 | 足した私 10.5（7）、足したほかの人 0.5（0）、落とした私 1（1）\n   重みの元: w1/a' in got
    assert got.count('前の式の点') == 1   # 数えていない回（前のコードの結果）には出さない


def test_a_training_thrown_away_is_not_in_the_order(tmp_path):
    _put(tmp_path, 'w1', [{'name': 'a'}], {'a': 1.0})
    _put(tmp_path, 'w2', [{'name': 'same', 'init': 'w1/a'}, {'name': 'weak', 'init': 'w1/a', 'scale': 0.9}, {'name': 'new', 'init': 'w1/a'}], {'same': 1.0, 'weak': 1.0, 'new': 1.5})
    got = '\n'.join(C.sheet(str(tmp_path)))   # 印の無い、前のコードの結果
    assert '始めの重みのままの条件 1 個（順位に入れない）: w2/same。' in got and 'w2/same:' not in got and 'w2/weak:' in got and 'w2/new:' in got


def test_no_order_is_given_while_a_run_is_unfinished(tmp_path):
    _put(tmp_path, 'w1', [{'name': 'a'}, {'name': 'cut'}], {'a': 1.0})
    with pytest.raises(SystemExit, match='w1: cut'):
        C.sheet(str(tmp_path))
    got = '\n'.join(C.sheet(str(tmp_path), partial=True))
    assert '終わっていない組: w1: cut' in got and 'w1/a' in got
    x = json.loads((tmp_path / 'w1' / 'result.json').read_text())
    x['run']['variants'].pop()
    (tmp_path / 'w1' / 'result.json').write_text(json.dumps(x))
    (tmp_path / 'unfinished.json').write_text('{"w2": ["（点がありません）"]}')   # 計画にあるのに、始まらなかった run
    with pytest.raises(SystemExit, match='w2'):
        C.sheet(str(tmp_path))
