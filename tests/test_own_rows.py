"""自分で書いた行が学習のデータから消えたら、学習の前に止まる（runner/own_rows.py）。"""
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'runner'), os.path.join(ROOT, 'pipeline')]
import own_rows as O  # noqa: E402
import tpu_train as T  # noqa: E402

CFG = {'data_prep': {'human_general': {'enabled': True, 'first': ['who.jsonl', 'talk.jsonl']}}, 'pipeline': {'train_phase1_jsonl': 'p1.jsonl'}}


def _row(i, sl='ne', tl='ja', **x):
    return {'src_lang': sl, 'tgt_lang': tl, 'source': f'文 {i}', 'target': f'訳 {i}', 'domain': 'own', **x}


def _write(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


@pytest.fixture
def made(tmp_path):
    """who = 2 種類 × 2 方向 × 20 行、talk = 種類なし 40 行。学習のファイルには全部入っている。"""
    work, out = tmp_path / 'work', tmp_path / 'out'
    work.mkdir(), out.mkdir()
    who = [_row(f'{k}{a}{i}', a, b, kind=k) for k in ('neg', 'self') for a, b in (('ne', 'ja'), ('ja', 'ne')) for i in range(20)]
    talk = [_row(f't{i}') for i in range(40)]
    _write(work / 'who.jsonl', who)
    _write(work / 'talk.jsonl', talk)
    return work, out, who, talk


def _count(work, out, left):
    _write(out / 'p1.jsonl', left + [_row(f'ほか{i}') for i in range(5)])
    return O.save(str(work), CFG, str(out))


def test_nothing_is_said_when_every_row_is_there(made, capsys):
    work, out, who, talk = made
    _count(work, out, [{**r, 'source': r['source'].replace('1', '１')} for r in who] + talk)   # 全角の数字は、パイプラインが半角にそろえる
    x = O.check(str(out), {})
    assert x['used'] == {'who.jsonl': 80, 'talk.jsonl': 40} and '落ちた行' not in capsys.readouterr().out


def test_stops_when_one_kind_disappears_in_one_direction(made):
    """[12-30・12-31] 全体では 1 割しか減っていなくても、1 つの種類・1 つの向きで消えていれば止まる。"""
    work, out, who, talk = made
    _count(work, out, [r for r in who if (r['kind'], r['src_lang']) != ('neg', 'ne')] + who[:8] + talk)
    with pytest.raises(SystemExit, match='who.jsonl neg ne->ja: 20 行のうち 8 行しか') as e:
        O.check(str(out), {})
    assert 'self' not in str(e.value) and 'talk' not in str(e.value) and '文 neg' not in str(e.value)   # 文は出さない
    assert O.lost(json.loads((out / O.NAME).read_text()), ok={'who.jsonl neg ne->ja': 12}) == []         # 理由が分かっている分は通す
    assert O.lost(json.loads((out / O.NAME).read_text()), ok={'who.jsonl neg ne->ja': 9})                # それより多く落ちたら止まる


def test_stops_when_a_little_is_lost_everywhere(made):
    """どの種類も 2 行までしか落ちていなくても、向きの合計で 1 割を超えたら止まる。"""
    work, out, who, talk = made
    many = [_row(f'{k}{i}', kind=f'k{k}') for k in range(10) for i in range(8)]
    _write(work / 'who.jsonl', many)
    _count(work, out, [r for i, r in enumerate(many) if i % 8 > 1] + talk)
    with pytest.raises(SystemExit, match='who.jsonl ne->ja: 合わせて 80 行のうち 60 行しか'):
        O.check(str(out), {})


def test_stops_when_the_file_is_missing(made):
    work, out, who, talk = made
    os.remove(work / 'talk.jsonl')
    _count(work, out, who)
    with pytest.raises(SystemExit, match='talk.jsonl: 材料のファイルがありません'):
        O.check(str(out), {})


def test_rows_like_the_gate_questions_may_go_and_are_only_counted_together(made, capsys):
    """判定の問に似て外れた行では止まらない。何の種類が外れたかは出さない（どの型の問があるかが分かるため）。"""
    work, out, who, talk = made
    before = _count(work, out, who + talk)
    _write(out / 'p1.jsonl', [r for r in who if r['kind'] != 'neg'] + talk)   # similar.py が書き直したあと
    O.save(str(work), CFG, str(out), before)
    O.check(str(out), {})
    said = capsys.readouterr().out
    assert '判定の問に似た 40 行を外して 40 行' in said and 'neg' not in said


def test_training_does_not_start_until_the_rows_are_back(made, tmp_path, monkeypatch):
    """prepare: 行が消えていれば止まり、やり直しても（データが残っていても）通らない。計画に理由を書けば通る。"""
    work, out, who, talk = made
    plan = {'big_rows': 9}
    for k, d in (('WORK', work), ('OUT', tmp_path / 'o'), ('TMP', tmp_path), ('HF', tmp_path / 'hf'), ('BUILD', tmp_path / 'b'), ('BIG', tmp_path / 'g')):
        monkeypatch.setattr(T, k, str(d))
    monkeypatch.setattr(T, 'read_plan', lambda root=None: plan)
    monkeypatch.setattr(T, 'download', lambda *a: None)
    cfg = {**CFG, 'pipeline': {**CFG['pipeline'], 'val_jsonl_name': 'val.jsonl'}}
    cfg['data_prep'] = {**cfg['data_prep'], 'opus_sources': {}}   # 公開の対訳は受け取らない
    monkeypatch.setattr(T, 'write_rules', lambda big: cfg)
    _write(work / 'pivot_human_alt_ja_vi.jsonl', [])
    builds = []

    def build(w, x, d):
        builds.append(os.path.basename(d))
        _write(type(work)(d) / 'p1.jsonl', (who if d.endswith('g') else who[:5] + who[20:]) + talk)   # ふつうの量のほうだけ、ne->ja の neg が 15 行落ちる
        _write(type(work)(d) / 'val.jsonl', [])
    monkeypatch.setitem(sys.modules, 'reboot_v2_pipeline', __import__('types').SimpleNamespace(prepare_reboot_v1_data=build, _norm_digits=lambda t: t))
    monkeypatch.setattr(T.subprocess, 'run', lambda *a, **k: None)
    for _ in range(2):
        with pytest.raises(SystemExit, match='ふつうの量.*学習しません'):
            T.prepare()
        assert not (tmp_path / 'prepared').exists()
    assert builds == ['g', 'b']
    plan['own_lost_ok'] = {'who.jsonl neg ne->ja': 15}
    T.prepare()
    assert (tmp_path / 'prepared').exists() and set(json.loads((tmp_path / 'o' / O.NAME).read_text())) == {'方向ごとに 9 行', 'ふつうの量'}
