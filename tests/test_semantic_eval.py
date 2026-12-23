"""COMET・判定役 LLM の昇格条件（ユーザー 2026-12-20 選択: 本番より有意に悪ければ昇格しない・測れなければ止めない）。
COMET の組み直し実装は公式 unbabel-comet 2.2.7 と同じ値になることを CPU で確認済み（4 文: 0.92468, 0.72981, 0.95436, 0.97277 が一致）。"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402
import semantic_eval as SE  # noqa: E402

GATE = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))['stat_eval']['blind_promotion_gate']


def test_rules_enable_both_guards():
    sem = GATE['semantic']
    assert sem['enabled'] and sem['comet_guard'] and sem['judge_guard']
    assert sem['judge_model'] == 'Qwen/Qwen2.5-7B-Instruct'


def test_bootstrap_detects_drop_and_equal():
    c = [0.80 + 0.001 * (i % 7) for i in range(400)]
    b = [x + 0.01 for x in c]
    s = SE.paired_bootstrap_mean(c, b, n_boot=300)
    assert s['delta'] < 0 and s['p_two_sided'] < 0.05 and not SE.comet_guard(s)
    s2 = SE.paired_bootstrap_mean(c, list(c), n_boot=300)
    assert s2['delta'] == 0 and SE.comet_guard(s2)
    up = SE.paired_bootstrap_mean(b, c, n_boot=300)
    assert up['delta'] > 0 and SE.comet_guard(up)  # 上がるのは止めない


def test_sign_test_and_judge_guard():
    assert SE.sign_test(0, 0) == 1.0
    assert SE.sign_test(5, 5) == 1.0
    assert SE.sign_test(2, 15) < 0.05
    assert not SE.judge_guard({'wins': 2, 'losses': 15, 'p_sign': SE.sign_test(2, 15)})
    assert SE.judge_guard({'wins': 15, 'losses': 2, 'p_sign': SE.sign_test(15, 2)})  # 候補が勝つのは止めない
    assert SE.judge_guard({'wins': 6, 'losses': 9, 'p_sign': SE.sign_test(6, 9)})


def test_verdict_uses_both_orders():
    assert SE.judge_verdict(0.9, 0.8) == 1
    assert SE.judge_verdict(0.1, 0.2) == -1
    assert SE.judge_verdict(0.9, 0.1) == 0  # 順番で答えが変わる＝位置の偏り→引き分け


def test_judge_pairs_only_differing():
    items = [{'_i': i, 'sl': 'ja', 'tl': 'vi', 'src': str(i)} for i in range(4)]
    out = SE.judge_pairs(items, ['a', 'b  c', '', 'x'], ['a', 'b c', 'z', 'y'], 10)
    assert [x['_i'] for x in out] == [3]
    many = SE.judge_pairs([dict(it, _i=i) for i, it in enumerate(items * 5)], ['p'] * 20, ['q'] * 20, 7)
    assert len(many) == 7


def test_spec_and_guards_untested_means_not_blocked():
    fl = ([{'sl': 'ja', 'tl': 'vi', 'src': 's1', 'ref': 'r1'}, {'sl': 'vi', 'tl': 'ja', 'src': 's2', 'ref': 'r2'}], ['c1', 'c2'], ['b1', 'b2'])
    cr = ([{'sl': 'ja', 'tl': 'ne', 'src': 'k', 'ref': 'kr'}], ['kc'], ['kb'])
    bl = ([{'sl': 'ne', 'tl': 'ja', 'src': 'n0', 'category': 'x'}, {'sl': 'ne', 'tl': 'ja', 'src': 'n1', 'ref': 'nr', 'category': 'x'}],
          ['same', 'cand'], ['same', 'base'], [True, True], [True, False], [0, 1])
    spec = P._semantic_spec(GATE, fl, cr, bl)
    assert len(spec['comet_sets']['general']['src']) == 2 and spec['comet_sets']['blind_ref']['src'] == ['n1']
    assert sorted(x['set'] for x in spec['judge_items']) == ['blind', 'care_ref']  # 訳が同じ Blind 0 は聞かない
    bj = [x for x in spec['judge_items'] if x['set'] == 'blind'][0]
    assert bj['cand'] == 'cand' and bj['rule_cand'] and not bj['rule_base']
    g = P._semantic_guards({'comet': None, 'judge': None, 'errors': ['x']}, GATE)
    assert g['ok'] and 'COMET 未測定' in g['notes']
    bad = {'comet': {'general': {'n': 100, 'delta': -0.01, 'p_two_sided': 0.001}},
           'judge': {'wins': 1, 'losses': 20, 'p_sign': SE.sign_test(1, 20)}}
    g2 = P._semantic_guards(bad, GATE)
    assert not g2['ok'] and len(g2['fails']) == 2


def test_round_score_counts_semantic():
    base = {'promoted': False, 'promotion_reason': '昇格見送り: a → x', 'candidate_blind': {}, 'baseline_blind': {}}
    good = dict(base, semantic={'comet': {'general': {'delta': 0.01}}, 'judge': {'wins': 10, 'losses': 2}})
    assert P.gate_round_score(good) > P.gate_round_score(base)


def test_sparsemax():
    """COMET の層混合に使う sparsemax。"""
    import pytest
    torch = pytest.importorskip('torch')
    assert torch.allclose(SE._sparsemax(torch.tensor([1.0, 1.0])), torch.tensor([0.5, 0.5]))
    assert torch.allclose(SE._sparsemax(torch.tensor([3.0, 0.0, -1.0])), torch.tensor([1.0, 0.0, 0.0]))


def test_fresh_and_meaning_are_reference_only(monkeypatch, tmp_path):
    """まっさらな問題と「意味の誤りだけ」の数は参考表示。合否に使う部分・errors に混ざらず、まっさらな問題の文は結果に残らない。"""
    import pytest
    pytest.importorskip('torch')

    class Comet:
        def __init__(self, **k):
            pass

        def score(self, src, mt, ref, bs=32):
            return [0.9 if 'good' in m else 0.1 for m in mt]

    class J:
        max_memory = {'cpu': 'all'}

        def __init__(self, *_a):
            pass

        def prob_first(self, prompts, bs=8):
            return [0.9 if 'good' in p.split('Translation A')[1].split('Translation B')[0] else 0.1 for p in prompts]

        def prob_yes(self, prompts, bs=8):
            if any('BOOM' in p for p in prompts):
                raise RuntimeError('boom')
            return [0.9 if 'WRONG' in p else 0.1 for p in prompts]
    monkeypatch.setattr(SE, 'CometScorer', Comet)
    monkeypatch.setattr(SE, 'Judge', J)
    cr = ([{'sl': 'ja', 'tl': 'ne', 'src': 'k1', 'ref': 'r'}, {'sl': 'ja', 'tl': 'ne', 'src': 'k2', 'ref': 'r'}],
          ['good', 'x WRONG'], ['y WRONG', 'good'])
    fresh_items = [{'id': 'fj-0', 'set': 'owner', 'sl': 'ja', 'tl': 'vi', 'src': 'SECRET', 'ref': None},
                   {'id': 'fj-1', 'set': 'owner', 'sl': 'ne', 'tl': 'ja', 'src': 'SECRET2', 'ref': 'rr'}]
    spec = P._semantic_spec(GATE, None, cr, None, fresh=(fresh_items, ['good', 'good'], ['z', 'z']))
    assert 'fresh' not in spec['comet_sets'] and all(x['set'] == 'care_ref' for x in spec['judge_items'])
    assert len(spec['comet_sets_ref']['fresh']['src']) == 1 and len(spec['judge_items_ref']) == 2 and spec['judge_meaning']
    out = str(tmp_path / 'o.json')
    res = SE.run(dict(spec, out=out))
    assert res['errors'] == [] and (res['judge']['wins'], res['judge']['losses']) == (1, 1)
    assert (res['judge']['meaning']['wins'], res['judge']['meaning']['losses']) == (1, 1)
    assert res['ref']['judge']['wins'] == 2 and res['ref']['judge']['meaning']['both_right'] == 2 and res['ref']['judge']['by_set'] == {'owner': {'wins': 2, 'losses': 0, 'ties': 0}}
    assert 'SECRET' not in json.dumps(res['ref'])
    early = json.load(open(out))  # 参考表示の前に本体の結果を書いてある（時間切れでも残る）
    assert early['judge']['wins'] == 1 and early['ref']['judge'] is None
    g = P._semantic_guards(res, GATE)
    assert g['ok'] and not g['fails']
    # 参考表示が失敗しても、本体の結果と errors は変わらない
    bad = P._semantic_spec(GATE, None, cr, None, fresh=([dict(fresh_items[0], src='BOOM')], ['good'], ['z']))
    r2 = SE.run(bad)
    assert r2['errors'] == [] and r2['judge']['wins'] == 1 and r2['ref']['errors']


def test_timeout_during_reference_part_keeps_main_result(monkeypatch, tmp_path):
    import subprocess

    def fake_run(cmd, env=None, timeout=None, check=None):
        spec = json.load(open(cmd[-1], encoding='utf-8'))
        if spec['n_boot'] == 1:
            json.dump({'comet': {}, 'judge': {'wins': 3, 'losses': 1, 'p_sign': 1.0}, 'errors': []}, open(spec['out'], 'w'))
        raise subprocess.TimeoutExpired(cmd, timeout)
    monkeypatch.setattr(subprocess, 'run', fake_run)
    assert P._run_semantic_eval(str(tmp_path), {'n_boot': 1}, 5)['judge']['wins'] == 3
    assert P._run_semantic_eval(str(tmp_path), {'n_boot': 2}, 5)['errors'] == ['timeout 5s']


def test_fresh_chrf_summary_has_no_text():
    sb = P._import_sacrebleu()
    items = [{'sl': 'ja', 'tl': 'ne', 'src': 'SECRET', 'ref': 'म घर जान्छु'}, {'sl': 'ja', 'tl': 'vi', 'src': 'SECRET', 'ref': None}] * 3
    s = P._fresh_judge_chrf(sb, items, ['म घर जान्छु', 'a'] * 3, ['अर्को कुरा', 'b'] * 3, ['ja->ne', 'ja->vi'], n_boot=20)
    assert s['n'] == 6 and s['n_ref'] == 3 and s['delta_overall'] > 0 and s['n_by_dir'] == {'ja->ne': 3, 'ja->vi': 3}
    assert 'SECRET' not in json.dumps(s) and list(s['delta_by_dir']) == ['ja->ne']
