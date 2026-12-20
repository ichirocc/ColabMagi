"""賢い強化ラウンド: 判定の落ち方 → 次の重点（錨の量・弱い方向・落ちた分野）、最良の候補の保持と巻き戻し、続ける/止める判断。"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import reboot_v2_pipeline as P  # noqa: E402
import run_stage as R  # noqa: E402

REP = {'promoted': False,
       'promotion_reason': '昇格見送り: 統計基準未達(p=0.28, 純増-4, 退行率0.33%) / FLORES-200 chrF++ 劣化検知(-0.56) → personal_lora.gguf を安全保護',
       'candidate_blind': {'critical_errs': 0}, 'baseline_blind': {'critical_errs': 0},
       'mcnemar_blind': {'net_gain': -4},
       'flores_200_devtest': {'delta_overall': -0.56, 'delta_by_dir': {'ja->ne': -0.82, 'ne->ja': -0.01, 'ja->vi': 0.1, 'vi->ja': -0.65}},
       'care_ref_200': {'delta_overall': 0.31}}


def _work(tmp_path):
    rules = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    (tmp_path / 'reboot_v2_rules.json').write_text(json.dumps(rules, ensure_ascii=False), encoding='utf-8')
    fails = {'rows': [
        {'set': 'blind', 'change': 'regressed', 'cand_errs': ['sem:t1_numbers'], 'dir': 'ne->ja'},
        {'set': 'blind', 'change': 'regressed', 'cand_errs': ['sem:t1_numbers'], 'dir': 'ne->ja'},
        {'set': 'blind', 'change': 'regressed', 'cand_errs': ['sem:t3_symptoms'], 'dir': 'ne->ja'},
        {'set': 'dev', 'change': 'regressed', 'cand_errs': ['sem:t2_dates'], 'dir': 'ne->ja'},
    ]}
    rep_name = rules['pipeline']['stat_eval_report_json']
    (tmp_path / rep_name.replace('.json', '_failures.json')).write_text(json.dumps(fails), encoding='utf-8')
    return rules


def test_plan_from_last_gate(tmp_path, monkeypatch):
    rules = _work(tmp_path)
    monkeypatch.setattr(P, '_load_rules_cfg', lambda wd: rules)
    plan = P.plan_next_distill_round(str(tmp_path), REP)
    assert plan['anchor_n'] == 800 and plan['anchor_dirs'] == ['ja->ne', 'ne->ja', 'vi->ja']
    assert plan['focus_domains'] == ['t1_numbers', 't3_symptoms']  # Dev の落ちは重点にしない
    assert plan['score'] == [-2, 0, -4, -0.25]
    assert json.load(open(tmp_path / P.DISTILL_FOCUS_FILE, encoding='utf-8'))['focus_domains'] == plan['focus_domains']


def test_focus_rows_pick_training_rows_of_failed_domain():
    cfg = {'semantic_weakness_rules': [{'sl': 'ne', 'tl': 'ja', 'domain': 't3_symptoms', 'src_any': ['पिप']},
                                       {'sl': 'ne', 'tl': 'ja', 'domain': 't2_dates', 'src_any': ['महिना']}]}
    rows = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'खुट्टामा पिप आयो।', 'target': '足に膿が出ました。'},
            {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'यो महिना', 'target': '今月'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'पिप', 'target': 'x'}]
    assert [r['target'] for r in P._focus_rows_for_domains(rows, cfg, ['t3_symptoms'])] == ['足に膿が出ました。']


def test_best_tracking_and_restore(tmp_path):
    (tmp_path / 'adapter_reboot_v2').mkdir()
    (tmp_path / 'adapter_reboot_v2' / 'adapter_config.json').write_text('A')
    rd = {'rounds': 0}
    R._track_best(str(tmp_path), rd, [-2, 0, -4, -0.25])
    assert rd['best']['round'] == 0 and rd['last_is_best']
    (tmp_path / 'adapter_reboot_v2' / 'adapter_config.json').write_text('B')  # ラウンド 1 の候補
    rd['rounds'] = 1
    R._track_best(str(tmp_path), rd, [-3, 0, -6, -0.4])  # 悪化
    assert rd['no_improve'] == 1 and not rd['last_is_best']
    R._restore_best_if_worse(str(tmp_path), rd)
    assert (tmp_path / 'adapter_reboot_v2' / 'adapter_config.json').read_text() == 'A'
    R._track_best(str(tmp_path), rd, [-1, 0, 2, 0.1])  # 改善 → 最良を更新
    assert rd['best']['score'] == [-1, 0, 2, 0.1] and rd['no_improve'] == 0


def test_want_next_round_uses_plan_and_stops_when_stuck():
    cfg = {'distill': {'rounds': {'enabled': True, 'max_rounds': 3, 'min_new_cpo': 30, 'max_no_improve': 2}}}
    plan = {'anchor_dirs': ['ja->ne'], 'focus_domains': [], 'reasons': ['x']}
    assert R._want_next_round(cfg, {'rounds': 0}, {'self_cpo_added': 13}, False, plan)  # CPO が少なくても重点があれば続ける
    assert not R._want_next_round(cfg, {'rounds': 0}, {'self_cpo_added': 13}, False, {'anchor_dirs': [], 'focus_domains': []})
    assert not R._want_next_round(cfg, {'rounds': 1, 'no_improve': 2}, {'self_cpo_added': 99}, False, plan)
    assert not R._want_next_round(cfg, {'rounds': 3}, {'self_cpo_added': 99}, False, plan)
    assert not R._want_next_round(cfg, {'rounds': 0}, {'self_cpo_added': 99}, True, plan)


def test_first_round_from_production(tmp_path):
    for n, t in (('adapter_reboot_v2', 'V4'), ('adapter_production_current', 'PROD')):
        (tmp_path / n).mkdir()
        (tmp_path / n / 'adapter_config.json').write_text(t)
    cfg = {'distill': {'rounds': {'first_round_from_production': True}}}
    rd = {'rounds': 0}
    R._maybe_start_from_production(str(tmp_path), rd, cfg)
    assert (tmp_path / 'adapter_reboot_v2' / 'adapter_config.json').read_text() == 'PROD' and rd['started_from_production']
    (tmp_path / 'adapter_reboot_v2' / 'adapter_config.json').write_text('R1')
    rd['rounds'] = 1
    R._maybe_start_from_production(str(tmp_path), rd, cfg)  # 2 回目以降は何もしない
    assert (tmp_path / 'adapter_reboot_v2' / 'adapter_config.json').read_text() == 'R1'


def test_round_with_only_annealing_adopted_still_goes_to_gate():
    import importlib, os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
    rs = importlib.import_module('run_stage')
    assert not rs.round_changed_weights({'cpo_adopted': False, 'opsd_adopted': False})
    assert rs.round_changed_weights({'cpo_adopted': False, 'opsd_adopted': False, 'annealing_adopted': True})
    assert rs.round_changed_weights({'opsd_adopted': True})
