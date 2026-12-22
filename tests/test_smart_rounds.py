"""賢い強化ラウンド: 判定の落ち方 → 次の重点（錨の量・弱い方向・落ちた分野）、最良の候補の保持と巻き戻し、続ける/止める判断。"""
import json
import os
import sys

import pytest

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


def _round_dirs(tmp_path, **weights):
    for n, t in weights.items():
        (tmp_path / n).mkdir(exist_ok=True)
        (tmp_path / n / 'adapter_config.json').write_text('{}')
        (tmp_path / n / 'adapter_model.safetensors').write_text(t)
    return lambda n: (tmp_path / n / 'adapter_model.safetensors').read_text()


def test_round_after_promotion_starts_from_the_new_production(tmp_path):
    """昇格のあとのラウンドが、昇格前の古い「最良」（12/20 のラウンド 1）から始まっていた不具合。"""
    w = _round_dirs(tmp_path, adapter_reboot_v2='R7', adapter_reboot_v2_best='R1', adapter_production_current='R6=本番')
    rd = {'rounds': 7, 'best': {'score': [-1, 0, 0, 0.144], 'round': 1, 'label': 'ラウンド 1'}, 'no_improve': 5, 'last_is_best': False}
    assert R._sync_best_with_production(str(tmp_path), rd, P)
    R._restore_best_if_worse(str(tmp_path), rd)
    assert w('adapter_reboot_v2') == w('adapter_reboot_v2_best') == 'R6=本番' and rd['best']['label'] == R.PROD_LABEL and rd['no_improve'] == 0
    # 本番が同じまま: 良い候補ができたら、次はそこから始める
    (tmp_path / 'adapter_reboot_v2' / 'adapter_model.safetensors').write_text('R8')
    R._track_best(str(tmp_path), rd, [-1, 0, 3, 0.5])
    assert not R._sync_best_with_production(str(tmp_path), rd, P) and w('adapter_reboot_v2_best') == 'R8' and rd['last_is_best']
    # 回数の上限は本番が新しくなってから数える。最良を更新してあと 1 条件だけなら、新しい CPO が少なくても続ける
    cfg = {'distill': {'rounds': {'enabled': True, 'max_rounds': 3, 'min_new_cpo': 30, 'max_no_improve': 2}}}
    mine = {'self_cpo_added': 0}
    assert rd['since'] == 7 and R._want_next_round(cfg, {**rd, 'rounds': 8}, mine, False)
    assert not R._want_next_round(cfg, {**rd, 'rounds': 10}, mine, False)
    assert not R._want_next_round(cfg, {**rd, 'rounds': 8, 'last_is_best': False}, mine, False)
    assert not R._want_next_round(cfg, {**rd, 'rounds': 8, 'best': {**rd['best'], 'score': [-2, 0, 3, 0.5]}}, mine, False)


def test_first_round_after_full_training_keeps_the_trained_candidate_as_best(tmp_path):
    w = _round_dirs(tmp_path, adapter_reboot_v2='学習直後', adapter_reboot_v2_best='学習直後', adapter_production_current='本番')
    rd = {'rounds': 0, 'best': {'score': [-2, 0, 0, 0.0], 'round': 0, 'label': '学習直後'}, 'last_is_best': True}
    assert not R._sync_best_with_production(str(tmp_path), rd, P) and w('adapter_reboot_v2_best') == '学習直後' and rd['prod_sig']


def test_start_strength_only_for_the_named_production(tmp_path, monkeypatch):
    import lora_strength as LS
    baked = []
    monkeypatch.setattr(LS, 'bake', lambda d, s: baked.append((os.path.basename(d), s)))
    _round_dirs(tmp_path, adapter_reboot_v2='x', adapter_production_current='本番')
    rd = {'rounds': 7, 'last_is_best': False}
    R._sync_best_with_production(str(tmp_path), rd, P)
    cfg = {'training': {'lora_strength': {'round_start': {'production_sig': rd['prod_sig'], 'strength': 0.8}}}}
    assert R._weaken_start(str(tmp_path), rd, cfg) == 0.8 and baked == [('adapter_reboot_v2', 0.8)]
    assert R._weaken_start(str(tmp_path), {**rd, 'prod_sig': '次の本番'}, cfg) == 1.0  # 下げた重みから育てた本番は、もう下げない
    assert R._weaken_start(str(tmp_path), {**rd, 'last_is_best': True}, cfg) == 1.0  # 良い候補から続けるラウンドでは下げない
    assert R._weaken_start(str(tmp_path), {**rd, 'best': {'label': 'ラウンド 8'}}, cfg) == 1.0
    assert R._weaken_start(str(tmp_path), rd, {}) == 1.0 and len(baked) == 1


def test_forgotten_rows_come_back_with_weights_untouched(tmp_path):
    """いまの重みで損失が本番より大きくなった行だけを、差の大きい順・方向を交互に選ぶ。重みは元のまま。"""
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=2))
    model = get_peft_model(base, LoraConfig(r=4, target_modules=['q_proj', 'v_proj', 'mlp.down_proj'], task_type='CAUSAL_LM'))
    rows = [{'src_lang': a, 'tgt_lang': b, 'source': f's{i}', 'target': f't{i}'} for i, (a, b) in enumerate([('ne', 'ja'), ('ja', 'vi')] * 6)]
    ids = {f's{i}': [3 + i, 20 + i, 40 + i] for i in range(12)}

    def tok_fn(r, is_train=True, phase_parity=0):
        assert is_train is False  # 用語集を落とす癖は、損失を比べるときは使わない
        x = ids[r['source']]
        return {'input_ids': x, 'attention_mask': [1] * 3, 'labels': [-100, *x[1:]]}
    # 本番 = 今の重みから、奇数番目の行の正解だけ当てやすくしたもの（数歩だけ学習）
    start = {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05)
    col = lambda fs: {k: torch.tensor([f[k] for f in fs]) for k in ('input_ids', 'attention_mask', 'labels')}
    for _ in range(30):
        model(**col([tok_fn(rows[i], is_train=False) for i in (1, 2, 3)])).loss.backward()
        opt.step()
        opt.zero_grad()
    save_file({k: v.contiguous() for k, v in get_peft_model_state_dict(model).items()}, str(tmp_path / 'adapter_model.safetensors'))
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, start)
    model.train()
    got = P._forgotten_rows(model, rows + [rows[2]], str(tmp_path), tok_fn, col, {'max_rows': 3, 'min_gap': 0.3, 'max_tokens': 12}, False, False,
                            leak_keys={('ja', 'vi', 's1')})
    assert {r['source'] for r in got[:2]} == {'s2', 's3'} and all(r['source'] != 's1' for r in got)  # 評価と重なる行は使わない
    assert got[0]['src_lang'] != got[1]['src_lang'] and len(got) <= 3 and set(got[0]) == {'src_lang', 'tgt_lang', 'source', 'target'}
    now = get_peft_model_state_dict(model)
    assert all(torch.equal(now[k], start[k]) for k in start) and model.training
    assert P._forgotten_rows(model, rows, str(tmp_path / 'none'), tok_fn, col, {'max_rows': 3}, False, False) == []


def test_recover_step_is_on_in_rules():
    rules = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    rc = rules['training']['phase4_annealing']['recover']
    assert rc['enabled'] and 0 < rc['max_rows'] <= 3000 and rc['min_gap'] > 0
