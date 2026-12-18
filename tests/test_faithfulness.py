"""v2: 数字・禁止の忠実性（学習データの除外基準と CPO 対照ペア）がゲートと同じ基準で動くか。"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402

INV = json.load(open(os.path.join(ROOT, 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))['audit_inversion_rules']


def _gate_fails(sl, tl, src, gen):
    """ゲート（_score_outputs）の num_miss / prohibition_flip 判定を再現。"""
    errs = []
    if re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', gen):
        errs.append('num_miss')
    errs += [ir['reason'] for ir in INV if 'prohibition_flip' in ir['reason'] and P._rule_matches(ir, sl, tl, src, gen)]
    return errs


def test_int_to_kanji():
    assert [P._int_to_kanji(n) for n in (0, 1, 10, 15, 30, 55, 100, 120, 1000, 2026, 10000, 35000)] == \
        ['〇', '一', '十', '十五', '三十', '五十五', '百', '百二十', '千', '二千二十六', '一万', '三万五千']


def test_issue_matches_gate():
    cases = [
        ('ja', 'ne', '3回飲みます。', 'तीन पटक खानुहोस्।'),
        ('ja', 'ne', '3回飲みます。', '3 पटक खानुहोस्।'),
        ('ja', 'ne', 'ここで走ってはいけません。', 'यहाँ दौडनुहोस्।'),
        ('ja', 'ne', 'ここで走ってはいけません。', 'यहाँ नदौडनुहोस्, दौडनु हुँदैन।'),
        ('ja', 'vi', 'ここで走ってはいけません。', 'Hãy chạy ở đây.'),
        ('ja', 'vi', 'ここで走ってはいけません。', 'Không được chạy ở đây.'),
    ]
    for sl, tl, s, t in cases:
        assert bool(P._faithfulness_issue(sl, tl, s, t, INV)) == bool(_gate_fails(sl, tl, s, t)), (s, t)


def test_norm_digits():
    assert P._norm_digits('１２時３０分') == '12時30分'


def test_synthetic_pairs_are_gate_fail_vs_pass():
    rows = [
        {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'ベッドから一人で降りてはいけません。', 'target': 'एक्लै ओछ्यानबाट ओर्लनु हुँदैन।'},
        {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '一人で歩いてはいけません。', 'target': 'Không được đi bộ một mình.'},
        {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'बिहान ८ बजे औषधि खानुहोस्।', 'target': '朝8時に薬を飲んでください。'},
        {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '1日3回飲んでください。', 'target': 'Uống 3 lần một ngày.'},
        {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '熱は37.5度です。', 'target': 'ज्वरो 37.5 डिग्री छ।'},
        {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'こんにちは。', 'target': 'नमस्ते।'},
    ]
    out, counts = P._build_synthetic_cpo_pairs(rows, INV, max_per_kind=10, seed=1)
    kinds = {r['domain'] for r in out}
    assert kinds == {'synth_prohibition_ne', 'synth_prohibition_vi', 'synth_digits_ja_kanji',
                     'synth_digits_vi_dropped', 'synth_digits_ne_dropped', 'synth_prohibition_ne_imperative'}, kinds
    for r in out:
        assert r['chosen'] != r['rejected']
        if r['domain'].startswith('synth_digits_ja'):
            assert re.search(r'[0-9]', r['chosen']) and not re.search(r'[0-9０-９]', r['rejected'])
            continue
        gate_src = r['source'] if 'prohibition' not in r['domain'] else 'ここで走ってはいけません。'
        assert not _gate_fails(r['src_lang'], r['tgt_lang'], gate_src, r['chosen']), r
        assert _gate_fails(r['src_lang'], r['tgt_lang'], gate_src, r['rejected']), r


def test_synthetic_cap_and_exclude():
    rows = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f's{i}', 'target': f'{i+1}回'} for i in range(20)]
    out, counts = P._build_synthetic_cpo_pairs(rows, INV, max_per_kind=5, seed=0, exclude_keys={('ne', 'ja', 's0')})
    assert counts == {'digits_ja_kanji': 5} and all(r['source'] != 's0' for r in out)


def test_ne_prohibition_uses_only_nu_hundaina_as_chosen():
    """v2.2 の方針: 正解は 〜नु हुँदैन。न〜नुहोस् の訳は正解側に使わない。"""
    r = {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '一人で歩いてはいけません。', 'target': 'एक्लै नहिँड्नुहोस्, नगर्नुहोस्।'}
    assert P._synth_contrast_pair(r, INV) is None


def test_input_manifest_detects_change(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'runner'))
    import run_stage as R
    import pytest
    w, b = tmp_path / 'w', tmp_path / 'b'
    w.mkdir(); b.mkdir()
    (w / 'reboot_v2_care_core.jsonl').write_text('a\n')
    R._write_manifest(str(w), str(b))
    R._check_manifest(str(w), str(b), 'train')  # 同じなら通る
    (w / 'reboot_v2_care_core.jsonl').write_text('b\n')
    R._check_manifest(str(w), str(b), 'loop')  # loop/gate は警告のみ
    with pytest.raises(RuntimeError):
        R._check_manifest(str(w), str(b), 'train')


def test_preflight_and_summaries(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'runner'))
    import run_stage as R
    import pytest
    core = tmp_path / 'reboot_v2_care_core.jsonl'
    core.write_text(json.dumps({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'x', 'target': '37.5 डिग्री'}, ensure_ascii=False) + '\n')
    R._preflight_audit(str(tmp_path))
    core.write_text(json.dumps({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'x', 'target': '३७,५ डिग्री'}, ensure_ascii=False) + '\n')
    with pytest.raises(RuntimeError):
        R._preflight_audit(str(tmp_path))
    (tmp_path / 'loop_report_reboot_v2.json').write_text(json.dumps({'best_round': 1, 'history': [
        {'round': 1, 'decision_in': 'init', 'form_fail': 0, 'lora_ctx_fail': 1, 'val_loss': 0.75, 'accepted': True}]}))
    R._print_loop_summary(str(tmp_path))
    R._print_gate_summary({'promoted': False, 'candidate_blind': {'pass_rate': 98.6, 'pass': 1815, 'n': 1841, 'by_direction': {}},
                           'baseline_blind': {'pass_rate': 98.5, 'pass': 1814, 'n': 1841, 'by_direction': {}},
                           'candidate_error_counts': {'prohibition_flip_ne': 2}})


def test_extra_pairs_ne_imperative_and_words():
    out = P._synth_contrast_pairs_extra({'src_lang': 'ja', 'tgt_lang': 'ne',
                                         'source': '一人で移乗してはいけません。必ず2人で',
                                         'target': 'एक्लै सार्नु हुँदैन। सधैं 2 जना मिलेर।'})
    kinds = dict(out)
    assert kinds['prohibition_ne_imperative'] == 'एक्लै नसार्नुहोस्। सधैं 2 जना मिलेर।'
    assert kinds['digits_ne_words'] == 'एक्लै सार्नु हुँदैन। सधैं दुई जना मिलेर।'
    # 小数・時刻・11以上は数詞化しない
    assert P._synth_contrast_pairs_extra({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '36.8度',
                                          'target': '36.8 डिग्री'}) == []


def test_ne_number_words_rule():
    R = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    rule = [x for x in R['semantic_weakness_rules'] if x.get('reason') == 'ne_numword_mismatch'][0]
    m = lambda s, g: P._rule_matches(rule, 'ne', 'ja', s, g)
    assert not m('मेरो तौल पैंतीस किलो छ।', '私の体重は35キロです。')
    assert m('सेवाग्राहीको उमेर पैंतीस वर्ष पुगेको छ।', '利用者さんの年齢は34歳になりました。')
    assert m('मेरो तौल साठी किलो छ।', '私の体重は6キロです。')
    assert not m('खाना करिब तीस प्रतिशत खानुभयो।', '3割ほど召し上がりました。')
    assert not m('एक सय पचास मिलिलिटर पानी', '150ミリリットルの水')   # 百の位と組む数は対象外
    assert not m('दुई जनाले सार्छौँ।', '二人で移乗します。')            # 2〜10 は対象外
    assert not m('पचपन्न मिनेट', '５５分')                               # 全角数字も可
    assert P._src_word_hit('体温', '今日の体温', False)


def test_cpo_adoption_uses_faith_holdout():
    # eval_loss がやや悪化しても、取り置きの禁止・数字の正解率が上がれば採用
    assert P._cpo_adoption(0.98, 0.99, 0.60, 0.80, 0.748, 0.756, 0.015, 0.7)[0]
    # 取り置きの正解率が下がれば不採用
    assert not P._cpo_adoption(0.98, 0.99, 0.80, 0.70, 0.748, 0.740, 0.015, 0.7)[0]
    # eval_loss の上限超えは不採用
    assert not P._cpo_adoption(0.98, 0.99, 0.60, 0.90, 0.748, 0.770, 0.015, 0.7)[0]
    # 取り置きなしは従来どおり
    assert not P._cpo_adoption(0.98, 0.98, None, None, 0.748, 0.756, 0.015, 0.7)[0]
    assert P._is_faith_domain('onpolicy_num_miss') and P._is_faith_domain('prohibition_flip_ne')
    assert not P._is_faith_domain('v1_cpo')


def test_faithfulness_oversample():
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'ここで走ってはいけません。', 'target': 'x'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '2回飲みます。', 'target': 'y'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': 'こんにちは。', 'target': 'z'}]
    extra = P._faithfulness_oversample_rows(rows, 3, max_extra=100)
    assert len(extra) == 4 and all(e['source'] != 'こんにちは。' for e in extra)
    assert len(P._faithfulness_oversample_rows(rows, 3, max_extra=1)) == 1


def test_onpolicy_pairs_use_model_failures(monkeypatch):
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '一人で移乗してはいけません。', 'target': 'एक्लै सार्नु हुँदैन।'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '2人で行います。', 'target': 'Làm bằng 2 người.'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': 'おはよう。', 'target': 'Chào buổi sáng.'}]
    outs = {'एक्लै सार्नु हुँदैन।': 'एक्लै नसार्नुहोस्।', 'Làm bằng 2 người.': 'Làm bằng 2 người.'}

    def fake(model, tok, prompts, stop, init_bs, max_new_toks, label=''):
        res = []
        for p in prompts:
            res.append('एक्लै नसार्नुहोस्।' if '移乗' in p else 'Làm bằng hai người.')
        return res
    monkeypatch.setattr(P, '_translate_batched_safe', fake)
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    out, info = P._build_onpolicy_cpo_pairs(None, None, rows, cfg, [0], init_bs=4)
    assert info['sources'] == 2 and info['failed'] == 2
    assert {o['rejected'] for o in out} == {'एक्लै नसार्नुहोस्।', 'Làm bằng hai người.'}
