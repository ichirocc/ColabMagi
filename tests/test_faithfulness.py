"""v2: 数字・禁止の忠実性（学習データの除外基準と CPO 対照ペア）がゲートと同じ基準で動くか。"""
import json
import os
import re
import sys
import pytest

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
                     'synth_digits_vi_dropped', 'synth_digits_ne_dropped'}, kinds  # न〜नुहोस् は Drive 12-19 夜から正しい形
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


def test_ne_number_words_helper_and_drive_rules():
    # 学習側で使う数詞の判定（ゲートの判定は Drive の 89 ルール＝src_regex に一本化）
    miss = P._ne_numword_missing
    assert not miss('मेरो तौल पैंतीस किलो छ।', '私の体重は35キロです。')
    assert miss('सेवाग्राहीको उमेर पैंतीस वर्ष पुगेको छ।', '利用者さんの年齢は34歳になりました。') == [35]
    assert not miss('खाना करिब तीस प्रतिशत खानुभयो।', '3割ほど召し上がりました。')
    assert not miss('एक सय पचास मिलिलिटर पानी', '150ミリリットルの水')
    assert not miss('पचपन्न मिनेट', '５５分')
    assert P._src_word_hit('体温', '今日の体温', False)
    R = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    sem = R['semantic_weakness_rules']
    assert len(sem) == 96 and not any(x.get('check') for x in sem)
    hit = lambda s, g: [x['reason'] for x in sem if P._rule_matches(x, 'ne', 'ja', s, g)]
    assert hit('सेवाग्राहीको उमेर पैंतीस वर्ष पुगेको छ।', '利用者さんの年齢は34歳になりました。')
    assert not hit('मेरो तौल पैंतीस किलो छ।', '私の体重は35キロです。')
    assert hit('मेरो तौल साठी किलो छ।', '私の体重は6キロです。')
    # ユーザー 2026-12-23 選択: 傷が化膿している文だけは、「膿んで」があれば「傷」の字がなくても正しい
    assert not hit('औंलाको घाउ पाकेर रातो भएको छ।', '指が膿んで赤くなっています。')
    assert hit('औंलामा घाउ छ।', '指が膿んでいます。') and hit('औंलाको घाउ पाकेर रातो भएको छ।', '指が化膿して赤くなっています。')


def test_cpo_adoption_dev_prohib_num():
    pn = lambda p, n: {'n': 40, 'prohib_errs': p, 'num_errs': n, 'total_errs': p + n}
    A = P._cpo_adoption
    assert A(0.98, 0.98, None, None, 0.748, 0.756, 0.015, 0.7, True, pn(3, 5), pn(2, 5))[0]       # 禁止エラー減
    assert not A(0.98, 0.99, 0.6, 0.9, 0.748, 0.740, 0.015, 0.7, True, pn(3, 5), pn(3, 6))[0]    # 数字エラー増
    assert not A(0.98, 0.99, 0.6, 0.9, 0.748, 0.740, 0.015, 0.7, True, pn(3, 5), pn(4, 4))[0]    # 禁止エラー増
    assert A(0.98, 0.99, None, None, 0.748, 0.756, 0.015, 0.7, True, pn(3, 5), pn(3, 5))[0]      # 同数＋pref 改善
    assert not A(0.98, 0.98, None, None, 0.748, 0.756, 0.015, 0.7, True, pn(3, 5), pn(3, 5))[0]  # 同数・改善なし
    assert not A(0.98, 0.99, 0.8, 0.7, 0.748, 0.740, 0.015, 0.7, True, pn(3, 5), pn(1, 1))[0]    # 取り置き低下


def test_drive_onpolicy_error_detector():
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    E = P._is_model_output_erroneous
    assert E('ja', 'ne', '2人で移乗してはいけません', 'दुई जनाले सार्नु हुँदैन', 'दुई जनाले सार्नुहोस्', cfg)
    assert not E('ja', 'vi', '体温', 'thân nhiệt', 'thân nhiệt', cfg)
    assert P._is_prohibition_or_number_row({'source': 'साढे तीन बजे', 'target': ''})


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
            res.append('एक्लै सार्नुहोस्।' if '移乗' in p else 'Làm bằng hai người.')
        return res
    monkeypatch.setattr(P, '_translate_batched_safe', fake)
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    out, info = P._build_onpolicy_cpo_pairs(None, None, rows, cfg, [0], init_bs=4)
    assert info['sources'] == 2 and info['failed'] == 2
    assert {o['rejected'] for o in out} == {'एक्लै सार्नुहोस्।', 'Làm bằng hai người.'}


def test_paired_bootstrap_chrf():
    sb = pytest.importorskip('sacrebleu')
    refs = ['利用者さんの体温は36.8度です。', '2人で移乗してください。', '水を150ミリリットル飲みました。'] * 20
    good = list(refs)
    bad = ['体温は高いです。', '移乗してください。', '水を飲みました。'] * 20
    r = P._paired_bootstrap_chrf(sb, good, bad, refs, n_boot=200)
    assert r['delta'] > 0 and r['ci95'][0] > 0 and r['p_two_sided'] < 0.05 and r['method'] == 'corpus_chrf_resampled'
    same = P._paired_bootstrap_chrf(sb, bad, bad, refs, n_boot=50)
    assert same['delta'] == 0 and same['p_two_sided'] == 1.0
    t = P._bootstrap_by_dir(sb, ['ja->ne', 'ne->ja', 'ja->ne'] * 20, good, bad, refs, ['ja->ne', 'ne->ja', 'ja->vi'], n_boot=50)
    assert t['ja->vi'] is None and t['ne->ja']['n'] == 20


def test_rescore_gate_from_cache(tmp_path):
    R = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    dev = R['stat_eval']['dev_categories'][0]
    items = [{'sl': 'ne', 'tl': 'ja', 'src': 'मेरो तौल साठी किलो छ।', 'category': 'b'},
             {'sl': 'ja', 'tl': 'vi', 'src': '水を2杯', 'category': 'b'},
             {'sl': 'ja', 'tl': 'vi', 'src': 'こんにちは', 'category': dev}]
    (tmp_path / 'eval_benchmark_2000.json').write_text(json.dumps({'items': items}, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'reboot_v2_rules.json').write_text(json.dumps(R, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'gen_cache').mkdir()
    (tmp_path / 'gen_cache' / 'a.json').write_text(json.dumps({'adapter': 'old', 'gens': ['私の体重は6キロです。', '2 cốc nước', 'xin chào']}, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'gen_cache' / 'b.json').write_text(json.dumps({'adapter': 'new', 'gens': ['私の体重は60キロです。', '2 cốc nước', 'xin chào']}, ensure_ascii=False), encoding='utf-8')
    rep = P.rescore_gate_from_cache(str(tmp_path))
    rates = sorted(r['blind_rate'] for r in rep['results'])
    assert rates == [50.0, 100.0] and rep['pairs'][0]['mcnemar'] is not None
    assert (tmp_path / 'stat_eval_rescore.md').exists()


def _distill_workdir(tmp_path):
    R = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    dev = R['stat_eval']['dev_categories'][0]
    items = [{'sl': 'ne', 'tl': 'ja', 'src': 'आजको खाना करिब सत्तरी प्रतिशत खानुभयो।', 'category': 'b'},
             {'sl': 'ja', 'tl': 'vi', 'src': 'こんにちは', 'category': dev}]
    (tmp_path / 'eval_benchmark_2000.json').write_text(json.dumps({'items': items}, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'reboot_v2_rules.json').write_text(json.dumps(R, ensure_ascii=False), encoding='utf-8')
    (tmp_path / P.DISTILL_REQ_FILE).write_text(json.dumps({
        'sl': 'ne', 'tl': 'ja', 'src': 'मेरो तौल साठी किलो छ।', 'ref': '私の体重は60キロです。',
        'model_out': '私の体重は6キロです。', 'reasons': ['ne_num_60_mismatch']}, ensure_ascii=False) + '\n', encoding='utf-8')
    return R


def test_gen_none_regex_and_single_digit_words():
    rule = {'sl': 'ja', 'tl': 'ne', 'src_any': ['てはいけません'], 'gen_none': ['हुँदैन'],
            'gen_none_regex': r'न\S*नुहोस्', 'reason': 'prohibition_flip_ne'}
    assert P._rule_matches(rule, 'ja', 'ne', '走ってはいけません。', 'दौडिनुहोस्।')
    assert not P._rule_matches(rule, 'ja', 'ne', '走ってはいけません。', 'नदौडिनुहोस्।')
    assert P._single_digit_words_ok('2人で移乗します。', 'ne', 'दुई जनाले सार्छौं।')
    assert not P._single_digit_words_ok('25人', 'ne', 'दुई जना')
    gens = ['दुई जनाले सार्छौं।']
    rep = P._score_gate_outputs([{'sl': 'ja', 'tl': 'ne', 'src': '2人で移乗します。'}], gens,
                                json.load(open(os.path.join(ROOT, 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8')))
    assert 'num_miss' not in json.dumps(rep, ensure_ascii=False)


def test_care_ref_rows_and_rounds(tmp_path):
    (tmp_path / P.CARE_REF_FILE).write_text(json.dumps({'sl': 'ja', 'tl': 'vi', 'src': 'a', 'ref': 'b'}) + '\n', encoding='utf-8')
    assert P._care_ref_rows(str(tmp_path))[0]['ref'] == 'b'
    sys.path.insert(0, os.path.join(ROOT, 'runner'))
    import run_stage as R
    import kaggle_gpu as K
    cfg = {'distill': {'rounds': {'enabled': True, 'max_rounds': 2, 'min_new_cpo': 30}}}
    assert R._want_next_round(cfg, {'rounds': 0}, {'self_cpo_added': 40}, False)
    assert not R._want_next_round(cfg, {'rounds': 2}, {'self_cpo_added': 40}, False)
    assert not R._want_next_round(cfg, {'rounds': 0}, {'self_cpo_added': 5}, False)
    assert not R._want_next_round(cfg, {'rounds': 0}, {'self_cpo_added': 40}, True)
    assert K.next_stages({'stages': 'gate', 'done': ['gate'], 'next_round': True}, 0) == 'cpo,loop,gate'
    assert K.next_stages({'stages': 'gate', 'done': ['gate']}, 0) == ''
    assert K.next_stages({'stages': 'cpo,loop,gate', 'done': ['cpo'], 'round_stop': 'cpo_rejected'}, 0) == ''
    assert K.next_stages({'stages': 'cpo,loop,gate', 'done': ['cpo', 'loop'], 'paused': 'gate'}, 3) == 'gate'
    assert K.next_stages({'stages': 'train', 'done': ['train']}, 0) == 'loop'


def test_distill_pick_and_select(tmp_path):
    R = _distill_workdir(tmp_path)
    rows = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'मेरो तौल साठी किलो छ।', 'target': '私の体重は60キロです。'},
            {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'आजको खाना करिब सत्तरी प्रतिशत खानुभयो।', 'target': '今日の食事は7割ほど召し上がりました。'},  # ベンチと同じ
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '水を2杯飲みました。', 'target': 'Đã uống 2 cốc nước.'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': 'おはようございます。', 'target': 'Chào buổi sáng.'}]               # 規則に関係なし
    (tmp_path / 'care_test.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    picked, n_pool, skipped = P._distill_pick_sources(str(tmp_path), R, 10, 1)
    assert skipped == 1 and n_pool == 2 and {r['source'] for r in picked} == {rows[0]['source'], rows[2]['source']}
    by = {r['source']: r for r in picked}
    preds = ['私の体重は6キロです。' if r is by[rows[0]['source']] else 'Đã uống 2 cốc nước.' for r in picked]
    out, reqs, kinds = P._distill_select_requests(picked, preds, R, 5, 'adp')
    assert len(out) == 1 and out[0]['src'] == rows[0]['source'] and out[0]['model_out'] == '私の体重は6キロです。'


def test_self_distill_choose_and_order():
    R = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    src, ref, greedy = 'मेरो तौल साठी किलो छ।', '私の体重は60キロです。', '私の体重は6キロです。'
    samples = [greedy, '私の体重は60キロです。', '体重は60kgです。', '私の体重は16キロです。', '', '体重は60kgです。']
    c = P._self_distill_candidates('ne', 'ja', src, ref, greedy, samples, R)
    assert c == ['私の体重は60キロです。', '体重は60kgです。']
    chrf = lambda h, r: 80.0 if 'साठी' in (h or '') else 10.0
    back = {'私の体重は60キロです。': 'मेरो तौल साठी किलो हो।', '体重は60kgです。': 'तौल ६० केजी'}
    best, sc = P._self_distill_pick(src, c, back, 'मेरो तौल साठी किलो छ।', chrf)
    assert best == '私の体重は60キロです。' and sc == 80.0
    assert P._self_distill_pick(src, c, {k: 'x' for k in c}, 'मेरो तौल साठी', chrf)[0] is None   # 逆翻訳が遠い
    # 数字のある原文は逆翻訳に同じ数字が要る
    assert P._self_distill_pick('水を2杯', ['Hai cốc'], {'Hai cốc': '水を3杯'}, '', lambda h, r: 90.0)[0] is None
    errs = [{'reasons': ['num_miss'], 'disagree': False, 'diversity': 0.9, 'src': 'a'},
            {'reasons': ['num_miss'], 'disagree': True, 'diversity': 0.1, 'src': 'b'},
            {'reasons': ['prohibition_flip_ne'], 'disagree': False, 'diversity': 0.0, 'src': 'c'}]
    assert [q['src'] for q in P._distill_order_requests(errs, 3)] == ['b', 'c', 'a']


def test_sample_translations_tiny_model():
    torch = pytest.importorskip('torch')
    tr = pytest.importorskip('transformers')
    tk_mod = pytest.importorskip('tokenizers')
    tk = tk_mod.Tokenizer(tk_mod.models.BPE())
    tk.pre_tokenizer = tk_mod.pre_tokenizers.ByteLevel()
    tk.decoder = tk_mod.decoders.ByteLevel()
    tk.train_from_iterator(['hello world translation'] * 5, tk_mod.trainers.BpeTrainer(
        vocab_size=300, special_tokens=['</s>', '<|plamo:tag|>'], initial_alphabet=tk_mod.pre_tokenizers.ByteLevel.alphabet()))
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token='</s>', pad_token='</s>')
    m = tr.GPT2LMHeadModel(tr.GPT2Config(vocab_size=len(tok), n_layer=1, n_head=2, n_embd=16))
    out = P._sample_translations(m, tok, ['hello', 'world'], [tok.eos_token_id], k=3, max_new_toks=4)
    assert len(out) == 2 and all(len(x) == 3 for x in out)


def test_repetition_pairs():
    assert P._has_repetition_loop('物質が物質を支配するのと同様に, 物質が物質を支配するのと同様に, 物質が物質を支配するのと同様に, ')
    assert not P._has_repetition_loop('科学者たちは、暗黒物質は通常の物質と同じように影響を与えると結論づけました。')
    rows = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'src{i}',
             'target': f'利用者さんは朝食の後に{i}分ほど散歩をして、その後はお部屋で休まれました。'} for i in range(40)]
    out, counts = P._synth_repetition_pairs(rows, max_per_kind=5, seed=1)
    assert counts.get('repetition_loop', 0) == 5 and counts.get('ja_period_dropped', 0) == 5
    for r in out:
        assert r['chosen'] != r['rejected']
        if r['domain'] == 'synth_repetition_loop':
            assert P._has_repetition_loop(r['rejected']) and not P._has_repetition_loop(r['chosen'])
        else:
            assert '。' not in r['rejected']


def test_pair_sources_skip_subtitle_and_web_text(tmp_path):
    ja = {'src_lang': 'vi', 'tgt_lang': 'ja', 'source': 's'}
    rows = [{**ja, 'domain': 'care_core', 'target': '介護の行は 書き方に関わらず使う'},
            {**ja, 'domain': 'opus_t1_TED2020_ja_vi', 'target': 'そこで私は 考えました'},
            {**ja, 'domain': 'opus_t1_TED2020_ja_vi', 'target': 'そこで私は考えました'},
            {**ja, 'domain': 'opus_t1_TED2020_ja_vi', 'target': 'そこで私は考えました。'},
            {**ja, 'domain': 'opus_t1_ALT_ja_vi', 'target': '会議は火曜日に開かれました。'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 's', 'domain': 'opus_t2_MultiHPLT_ja_ne', 'target': 'यो राम्रो छ।'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 's', 'domain': 'opus_t1_TED2020_ja_ne', 'target': '- यो राम्रो छ।'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 's', 'domain': 'opus_t1_TED2020_ja_ne', 'target': 'यो राम्रो छ।'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': 's', 'domain': 'opus_t1_TED2020_ja_vi', 'target': 'và tôi nghĩ.'},
            {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': 's', 'domain': 'opus_t1_TED2020_ja_vi', 'target': 'Và tôi nghĩ.'}]
    f = tmp_path / 'a.jsonl'
    f.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    assert [r['target'] for r in P._pair_sources(str(f))] == [rows[i]['target'] for i in (0, 3, 4, 7, 9)]


def test_repetition_pairs_keep_a_share_for_japanese():
    """文字数の多い言語だけで埋まらない（日本語の「。」抜けのペアが 3 件しか作れなかった）"""
    long_ne = 'यो एउटा धेरै लामो वाक्य हो, जसमा धेरै शब्दहरू छन् र अन्त्यमा विराम चिन्ह छ, ' * 3
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'n{i}', 'target': f'{long_ne} {i}।'} for i in range(400)]
    rows += [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'j{i}', 'target': f'利用者さんは{i}時に、お部屋で横になって休まれました、とても穏やかでした。'} for i in range(400)]
    out, counts = P._synth_repetition_pairs(rows, max_per_kind=30, seed=1)
    ja = [r for r in out if r['domain'] == 'synth_ja_period_dropped']
    assert counts['ja_period_dropped'] == len(ja) == 30
    assert any('、' not in r['rejected'] for r in ja) and any('、' in r['rejected'] for r in ja)


def test_repetition_onpolicy(monkeypatch):
    rows = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'लामो वाक्य ' * 5, 'target': '長い文の正しい訳です。とても長いです。'},
            {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'अर्को वाक्य', 'target': '別の文です。'}]

    def fake(model, tok, prompts, stop, init_bs, max_new_toks, label=''):
        return ['長い文の 長い文の 長い文の 長い文の 長い文の' if 'लामो' in p else '別の文です。' for p in prompts]
    monkeypatch.setattr(P, '_translate_batched_safe', fake)
    out, info = P._build_repetition_onpolicy_pairs(None, None, rows, [0], init_bs=2, max_sources=5)
    assert info['sources'] == 2 and info['failed'] == 1 and out[0]['domain'] == 'onpolicy_repetition_loop'


def test_care_focus():
    cf = P._care_focus_cfg({})
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'お尻を少し上げてください{i}。', 'target': f'नितम्ब अलिकति माथि उठाउनुहोस् {i}।'} for i in range(5)]
    rows += [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '右を向いてください。', 'target': 'दायाँतिर फर्कनुहोस्।'},
             {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '今日は晴れです。', 'target': 'Hôm nay trời nắng.'}]
    ex, c = P._care_focus_extra_rows(rows, cf, max_extra=100, seed=1)
    assert c['focus_rows'] == 6 and c['count'] > 0
    assert all(r['source'] != '今日は晴れです。' for r in ex)
    out, cnt = P._care_focus_cpo_pairs(rows, max_per_kind=10, seed=1)
    kinds = {r['domain'] for r in out}
    assert 'carefocus_body_hip' in kinds and 'carefocus_turn_vs_look' in kinds
    hip = [r for r in out if r['domain'] == 'carefocus_body_hip'][0]
    assert 'पिठ्युँ' in hip['rejected'] and 'नितम्ब' in hip['chosen']
    assert P._care_focus_conflict({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'お尻を奥まで入れます。', 'target': 'कम्मरलाई भित्र सार्छौं।'})
    assert not P._care_focus_conflict({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'お尻を拭きます。', 'target': 'नितम्ब पुछ्छौं।'})
    assert P._ja_asr_noise_variant('車椅子を押します。', __import__('random').Random(0)) == '車椅子押します。'


def test_care_focus_clean_and_fix_swaps():
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'お尻をきれいに拭きます。', 'target': 'चाक सफा गरेर पुछ्छु।'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '襟を直します。', 'target': 'कलर मिलाउँछु।'}]
    out, _ = P._care_focus_cpo_pairs(rows, max_per_kind=10, seed=1)
    rej = {r['source']: r['rejected'] for r in out}
    assert 'राम्री' in rej['お尻をきれいに拭きます。'] or 'पिठ्युँ' in rej['お尻をきれいに拭きます。']
    assert rej['襟を直します。'] == 'कलर मर्मत गर्छु।'


def test_care_focus_user_fix_swaps():
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '服を脱ぐので、少し万歳してください。', 'target': 'लुगा फुकाल्नको लागि अलिकति दुवै हात माथि उठाउनुहोस्।'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'トイレまで移動できますか？', 'target': 'शौचालयसम्म जान सक्नुहुन्छ?'},
            {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'お食事の準備ができました。', 'target': 'खाना तयार भयो।'}]
    out, _ = P._care_focus_cpo_pairs(rows, max_per_kind=10, seed=1)
    rej = {r['source']: r['rejected'] for r in out}
    assert rej['服を脱ぐので、少し万歳してください。'] == 'लुगा फुकाल्नको लागि अलिकति बाजार उठाउनुहोस्।'
    assert rej['トイレまで移動できますか？'] == 'शौचालयसम्म जान सक्छु?'
    assert rej['お食事の準備ができました。'] == 'खाना गर्नुभयो।'


def test_phase1_reuse_check(tmp_path):
    import json
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'文{i}', 'target': f'वाक्य{i}'} for i in range(200)]
    p1 = tmp_path / 'p1.jsonl'
    p1.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    val = tmp_path / 'val.jsonl'
    val.write_text(json.dumps({'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'अर्को', 'target': '別'}, ensure_ascii=False), encoding='utf-8')
    keys = P._phase1_row_keys(str(p1))
    kf, kr = P._phase1_dir_keys(str(p1))
    cache = {'fingerprint': 'x', 'row_keys': sorted(keys), 'kf': sorted(kf), 'kr': sorted(kr)}
    vk = P._phase1_dir_keys(str(val))
    assert P._phase1_cache_check(cache, 'x', keys, vk, 0.02)[0]
    assert not P._phase1_cache_check(cache, 'y', keys, vk, 0.02)[0]
    # 3 行入れ替え（200 行の 2% = 4 行まで）は可、10 行は不可
    k3 = set(list(keys)[3:]) | {'a1', 'a2', 'a3'}
    assert P._phase1_cache_check(cache, 'x', k3, vk, 0.02)[0]
    k10 = set(list(keys)[10:]) | {f'b{i}' for i in range(10)}
    assert not P._phase1_cache_check(cache, 'x', k10, vk, 0.02)[0]
    # いまの VAL の文が前回の Phase 1 にある（ne->ja VAL の訳文 = Phase 1 ja->ne の原文）なら不可
    val.write_text(json.dumps({'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'वाक्य5', 'target': '文5'}, ensure_ascii=False), encoding='utf-8')
    ok, why = P._phase1_cache_check(cache, 'x', keys, P._phase1_dir_keys(str(val)), 0.02)
    assert not ok and '学習済み' in why


def test_cpo_holdout_one_pair_drop_is_tolerated():
    # 2026-12-20 ラウンド 1 の実例: 取り置き 160 組で 82.5%→81.9%（1 組）、Dev 禁止/数字 0→0、学習ペア 88.4→89.4%
    pn = {'prohib_errs': 0, 'num_errs': 0, 'total_errs': 0}
    ok, why = P._cpo_adoption(0.884, 0.894, 132 / 160, 131 / 160, 0.7089, 0.7162, 0.02, 0.7, True, pn, pn,
                              n_holdout=160, holdout_tol_pairs=1)
    assert ok, why
    assert not P._cpo_adoption(0.884, 0.894, 132 / 160, 130 / 160, 0.7089, 0.7162, 0.02, 0.7, True, pn, pn,
                               n_holdout=160, holdout_tol_pairs=1)[0]
    assert not P._cpo_adoption(0.884, 0.894, 132 / 160, 131 / 160, 0.7089, 0.7162, 0.02, 0.7, True, pn, pn)[0]
