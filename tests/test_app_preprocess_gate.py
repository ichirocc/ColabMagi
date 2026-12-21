"""判定の前処理（ネパール語の数詞→数字）と「有意な改善」の昇格の道。"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P


def test_ne_numbers_to_digits_matches_app():
    eq = lambda a, b: P._ne_numbers_to_digits(a) == b or (_ for _ in ()).throw(AssertionError((a, P._ne_numbers_to_digits(a), b)))
    eq('मैले सत्तरी मिनेट आराम गरें।', 'मैले 70 मिनेट आराम गरें।')
    eq('सवा दुई बजे आउनुहोस्।', '2:15 बजे आउनुहोस्।')
    eq('पौने तीन बजे', '2:45 बजे')
    eq('सवा दुई घण्टा लाग्छ।', '2.25 घण्टा लाग्छ।')
    eq('अठतीस करोड रुपैयाँ', '380000000 रुपैयाँ')
    eq('तीन करोड असी लाख', '38000000')
    eq('साढे तीन लाख', '350000')
    eq('यो राम्रो छ।', 'यो राम्रो छ।')
    eq('सत्तरीको दशक', 'सत्तरीको दशक')
    eq('तापक्रम ३७.५ डिग्री', 'तापक्रम 37.5 डिग्री')


def test_preprocess_only_for_nepali_source_and_switch():
    f = P._app_preprocess_fn({})
    assert f('ne', 'असी प्रतिशत') == '80 प्रतिशत' and f('ja', '七十分') == '七十分' and f('vi', 'bảy mươi') == 'bảy mươi'
    off = P._app_preprocess_fn({'app_preprocess': {'ne_numbers': False}})
    assert off('ne', 'असी प्रतिशत') == 'असी प्रतिशत'


def _sg(net=0, reg=0.0, ci=(0.11, 0.30), comet=(0.0021, 0.0), enabled=True):
    gate = {'significant_gain': {'enabled': enabled}, 'max_regression_rate': 0.01}
    fl = {'delta_overall': 0.21, 'bootstrap': {'overall': {'ci95': list(ci)}}} if ci else {'delta_overall': 0.21}
    sem = {'comet': {'general': {'delta': comet[0], 'p_two_sided': comet[1]}}} if comet else {'comet': None}
    return P._significant_gain_check(gate, {'net_gain': net, 'p_exact': 1.0}, reg, fl, sem)


def test_significant_gain_path():
    assert _sg()['ok']
    assert not _sg(net=-4)['ok']                      # Blind で退行があれば不可（ラウンド 2 の実例）
    assert not _sg(ci=(-0.02, 0.30))['ok']            # chrF++ が有意でない
    assert not _sg(comet=(0.0021, 0.2))['ok']         # COMET が有意でない
    assert not _sg(comet=(-0.001, 0.01))['ok']        # COMET が下がっている
    assert not _sg(comet=None)['ok'] and not _sg(ci=None)['ok']   # 未測定は不可
    assert not _sg(reg=0.02)['ok']
    assert not _sg(enabled=False)['ok']


def test_weak_area_rows_load_and_score(tmp_path):
    import json
    rows = [{'id': 'WA001', 'category': 'vi_time_day', 'sl': 'vi', 'tl': 'ja', 'src': 'Hôm kia bà ấy bị sốt nhẹ.', 'ref': '', 'glossary': [],
             'must_contain_any': ['おととい', '一昨日'], 'must_not_contain': [], 'require_digits': []},
            {'id': 'WA002', 'category': 'ne_care_term', 'sl': 'ne', 'tl': 'ja', 'src': 'x', 'ref': '', 'glossary': [],
             'must_contain_any': ['左'], 'must_not_contain': ['右'], 'require_digits': []}]
    (tmp_path / P.WEAK_AREA_FILE).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    got = P._weak_area_rows(str(tmp_path))
    assert [g['direction'] for g in got] == ['vi->ja', 'ne->ja']
    s = P._field_reg_score(got, ['おととい、微熱がありました。', '右を向いてください。'], ['昨日、熱。', '左を向いて。'], 0.0, False, False)
    assert s['hits'] == 1 and s['baseline_hits'] == 1 and s['by_category'] == {'vi_time_day': '1/1', 'ne_care_term': '0/1'}
    assert P._weak_area_rows(str(tmp_path / 'none')) == []
    assert P._field_reg_rows(str(tmp_path)) == []   # FieldReg-48 の読み込みには混ざらない
