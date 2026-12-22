"""判定の前処理（ネパール語の数詞→数字）と「有意な改善」の昇格の道。"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P


# MagiTranslator main 6707056 の NeNumberNormalizerTest と同じ例
APP_CASES = [
    ('मैले सत्तरी मिनेट आराम गरें।', 'मैले 70 मिनेट आराम गरें।'),
    ('पचहत्तर मिनेट', '75 मिनेट'),
    ('सतहत्तर वटा', '77 वटा'),
    ('सत्र दिन', '17 दिन'),
    ('असी प्रतिशत', '80 प्रतिशत'),
    ('सवा दुई घण्टा लाग्छ।', 'सवा दुई घण्टा लाग्छ।'),
    ('सवा दुई बजे आउनुहोस्।', '2:15 बजे आउनुहोस्।'),
    ('पौने तीन बजे', '2:45 बजे'),
    ('साढे चार बजे', '4:30 बजे'),
    ('डेढ घण्टा', 'डेढ घण्टा'),
    ('अढाई किलो', 'अढाई किलो'),
    ('यो राम्रो छ।', 'यो राम्रो छ।'),
    ('एक कप चिया', 'एक कप चिया'),
    ('पचास हजार रुपैयाँ', '50000 रुपैयाँ'),
    ('अठतीस करोड रुपैयाँ', '380000000 रुपैयाँ'),
    ('तीन करोड असी लाख', '38000000'),
    ('दुई सय पचास मिलिलिटर', '250 मिलिलिटर'),
    ('एक हजार पाँच सय', '1500'),
    ('साढे तीन लाख', '350000'),
    ('३ करोड ८० लाख', '38000000'),
    ('तापक्रम ३७.५ डिग्री', 'तापक्रम 37.5 डिग्री'),
    ('सत्तरीको दशक', 'सत्तरीको दशक'),
    ('छ जना आउनुभयो।', 'छ जना आउनुभयो।'),
    ('', ''),
    ('उनी सत्तरी।', 'उनी 70।'),
    ('दुई सय।', '200।'),
    ('पचास॥', '50॥'),
    ('साढे 99999999999', 'साढे 99999999999'),
    ('साढे 99999999999 बजे', 'साढे 99999999999 बजे'),
    ('१२३४५६७८९०१२३४५६७८९० करोड', '12345678901234567890 करोड'),
    ('डेढ महिना', 'डेढ महिना'),
    ('साढे छ महिना', 'साढे छ महिना'),
    ('साढे पचास किलो', 'साढे पचास किलो'),
    ('पौने एघार बजे', '10:45 बजे'),
    ('पौने एक बजे', '12:45 बजे'),
    ('डेढ बजे', '1:30 बजे'),
    ('अढाई बजेसम्म', '2:30 बजेसम्म'),
    ('सवा ३ बजे', '3:15 बजे'),
    ('1.5 लाख रुपैयाँ', '150000 रुपैयाँ'),
    ('डेढ सय', '150'),
    ('अढाई हजार', '2500'),
    ('सवा दुई सय', '225'),
    ('1.333 सय', '1.333 सय'),
    ('दुई सय तीन हजार', '203000'),
    ('उनान्सय हजार', '99000'),
    ('दुई करोड करोड', 'दुई करोड करोड'),
    ('पचास हजार हजार', 'पचास हजार हजार'),
    ('एक हजार पाँच', '1005'),
    ('दुईसय रुपैयाँ', '200 रुपैयाँ'),
    ('एक लाख पच्चीस हजार', '125000'),
    ('यो सत्र राम्रो थियो।', 'यो सत्र राम्रो थियो।'),
    ('सत्र।', 'सत्र।'),
    ('सत्र जना', '17 जना'),
    ('सत्र मिनेटमा', '17 मिनेटमा'),
    ('सत्र सय', '1700'),
    ('अट्ठाईस दिन', '28 दिन'),
    ('अट्\u200dठाइस दिन', '28 दिन'),
    ('सत्\u200cतरी मिनेट', '70 मिनेट'),
]


def test_ne_numbers_to_digits_matches_app():
    bad = [(a, P._ne_numbers_to_digits(a), b) for a, b in APP_CASES if P._ne_numbers_to_digits(a) != b]
    assert not bad, bad
    assert P._ne_numbers_to_digits(None) is None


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
