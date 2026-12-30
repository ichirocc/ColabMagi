"""FieldReg-48（Penta-Gate）: 辞書形式の用語集をそろえる・Drive と同じ採点・現行から減らない判定。"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402

ITEMS = [
    {'id': 'FR01', 'category': 'proper_name', 'sl': 'ja', 'tl': 'ne', 'src': '古田様の血圧は今朝128の76でした。', 'ref': 'x',
     'glossary': [{'src': '古田', 'tgt': 'फुरुता'}], 'must_contain_any': ['फुरुता'], 'must_not_contain': ['फुकुदा'],
     'require_digits': ['128', '76'], 'direction': 'ja->ne'},
    {'id': 'FR47', 'category': 'fmt', 'sl': 'ja', 'tl': 'ne', 'src': '終わりましたか？', 'ref': 'y', 'glossary': [],
     'must_contain_any': ['?'], 'must_not_contain': ['？', '。'], 'require_digits': [], 'direction': 'ja->ne'},
]


def test_rows_normalize_dict_glossary_and_prompt_builds(tmp_path):
    with open(tmp_path / P.FIELD_REG_FILE, 'w', encoding='utf-8') as f:
        for it in ITEMS:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    rows = P._field_reg_rows(str(tmp_path), {})
    assert rows[0]['glossary'] == [['古田', 'फुरुता']]
    pr = P._build_pfml3_prefix({'source': rows[0]['src'], 'tgt_lang': 'ne', 'glossary': rows[0]['glossary']})
    assert '古田 => फुरुता' in pr


def test_scoring_matches_drive_rules():
    assert P._score_field_regression_item(ITEMS[0], 'फुरुताज्यूको रक्तचाप 128/76')[0]
    ok, why = P._score_field_regression_item(ITEMS[0], 'फुकुदाज्यूको रक्तचाप 128')
    assert not ok and any('forbidden' in w for w in why) and any('missing_digit(76)' in w for w in why)
    assert not P._score_field_regression_item(ITEMS[1], 'सकियो？')[0]  # 全角？ は NFKC で ? になるが生の文字列で禁止
    assert P._score_field_regression_item(ITEMS[1], 'सकियो?')[0]


def test_guard_needs_rate_and_no_regression():
    s = P._field_reg_score(ITEMS, ['फुरुता 128 76', 'सकियो?'], ['फुरुता 128 76', 'सकियो?'], 0.9)
    assert s['guard_ok'] and s['hits'] == 2 and s['delta_hits'] == 0
    s = P._field_reg_score(ITEMS, ['फुरुता 128 76', 'सकियो।'], ['फुरुता 128 76', 'सकियो?'], 0.4)
    assert not s['guard_ok'] and s['delta_hits'] == -1  # 率は満たしても現行より減れば不可


def test_relative_threshold_when_production_is_below_90():
    items = [dict(ITEMS[1], id=f'X{i}') for i in range(48)]
    good, bad = '終わりましたか?', '終わりましたか？'
    base = [good] * 36 + [bad] * 12           # 本番 36/48
    cand = [good] * 37 + [bad] * 11           # 候補 37/48
    assert not P._field_reg_score(items, cand, base, 0.9)['guard_ok']
    r = P._field_reg_score(items, cand, base, 0.9, True, True)
    assert r['guard_ok'] and abs(r['min_required'] - 0.75) < 1e-9
    worse = [good] * 35 + [bad] * 13          # 本番より減るのは不可
    assert not P._field_reg_score(items, worse, base, 0.9, True, True)['guard_ok']


def test_latin_forbidden_terms_match_whole_words_only():
    it = {'must_contain_any': [], 'must_not_contain': ['cụ', 'Cụ'], 'require_digits': []}
    assert P._score_field_regression_item(it, 'Vào phòng lấy cục sạc giúp nhé.')[0]      # cục は別の語
    assert P._score_field_regression_item(it, 'Cụm trò chơi mới.')[0]
    assert not P._score_field_regression_item(it, 'Cụ hiểu rồi đúng không?')[0]
    assert not P._score_field_regression_item(it, 'Tôi gặp cụ.')[0]
    it2 = {'must_contain_any': [], 'must_not_contain': ['không thay đổi'], 'require_digits': []}
    assert not P._score_field_regression_item(it2, 'Tôi không thay đổi.')[0]


def test_accepted_words_can_be_added_from_rules_for_named_items_only(tmp_path):
    rows = [{'id': i, 'sl': 'ne', 'tl': 'ja', 'src': 'x', 'must_contain_any': ['渡し']} for i in ('FR38', 'FR39')]
    (tmp_path / P.FIELD_REG_FILE).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    a, b = P._field_reg_rows(str(tmp_path), {'field_regression_accept_add': {'FR38': ['飲ませ']}})
    assert P._score_field_regression_item(a, '朝の薬はもう飲ませました。')[0] and not P._score_field_regression_item(b, '朝の薬はもう飲ませました。')[0]
    assert P._field_reg_rows(str(tmp_path))[0]['must_contain_any'] == ['渡し']
    with open(os.path.join(os.path.dirname(__file__), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8') as h:
        assert json.load(h)['pipeline']['field_regression_accept_add'] == {'FR38': ['飲ませました'], 'FR30': ['15時45分']}  # どちらもユーザーがカードで選んだもの
