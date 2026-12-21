"""Stage 3 用データの原稿選び（rl_texts）と、正規化の直しの試験。アプリの辞書そのものは使わず、同じ書式の小さな例で確かめる。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import rl_texts as rt, textnorm as tn  # noqa: E402


def files():
    f = {p: '' for g in rt.APP_FILES.values() for p in g}
    f['dictionaries/phrases.tsv'] = '\n'.join([
        '#!jane phrases',
        'はい\tहाँ',
        '左を向いてください\tबायाँ पट्टि फर्कनुहोस्।',
        '左を向いて\tबायाँ पट्टि फर्कनुहोस्',
        '熱は37.5度です\tज्वरो 37.5 डिग्री छ।',
        'OKです\tOK छ',
        '何ですか\tक्या हो',
        'した\tगर्\u200dयो',
    ])
    f['dictionaries/ne_ja_terms.tsv'] = 'चाक\tお尻\nसर्कि~\tむせる\nशय्याघाउ (बेडसोर)\t褥瘡\n'
    f['app/src/main/resources/jane/ne_word_fix.tsv'] = 'हाँ\tहजुर\n'
    f['app/src/main/resources/jane/ne_hindi_reject.txt'] = '# x\nक्या\n'
    f['app/src/main/resources/jane/short_replies.txt'] = '# x\nはい\nだめ\n'
    return f


def test_build_texts():
    t = rt.build_texts(files())
    labels = [s['label'] for s in t['sents']]
    assert 'हजुर' in labels and 'हाँ' not in labels              # アプリの置き換え表
    assert labels.count('बायाँ पट्टि फर्कनुहोस्') == 1             # 句読点違いは 1 つに
    assert 'ज्वरो ३७ दशमलव ५ डिग्री छ' in labels                  # 小数点は読みどおりに
    assert 'गर्यो' in labels                                      # 見えない結合文字は詰める
    assert not any('OK' in x or 'क्या' in x for x in labels)
    assert t['stats']['drop'].get('hindi:क्या') == 1 and t['stats']['drop'].get('unspeakable') == 1
    terms = [x['label'] for x in t['terms']]
    assert terms == ['चाक', 'शय्याघाउ', 'बेडसोर']                 # 語幹（~）は除く・併記は分ける
    ja = dict(t['ja'])
    assert ja.get('18') == 'number' and ja.get('だめ') == 'reply' and '左を向いてください' in ja
    say = [s['say'] for s in t['sents'] if s['label'] == 'बायाँ पट्टि फर्कनुहोस्'][0]
    assert say.endswith('।')                                      # 合成には文末の記号を残す


def test_terms_v2_and_repair():
    assert tn.has_term('बायाँ पट्टि फर्कनुहोस्', ['फर्क']) and not tn.has_term('दोकान', ['कान'])
    assert tn.term_hits_v2('खुट्टा उठाउनुहोस्', 'कुटा उठाउनुहोस्') == [('खुट्टा', False), ('उठ', True)]
    assert tn.normalize('गर्\u200dयो') == 'गर्यो' and tn.normalize_v1('गर्\u200dयो') == 'गर् यो'
    assert tn.repair('गर् यो') == 'गर्यो' and tn.repair('छन् यो') == 'छन् यो'
    assert tn.care_side('गर् यो') == tn.care_side('गर्\u200dयो')   # 振り分けは保存時の形で決まる
    rw = rt.reward_terms([{'label': 'चाक सफा गर्छु', 'side': 'train'}, {'label': 'चाक उठाउनुहोस्', 'side': 'train'}])
    assert 'चाक' in rw['terms'] and 'सफा' not in rw['terms']


def test_grpo_reward():
    import pytest
    torch = pytest.importorskip('torch')
    from asr import grpo
    assert grpo.reward('', '') == 1.0 and grpo.reward('', 'हो') == -2.0      # 無音: 空が正しい / 何か書いたら厳罰
    assert grpo.reward('खुट्टा दुख्छ', 'खुट्टा दुख्छ') == 1.5                    # 完全一致＋重要語
    assert 0 < grpo.reward('खुट्टा दुख्छ', 'कुटा दुख्छ') < 1.0                   # 重要語を落とすとボーナスなし
    a = grpo.advantages(torch.tensor([[1., 1., 1.], [1., -2., 1.]]))
    assert a[0].abs().sum() == 0 and a[1, 1] < 0 < a[1, 0]                    # 全員同じ報酬の群は 0（アンカーだけが効く）
