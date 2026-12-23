"""asr/ja_chat.py: 会話の文を、機械の声に読ませる形にする所と、文の選び方。"""
import pytest


def test_only_what_is_said_is_left():
    pytest.importorskip('numpy')
    from asr.ja_chat import spoken
    assert spoken('そうですね（笑） スース―するのが苦手で．．．') == 'そうですね スースーするのが苦手で。。。'
    assert spoken('いいですね～♪　750円，３℃でもWiFiはあるｗｗ') == 'いいですねー 750円、3度でもWiFiはある'
    assert spoken('1.5時間…？') == '1.5時間、?'


def test_one_sentence_from_each_chosen_talk():
    pytest.importorskip('numpy')
    from asr.ja_chat import choose
    talks = [['はじめまして。', 'よろしくお願いします。', f'わたしは犬を{n}匹飼っています。', '<AA>さんは犬が好きですか、どうですか？', 'はい！'] for n in range(1, 9)]
    rows = choose(talks, 5)
    assert [r['id'].split('_')[1] for r in rows] == ['2'] * 5 and len({r['id'] for r in rows}) == 5      # 伏せ字の文、短すぎる文、始めの 2 つは選ばない
    assert rows == choose(talks, 5) and all(r['before'] == ['はじめまして。', 'よろしくお願いします。'] for r in rows)
    with pytest.raises(SystemExit):
        choose(talks, 9)
