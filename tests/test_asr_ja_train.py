"""asr/ja_data.py と asr/ja_train.py: 日本語のモデルの写しに学ばせる材料と、採用の決まり。"""
import ast
import copy
import json

import pytest

pytest.importorskip('scipy')
pytest.importorskip('soundfile')

from asr import ja_train  # noqa: E402

NOW = {'cer': {k: 5.0 for k in ja_train.WORSE}, 'empty': 2, 'wrote': 1, 'terms': {'quiet': 90.0, 'noise': 80.0}}


def changed(**more) -> dict:
    x = copy.deepcopy(NOW)
    x['terms']['noise'] = 85.0
    for k, v in more.items():
        (x['cer'] if k in x['cer'] else x['terms'] if k in x['terms'] else x)[k] = v
    return x


def test_a_better_model_is_taken():
    assert ja_train.judge(NOW, changed()) == []
    assert ja_train.judge(NOW, changed(conv=5.1, cafe0=5.4)) == []


@pytest.mark.parametrize('worse', [{'conv': 5.2}, {'short': 5.2}, {'home0': 5.6}, {'empty': 3}, {'wrote': 2}, {'quiet': 89.9}, {'noise': 81.9}])
def test_one_worse_number_is_enough_to_refuse(worse):
    assert len(ja_train.judge(NOW, changed(**worse))) == 1


def test_the_notebooks_are_programs_and_touch_nothing_of_the_others(tmp_path, monkeypatch):
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    for slug, args in ((ja_train.DATA_SLUG, (ja_train.DATA_ENTRY, 's')), (ja_train.GPU_SLUG, (ja_train.GPU_ENTRY, 's', 5.5))):
        code = ja_train.entry(*args)
        ast.parse(code)
        assert 'magi-asr-store' not in code and 'magi-store' not in code and '__NEMO__' not in code and '__HOURS__' not in code
        ja_train.kernel(str(tmp_path), slug, code, [ja_train.DATA_SLUG], slug == ja_train.GPU_SLUG)
        meta = json.load(open(tmp_path / 'kernel-metadata.json'))
        assert meta['is_private'] and meta['id'] == 'u/' + slug


def test_terms_are_read_as_they_should_be():
    from asr.ja_data import marked, readings
    terms = readings()
    assert marked('更衣のあと、側臥位にします。', terms) == '[更衣|コウイ]のあと、[側臥位|ソクガイ]にします。'
    assert [len(t) for t, _ in terms] == sorted((len(t) for t, _ in terms), reverse=True)


def test_care_words_are_written_with_the_letters_the_model_has():
    from asr.ja_data import UNWRITABLE, label, own_sentences
    assert label('褥瘡の処置に三十分かかりました。') == 'じょくそうの処置に30分かかりました。'
    assert label('朝の十時と夜の七時、お粥と全粥。') == '朝の10時と夜の七時、おかゆと全がゆ。'
    assert label('三百二十回、十分に休んで') == '三百二十回、十分に休んで'
    assert not any(c in label(s) for s in own_sentences() for c in UNWRITABLE)


def test_no_sentence_of_the_check_is_learnt():
    from asr.ja_data import own_sentences
    from asr.ja_terms import HERE, MARK, SETS, sentences
    check = {r[0] for k in SETS for r in sentences(k)}
    for f in ('read_aloud', 'read_aloud_2'):
        check |= {MARK.sub(lambda m: m[2].split('/')[0], l.rstrip('\n').split('\t')[-1]) for l in open(f'{HERE}/app_context/{f}.tsv', encoding='utf-8') if l[0] != '#'}
    assert len(check) > 500 and '朝の更衣は、ご自分でできました。' in check
    assert not check & set(own_sentences())


def test_japanese_labels_are_left_as_written(tmp_path):
    pytest.importorskip('torch')
    from asr.asr_model import read_manifest
    p = tmp_path / 'm.jsonl'
    p.write_text(json.dumps({'text': '10時に、90cc飲みました。', 'lang': 'ja'}, ensure_ascii=False) + '\n', encoding='utf-8')
    assert read_manifest(str(p))[0]['text'] == '10時に、90cc飲みました。'
