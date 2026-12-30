"""asr/ja_data.py と asr/ja_train.py: 日本語のモデルの写しに学ばせる材料と、採用の決まり。"""
import ast
import copy
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
pytest.importorskip('soundfile')

from asr import ja_train  # noqa: E402

NOW = {'cer': {k: 5.0 for k in ja_train.WORSE}, 'empty': 2, 'wrote': 1, 'silent': 120, 'terms': {'quiet': 90.0, 'noise': 80.0}}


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


def test_the_short_trial_runs_the_same_training_and_keeps_nothing(tmp_path, monkeypatch):
    from asr import gpu_trial
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    gpu_trial.kernel(str(tmp_path), 'abc', ja=True)
    code, meta = (tmp_path / 'entry.py').read_text(encoding='utf-8'), json.load(open(tmp_path / 'kernel-metadata.json'))
    assert meta['id'] == 'u/magi-asr-ja-trial' and meta['kernel_sources'] == ['u/magi-asr-ja-data'] and meta['is_private']
    assert code.count(repr(ja_train.TRAIN_ARGS + gpu_trial.JA_SHORT)) == 2 and repr(ja_train.TRAIN_ARGS) + ', wall_ts' not in code
    assert f'threading.Timer({gpu_trial.JA_LIMIT_S}, _late)' in code and '__LIMIT_S__' not in code
    assert code.rstrip().endswith("shutil.rmtree(f'{OUT}/ck', ignore_errors=True)\nsys.exit(0)")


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


def test_the_judge_adds_the_shards_and_takes_the_best_share(tmp_path):
    from asr import ja_judge

    def files(share, right, wrote):
        for k in (0, 1):
            c = {s: [5, 100, 1, 9, 0, 0] for s in ja_train.WORSE} | {'noise': [0, 0, 60 - wrote * k, wrote * k, 0, 0]}
            c |= {'terms_quiet': [0, 50, 0, 5, 10, 9], 'terms_noise': [0, 50, 0, 5, 10, right]}
            p = tmp_path / f'n-{share}-{k}.json'
            p.write_text(json.dumps({'share': share, 'counts': c}))
            yield str(p)
    all_ = ja_judge.total([*files(0.0, 6, 1), *files(.3, 7, 1), *files(.5, 8, 1), *files(.7, 9, 2), *files(1.0, 6, 0)])
    assert all_[0.0]['cer']['conv'] == 5.0 and all_[.5]['terms'] == {'quiet': 90.0, 'noise': 80.0}
    assert ja_judge.best(all_) == .5            # 0.7 は声の無い音に 2 本書いた
    with pytest.raises(AssertionError):
        ja_judge.total([str(tmp_path / 'n-0.0-0.json'), str(tmp_path / 'n-0.3-0.json'), str(tmp_path / 'n-0.3-1.json')])


def test_the_limit_on_writing_from_noise_grows_with_the_clips():
    many = {**NOW, 'silent': 600, 'terms': {'quiet': 90.0, 'noise': 90.0}}
    assert not ja_train.judge(NOW, {**many, 'wrote': 5}) and ja_train.judge(NOW, {**many, 'wrote': 6})


def test_readings_of_texts_with_latin_letters_are_not_counted():
    """「USA」を「アメリカ」と書いても、読みの誤りにしない（12-26 に、この 1 本で判定が変わっていた）。"""
    pytest.importorskip('jacer')
    pytest.importorskip('soundfile')
    from asr.ja_judge import count
    from asr.ja_more import latin
    rows = [{'wav': 'a', 'set': 'read', 'text': 'USA体操協会です。'}, {'wav': 'b', 'set': 'read', 'text': '体操協会です。'}]
    both, one = (count(rs, {'a': 'アメリカ体操協会です', 'b': '体操の会です'})['read'] for rs in (rows, rows[1:]))
    assert both[:2] == one[:2] and both[3] == 2 and one[0] > 0
    assert latin('ＵＳＡ') and not latin('体操を 3 回、アメリカで。')


def test_the_judge_counts_terms_and_silence():
    pytest.importorskip('jacer')
    from asr.ja_judge import count
    rows = [{'wav': 'a', 'set': 'terms_noise', 'text': '褥瘡の処置をします。'}, {'wav': 'b', 'set': 'noise', 'text': ''}, {'wav': 'c', 'set': 'short', 'text': 'はい。'}]
    c = count(rows, {'a': '褥瘡の処置をします', 'b': 'あ', 'c': ''})
    assert c['terms_noise'][2:] == [0, 1, 1, 1] and c['noise'] == [0, 0, 0, 1, 0, 0] and c['short'][2:4] == [1, 0] and c['short'][0] > 0


def test_hard_voices_for_one_of_the_parallel_runs():
    """JA_HARD を付けた 1 本だけが、小さな声・離れた声を学ぶ。"""
    import subprocess
    code = 'from asr import ja_train as t; a = t.TRAIN_ARGS; print("--hard" in a and a[a.index("--hard") + 1], a[a.index("--p-behind") + 1])'
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    said = [subprocess.run([sys.executable, '-c', code], cwd=root, env={**os.environ, **e}, capture_output=True, text=True, check=True).stdout.split() for e in ({}, {'JA_HARD': 'soft,far'})]
    assert said == [['False', '0.4'], ['soft,far', '0.25']]


@pytest.mark.parametrize('kind', ['soft', 'far'])
def test_hard_voice_keeps_length_and_is_harder(kind):
    from asr import augment
    rng = np.random.default_rng(0)
    x = np.zeros(32000, np.float32)
    x[8000:20000] = 0.3 * np.sin(np.arange(12000) * .2) * np.hanning(12000)
    y = augment.HARD[kind](x, rng)
    quiet = lambda v: float(np.sqrt(np.mean(v[24000:] ** 2)))  # noqa: E731
    assert len(y) == len(x) and y.dtype == np.float32 and np.isfinite(y).all() and quiet(y) > quiet(x) + 1e-3
