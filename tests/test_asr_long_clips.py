"""長い録音の切り分け（asr/long_clips.py）と、学習側の取り込み（train_asr.real_entries）。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
np = pytest.importorskip('numpy')
pytest.importorskip('soundfile')
from asr import long_clips as lc  # noqa: E402

REF = [f'शब्द{c}' for c in 'कखगघचछजझटठडढतथदधनपफब']  # 20 語


def recording(pause_after: dict[int, float], word_s: float = 0.7):
    """1 語 word_s 秒の音と、指定した語の後ろの無音で録音を作る。(音, 語ごとの時刻) を返す。"""
    rng, x, words, t = np.random.default_rng(0), [], [], 0.0
    for i, w in enumerate(REF):
        x.append(rng.standard_normal(int(word_s * lc.SR)).astype(np.float32) * 0.2)
        words.append((w, t + 0.05, t + word_s - 0.1))
        gap = pause_after.get(i, 0.0)
        x.append(rng.standard_normal(int(gap * lc.SR)).astype(np.float32) * 0.0005)
        t += word_s + gap
    return np.concatenate(x), words


def test_cuts_in_the_pause_and_splits_the_text_there():
    x, words = recording({3: 0.3, 9: 0.4})
    parts = lc.split(x, words, REF)
    assert [t.split() for _, t, _ in parts] == [REF[:10], REF[10:]]  # 1 回で済み、残りも 11.6 秒以内に収まる所
    assert abs(len(parts[0][0]) / lc.SR - (10 * 0.7 + 0.3 + 0.2)) < 0.05 and sum(len(y) for y, _, _ in parts) >= len(x) - 2
    assert all(c == 0 for _, _, c in parts)


def test_no_cut_where_the_words_differ_from_the_right_text():
    x, words = recording({9: 0.4})
    words[9] = ('अर्कै', *words[9][1:])   # 切れ目のすぐ前が、正しい文と違って聞こえた → そこでは切らない
    assert lc.split(x, words, REF) == []
    x, words = recording({})             # 間が無い → 切らない
    assert lc.split(x, words, REF) == []


def test_words_from_pieces():
    assert lc.words_of([' पू', 'र्व', 'मा', ' म'], [0.9, 1.0, 1.2, 1.5]) == [('पूर्वमा', 0.9, 1.2), ('म', 1.5, 1.5)]


def test_trainer_reads_the_pack_and_repeats_natural_sentences(tmp_path):
    pytest.importorskip('torch')
    from asr import train_asr as ta
    data, extra = tmp_path / 'data', tmp_path / 'extra'
    for d in (data, extra):
        (d / 'manifests').mkdir(parents=True)
        (d / 'shards').mkdir()
        (d / 'shards' / 'audio_000.bin').write_bytes(b'x' * 100)
    row = dict(shard='audio_000.bin', off=0, len=50, dur=3.0, text='घर')

    def put(d, name, rows):
        (d / 'manifests' / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    put(data, 'train_real.jsonl', [dict(row, src='openslr54')] * 8 + [dict(row, src='fleurs_train')])
    put(data, 'train_tts.jsonl', [])
    put(extra, 'train_extra.jsonl', [dict(row, src='fleurs_train'), dict(row, src='fleurs_train', off=90)])  # 2 本目は途中までしか届いていない
    ent, mix = ta.build_entries(str(data), 0.1, 0.2, 1, None, extra=str(extra), fleurs_rep=3)
    fl = [e for e in ent if e.get('src') == 'fleurs_train']
    assert mix['real'] == 8 + 2 * 3 and mix['fleurs'] == len(fl) == 6
    assert sum(e.get('root') == f'{extra}/shards' for e in fl) == 3
    assert ta.build_entries(str(data), 0.1, 0.2, 1, None)[1]['real'] == 9  # 無ければ今までどおり
