"""人の書き起こしの声の切り出し（asr/human_data.py）と、声を読む側だけの重みの混ぜ方（mix_eval.whole）。"""
import json
import os

import numpy as np
import pytest

from asr import human_data as hd, prep_data as pd


def test_best_keeps_the_longest_matching_stretches():
    ref, points = 'a b c d e f g h'.split(), [(0., 0, 0), (2., 2, 2), (4., 4, 4), (6., 6, 6), (8., 8, 8)]
    assert hd.best(points, 'a b x d e f g q'.split(), ref) == [(0, 4, 0.25)]                              # 少しの違いは、人の文を信じてまとめて残す
    assert hd.best(points, 'a b z z z z g h'.split(), ref, .2) == [(0, 1, 0.0), (3, 4, 0.0)]              # 合わない所だけを外す
    assert hd.best([(0., 0, 0), (20., 8, 8)], ref, ref) == []                                             # 長すぎる所は残さない


def test_join_keeps_each_part_readable(tmp_path):
    for i, d in enumerate(('talk', 'p0', 'p1')):
        w = pd.ShardWriter(str(tmp_path / d))
        e = w.add_array(np.full(1600 * (i + 1), .1, np.float32)) | {'dur': .1 * (i + 1), 'text': d, 'video': d, 'piece': False} | ({'set': 'lecture'} if i else {})
        w.close()
        os.makedirs(tmp_path / d / 'manifests')
        for k in ('train', 'eval'):
            pd.write_jsonl(str(tmp_path / d / f'manifests/{k}_talk.jsonl'), [e])
        (tmp_path / d / 'part.json').write_text('{}')
    rep = hd.join(str(tmp_path / 'out'), str(tmp_path / 'talk'), [str(tmp_path / 'p0'), str(tmp_path / 'p1')])
    assert rep['train'] == 3 and set(rep['sets']) == {'vote', 'lecture'}
    rows = [json.loads(line) for line in open(tmp_path / 'out/manifests/train_talk.jsonl', encoding='utf-8')]
    assert len({e['shard'] for e in rows}) == 3
    assert all((tmp_path / 'out/shards' / e['shard']).stat().st_size == e['len'] for e in rows)


def test_encoder_only_weights_leave_the_writer_alone():
    torch = pytest.importorskip('torch')
    from asr import mix_eval as mx
    base = {'encoder.a': torch.zeros(1), 'joint.b': torch.zeros(1)}
    a, b = mx.whole([{'state_dict': {'joint.b': torch.ones(1)}}, {'state_dict': {'encoder.a': torch.ones(1) * 4}, 'only_part': True}], base)
    got = mx.mix(a, b, .5)
    assert got['encoder.a'].item() == 2 and got['joint.b'].item() == 1


def test_numbers_stay_when_talk_fills_the_quota(tmp_path):
    pytest.importorskip('torch')
    from asr import train_asr as ta

    def write(root, name, rows):
        w = pd.ShardWriter(str(tmp_path / root))
        rows = [w.add_array(np.full(1600, .1, np.float32)) | {'dur': .1} | r for r in rows]
        w.close()
        os.makedirs(tmp_path / root / 'manifests', exist_ok=True)
        pd.write_jsonl(str(tmp_path / root / f'manifests/{name}.jsonl'), rows)
    write('base', 'train_real', [{'text': '५ जना' if i < 5 else 'पानी', 'src': 'openslr54'} for i in range(20)])
    write('rl', 'rl_pos', [{'text': 'क', 'src': 'tts'}] * 10)
    write('rl2', 'rl_neg', [{'text': '', 'src': 'noise'}])
    os.replace(tmp_path / 'rl2/manifests/rl_neg.jsonl', tmp_path / 'rl/manifests/rl_neg.jsonl')
    write('count', 'train_count', [{'text': '५', 'src': 'tts_count'}] * 5)
    write('talk', 'train_talk', [{'text': 'ख', 'src': 'talk'}] * 200)
    got, mix = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, count=str(tmp_path / 'count'), talk=str(tmp_path / 'talk'))
    assert mix['count_real'] == 5 and sum(e['text'] == '५ जना' for e in got) == 5
    assert mix['talk'] == mix['real_replay'] - 5


def test_placed_files_are_read_as_spoken(tmp_path, monkeypatch):
    pa, sf = pytest.importorskip('pyarrow'), pytest.importorskip('soundfile')
    import io

    import pyarrow.parquet as pq
    b = io.BytesIO()
    sf.write(b, np.random.default_rng(0).normal(0, .1, 16000), 16000, format='WAV')
    rows = [{'audio_filepath': {'bytes': b.getvalue(), 'path': ''}, 'verbatim': t, 'speaker_id': 's'} for t in ('एक', 'दुई [laugh]', 'तीन', '')]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / 'train-00000-of-00073.parquet')
    monkeypatch.setitem(hd.PLACED, 'voices', (str(tmp_path / 'train-*-of-*.parquet'), 'audio_filepath', 'verbatim', 'speaker_id'))
    got = [t for i in range(2) for x, t, who in hd.clips('voices', i, 2) if len(x) and who == 's']
    assert sorted(got) == ['एक', 'तीन']            # 印の付いた文と、空の文は使わない
