"""台本を訳した文の声（asr/script_data.py）と、学習への入れ方。"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from asr import prep_data as pd, script_data as sd


def talk_set(root):
    w = pd.ShardWriter(str(root))
    e = w.add_array(np.full(1600, .1, np.float32)) | {'dur': .1, 'text': 'ख', 'src': 'talk'}
    w.close()
    os.makedirs(root / 'manifests')
    pd.write_jsonl(str(root / 'manifests/train_talk.jsonl'), [e])
    (root / 'talk_report.json').write_text('{"finished": "old", "train": 1}')


def test_script_voices_join_the_talk_set(tmp_path, monkeypatch):
    pytest.importorskip('piper')
    talk_set(tmp_path / 'talk')
    (tmp_path / 'pairs.tsv').write_text('1\t1\ttrain\t水\tपानी पिउनुहोस्।\n2\t2\ttest\t水\tपानी पिउनुहोस्\n3\t3\ttest\t熱\tज्वरो छ।\n4\t4\ttrain\tx\tabc\n', encoding='utf-8')
    said = []

    class Voice:
        def synthesize(self, text, cfg):
            said.append((text, cfg.speaker_id))
            yield SimpleNamespace(audio_float_array=np.random.default_rng(0).normal(0, .1, 32000).astype(np.float32), sample_rate=16000)
    monkeypatch.chdir(tmp_path)
    rep = sd.make(str(tmp_path / 'out'), str(tmp_path / 'talk'), str(tmp_path / 'pairs.tsv'), voices={'google-medium': (Voice(), 18)})
    assert rep['finished'] != 'old' and rep['train'] == 1 and rep['script']['texts'] == 2      # 読めない文と、組分けをまたぐ同じ文は落ちる
    assert rep['script']['train'][0] == sd.RENDERS and rep['script']['eval'][0] == 1
    assert all(spk not in (16, 17) for t, spk in said if 'पानी' in t) and all(spk in (16, 17) for t, spk in said if 'ज्वरो' in t)
    rows = [json.loads(line) for line in open(tmp_path / 'out/manifests/train_script.jsonl', encoding='utf-8')]
    assert rows[0]['text'] == 'पानी पिउनुहोस्' and sum(e['len'] for e in rows) < (tmp_path / 'out/shards' / rows[0]['shard']).stat().st_size


def test_script_takes_the_place_of_care_sentences(tmp_path):
    pytest.importorskip('torch')
    from asr import train_asr as ta

    def write(root, name, rows):
        w = pd.ShardWriter(str(tmp_path / f'{root}_{name}'))
        rows = [w.add_array(np.full(1600, .1, np.float32)) | {'dur': .1} | r for r in rows]
        w.close()
        os.makedirs(tmp_path / root / 'manifests', exist_ok=True)
        pd.write_jsonl(str(tmp_path / root / f'manifests/{name}.jsonl'), rows)
    write('base', 'train_real', [{'text': 'पानी', 'src': 'openslr54'}] * 20)
    write('rl', 'rl_pos', [{'text': 'क', 'src': 'tts_rl'}] * 10)
    write('rl', 'rl_neg', [{'text': '', 'src': 'noise'}])
    write('rl', 'eval_care2', [{'text': 'ज्वरो', 'src': 'eval_care2'}])
    write('count', 'train_count', [{'text': '५', 'src': 'tts_count'}] * 8)
    write('talk', 'train_talk', [{'text': 'ख', 'src': 'talk'}] * 4)
    write('talk', 'train_script', [{'text': t, 'src': 'tts_script'} for t in ('ग', 'घ', 'ज्वरो')])
    got, mix = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, count=str(tmp_path / 'count'), talk=str(tmp_path / 'talk'), count_max=6)
    assert mix['script'] == 2 and mix['rl_pos'] == 12                                              # 測る文は入れない。全体の量は変わらない
    assert sum(e['text'] == 'क' for e in got) == 4 and not any(e['text'] == 'ज्वरो' for e in got)
