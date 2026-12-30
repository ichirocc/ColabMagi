"""話し声の正解文の多数決（asr/vote_data.py）。"""
import json
import os
import sys
from types import SimpleNamespace as NS

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('soundfile')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import vote_data as vd  # noqa: E402

A = 'म आज बिहान बजार गएको थिएँ'


def test_word_by_word():
    assert vd.vote([A, A, 'म आज बिहान बजार गाको छु']) == A
    assert vd.vote(['म आज बिहान बजार गाको थिएँ', A, A, 'म भोलि बिहान बजार गएको थिएँ']) == A       # どの文にも誤りがあっても、語ごとに選べる
    assert vd.vote([A, 'म आज बिहान बजार थिएँ', 'म आज बिहान बजार थिएँ']) == 'म आज बिहान बजार थिएँ'      # 書かなかった、も 1 票
    assert vd.vote(['आज बिहान बजार गएको थिएँ', A, A]) == A                                           # 始めの文に無い語も足せる
    assert vd.vote(['हो', 'हजुर']) == 'हो' and vd.vote(['', 'हो', 'हो']) == 'हो' and vd.vote(['', '', 'हो']) == '' and vd.vote(['', '']) == ''


def test_which_texts_stay():
    far = 'हामी भोलि घर जान्छौं है'
    assert vd.verdict(A, A, A, [A, 'म आज बिहान बजार गाको थिएँ'], False) == ''
    assert vd.verdict(A, A, A, [far, far], False) == '食い違い'
    assert vd.verdict('', '', 'हो', ['', 'हो'], False) == '何も書かなかった'
    n = 'आज २५ जना आए हामी सबै'
    assert vd.verdict(n, n, n, ['आज २६ जना आए हामी सबै', n], False) == ''                             # 多言語モデルの数は当てにしない
    assert vd.verdict(n, 'आज २६ जना आए हामी सबै', n, [n, n], False) == '数の食い違い'
    assert vd.verdict('हजुर', '', 'हजुर', ['हजुर', 'हजु'], True) == ''                                    # 短い返事: 第 2 版が書かなくても、ほかの 1 つが同じなら残す
    assert vd.verdict('हजुर', '', 'हजुर', ['अजु', ''], True) == '短い返事の食い違い'


def test_every_clip_gets_a_text(monkeypatch):
    pytest.importorskip('torch')
    from asr import asr_model as am
    model = NS(eval=lambda: model)
    asr = NS(models=NS(ASRModel=NS(restore_from=lambda path, map_location: model)))
    for name, mod in {'nemo': NS(collections=NS(asr=asr)), 'nemo.collections': NS(asr=asr), 'nemo.collections.asr': asr}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    def transcribe(m, xs, batch_sec, device, with_ctc):
        texts = ['पच्चिस जना आए'] * len(xs)
        return (texts, ['हो'] * len(xs)) if with_ctc else texts
    monkeypatch.setattr(am, 'transcribe', transcribe)
    xs = [np.zeros(1600, np.float32)] * 300                                                           # 256 本ずつ聞かせる
    assert vd.hear('m.nemo', xs) == [['२५ जना आए'] * 300]
    assert vd.hear('m.nemo', xs, both=True) == [['२५ जना आए'] * 300, ['हो'] * 300]


def test_whole_set(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from asr import prep_data as pd
    talk, out = tmp_path / 'talk', tmp_path / 'out'
    sw = pd.ShardWriter(str(talk))
    said = [(A, False), ('हजुर', True), ('ठीक छ', False), (A + ' x', False), ('हामी घर जान्छौं भोलि बिहान', False)]
    rows = [sw.add_array(np.full(1600 * (i + 1), 0.1, np.float32)) | {'dur': 0.1 * (i + 1), 'text': t, 'src': 'talk', 'video': f'v{i}', 'trim': False, 'piece': p}
            for i, (t, p) in enumerate(said)]
    sw.close()
    pd.write_jsonl(f'{talk}/manifests/train_talk.jsonl', rows)
    pd.write_jsonl(f'{talk}/manifests/eval_talk.jsonl', rows[:1])
    (talk / 'talk_report.json').write_text(json.dumps({'finished': 'きのう'}))
    better = 'म आज बिहान बजार गएको थिइन'
    heard = {'new': [[better, '', 'ठीक छ', A + ' x', 'क ख ग घ ङ', better]], 'big': [[better, 'हजुर', '', A + ' x', 'च छ ज झ ञ', better]] * 2}
    lengths = []

    def hear(nemo, xs, ckpt='', both=False):
        lengths.append([len(x) for x in xs])
        return heard['big' if both else 'new']
    monkeypatch.setattr(vd, 'hear', hear)
    monkeypatch.setattr(vd, 'writable', lambda nemo: lambda t: 'x' not in t)
    rep = vd.build(str(talk), 'base', 'big', 'ckpt', str(out))
    assert lengths == [[1600, 3200, 4800, 6400, 8000, 1600]] * 2                                   # 学習用と評価用を、同じ順で聞かせる
    got = [json.loads(x) for x in open(f'{out}/manifests/train_talk.jsonl', encoding='utf-8')]
    assert [e['text'] for e in got] == [better, 'हजुर', 'ठीक छ']
    assert got[0] == rows[0] | {'text': better}                                                    # 音の場所などは、そのまま
    assert [json.loads(x)['text'] for x in open(f'{out}/manifests/eval_talk.jsonl', encoding='utf-8')] == [better]
    assert open(f'{out}/shards/audio_000.bin', 'rb').read() == open(f'{talk}/shards/audio_000.bin', 'rb').read()
    assert rep['train'] == 3 and rep['pieces'] == 1 and rep['from'] == 'きのう' and rep['changed'] == 2      # 学習用と評価用で、1 語ずつ直った
    assert rep['why'] == {'使う': 3, '書けない文字': 1, '食い違い': 1} and rep['why_pieces'] == {'使う': 1}
