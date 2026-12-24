"""asr/sentence_learn.py: 用語を文と音で直す仕組みに学ばせるときの、材料の読み方と、重みの決め方。"""
import json

import pytest

np = pytest.importorskip('numpy')

from asr import sentence_learn      # noqa: E402
from asr.sentence_learn import fit, letter, material, parts, said      # noqa: E402


def test_a_sound_and_its_vowel():
    assert {m: parts(m) for m in ('カ', 'ギャ', 'ア', 'ン', 'ッ', 'ツ')} == {'カ': ('k', 'a'), 'ギャ': ('ɡʲ', 'a'), 'ア': ('', 'a'), 'ン': ('ン', ''), 'ッ': ('ッ', ''), 'ツ': ('ʦ', 'ɯ')}
    assert parts('ス')[1] == parts('ク')[1] == 'ɯ' and parts('ズ')[0] == parts('ゾ')[0]      # 記号の書き分け（ɨ と ɯ、ʣ と z）は、同じ音として学ぶ


def test_the_same_sentence_stays_together():
    assert [letter(n) for n in ('静か', '雑音', '普通の言葉+雑音', 'sentences', 'everyday')] == ['A'] * 5
    assert [letter(n) for n in ('B 静か', 'sentences_b', 'everyday_c', 'D 普通の言葉', 'chat', 'P quiet')] == ['B', 'B', 'C', 'D', 'chat', 'P quiet']


def test_material_from_a_folder(tmp_path):
    h = np.array([[1.0, -2.0], [3.0, 4.0], [5.0, 6.0]])
    scale = np.array([.5, .25])
    np.save(tmp_path / 'h.npy', (h / scale).astype(np.int8))
    np.save(tmp_path / 'scale.npy', scale)
    (tmp_path / 'rows.json').write_text(json.dumps([{'at': 1, 'frames': 2, 'kana': 'キョオワ', 'kind': 'fleurs', 'snr': 5.0, 'id': 'x'}]), encoding='utf-8')
    tables, rows = material([str(tmp_path)])
    q, at, n, moras, name, _ = rows[0]
    assert moras == ['キョ', 'オ', 'ワ'] and name == '人の声 雑音'
    assert (tables[q][0][at:at + n] * tables[q][1] == h[1:]).all()


def test_weights_follow_what_was_said():
    pytest.importorskip('sklearn')
    g, rows = np.random.default_rng(0), []
    for k in range(200):
        good = k % 2 == 0
        x = [float(g.normal(2 if good else -2)), float(g.normal())]      # 1 つ目の手がかりだけが、本当に話された言葉かどうかを教える
        rows.append({'terms': [['体交']] if good else [], 'ref': '体交の時間です' if good else '太鼓をたたく', 'near': [[0, 0, 1, x]]})
    const, w = fit(rows, ['体交'])
    assert said('体交', rows[0]) and not said('体交', rows[1])
    assert w[0] > 1 and abs(w[1]) < .5 and abs(const) < 1


def test_a_finished_reader_goes_on_learning(tmp_path, capsys):
    """続けて学ばせると、前の部品と同じ拍の表で、前の読み方から始まる。"""
    pytest.importorskip('torch')
    rows, at = [], 0
    for i in range(60):
        rows.append({'id': f's{i}', 'kind': 'own', 'snr': None, 'kana': 'カナ', 'at': at, 'frames': 6})
        at += 6
    h = np.random.default_rng(0).standard_normal((at, 1024)).astype(np.float32)
    np.save(tmp_path / 'h.npy', h)
    (tmp_path / 'rows.json').write_text(json.dumps(rows), encoding='utf-8')
    a, b = str(tmp_path / 'a.npz'), str(tmp_path / 'b.npz')
    sentence_learn.reader(a, [str(tmp_path)], .5, hidden=8)
    last = capsys.readouterr().out.strip().splitlines()[-1].split('読みまちがい ')[1]
    sentence_learn.reader(b, [str(tmp_path)], 0, start=a)
    assert f'始め 拍の読みまちがい {last}' in capsys.readouterr().out
    a, b = np.load(a), np.load(b)
    assert a['units'].tolist() == b['units'].tolist() and all(np.allclose(a[k], b[k]) for k in a.files if k != 'units')
