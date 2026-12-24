"""介護の用語を文と音で直す仕組み（asr/sentence_repair.py）と、アプリ用にまとめる所（asr/sentence_pack.py）、読み上げの文（asr/ja_read.py）。"""
import collections
import struct
import sys
import types

import numpy as np
import pytest

from asr import ja_read, sentence_pack
from asr.sentence_repair import NAMES, RULE, SentenceTerms

UNITS = ['', 'ナ', 'ン', 'ベ', 'ガ', 'メ']
VOCAB = ['顔', '面', '軟', '便', 'が']
NANBEN = ['ナ', 'ン', 'ベ', 'ン']


@pytest.fixture
def make(tmp_path, monkeypatch):
    """入ってきた数をそのまま音として読む部品と、1 文字ずつの出やすさだけの統計で作る。"""
    class Model:
        def __init__(self, path):
            pass

        def score(self, text):
            return sum({'軟': -1, '便': -1, 'が': -1, '顔': -2, '面': -2}.get(c, -3) for c in text.split())

    monkeypatch.setitem(sys.modules, 'kenlm', types.SimpleNamespace(Model=Model))
    n, out = len(UNITS) + 1, np.zeros((2, len(UNITS), len(UNITS) + 1), np.float32)
    out[0, range(len(UNITS)), range(len(UNITS))] = 1          # フレームの前半は、その音
    out[1, 0, len(UNITS)] = 1                                 # 後半は、いつも「何もない」
    zero = np.zeros(n, np.float32)
    np.savez(tmp_path / 'reader.npz', units=UNITS, mu=zero, sd=zero + 1, aw=np.eye(n, dtype=np.float32), ab=zero, cw=np.zeros((n, n, 5), np.float32), cb=zero,
             ow=out, ob=np.zeros((2, len(UNITS)), np.float32))

    def build(line, **weights):
        with open(tmp_path / 'rule.tsv', 'w', encoding='utf-8') as f:
            f.write(f'line\t{line}\nconst\t0\n' + ''.join(f"{name}\t{weights.get(name, 0)}\n" for name in NAMES))
        return SentenceTerms(VOCAB, str(tmp_path / 'reader.npz'), 'none', str(tmp_path / 'rule.tsv'))
    return build


def repair(terms, said, gap=60, keep=()):
    """「顔面が」と書かれた 4 フレーム。1 フレームに音 1 つずつ。軟便の確からしさは gap だけ低い。"""
    lp = np.full((4, len(VOCAB) + 1), -60.0)
    for t, (hot, other) in enumerate([(0, 2), (5, 5), (1, 3), (4, 4)]):
        lp[t, other], lp[t, hot] = -.1 - gap / 2, -.1
    h = np.array([[9.0 * (u == s) for u in UNITS] + [9.0] for s in said])
    text, fixes = terms.repair(lp, h, [(0, 0), (1, 2), (4, 3)], keep)
    return text, [(f[0], f[3]) for f in fixes]


def test_only_the_writable_term_is_left(make):
    assert [t[0] for t in make(0).terms] == ['軟便']


def test_found_by_the_sounds_alone(make):
    terms = make(1, found_by_reader=1, read=.5)
    assert repair(terms, NANBEN) == ('軟便が', [('顔面', True)])
    assert repair(terms, ['ナ', 'ン', 'メ', 'ン'])[0] == '顔面が'                       # 1 音ちがい: 見るが、足りない
    assert repair(make(-4, found_by_reader=1, read=.5), ['ナ', 'ン', 'メ', 'ン'])[0] == '軟便が'
    assert repair(make(-99), ['ガ', 'ン', 'メ', 'ン'])[0] == '顔面が'                   # 2 音ちがい: 見ない
    assert repair(terms, NANBEN, keep=['顔面'])[0] == '顔面が'


def test_found_by_the_model(make):
    terms = make(-7, gap=1)
    assert repair(terms, NANBEN, gap=6) == ('軟便が', [('顔面', False)])
    assert repair(terms, NANBEN, gap=8)[0] == '顔面が'


@pytest.mark.parametrize('name', ['sentence', 'word', 'sentence>0', 'word>0'])
def test_the_sentence_decides(make, name):
    """2 文字とも 10 倍出やすい: 自然対数で 4.6。"""
    assert repair(make(4.6, **{name: 1}), NANBEN, gap=6)[0] == '軟便が'
    assert repair(make(4.7, **{name: 1}), NANBEN, gap=6)[0] == '顔面が'


def test_the_table_has_every_weight():
    rows = [r.rstrip('\n').split('\t') for r in open(RULE, encoding='utf-8') if r[0] != '#']
    assert sorted(r[0] for r in rows) == sorted((*NAMES, 'line', 'const'))
    assert all(float(r[1]) < 100 for r in rows)


ARPA = '''\\data\\
ngram 1=6

\\1-grams:
-3\t<unk>\t0
0\t<s>\t-0.5
-1\t</s>\t0
-2\t拭\t-0.25
-1\t正\t-0.125
-2\t清\t-0.375

\\2-grams:
-0.5\t<s> 清\t0
-0.25\t拭 </s>\t0
-0.25\t清 拭\t0

\\3-grams:

\\4-grams:

\\end\\
'''


def test_statistics_file(tmp_path):
    (tmp_path / 'a.arpa').write_text(ARPA, encoding='utf-8')
    b = sentence_pack.statistics(str(tmp_path / 'a.arpa'))
    assert b[:8] == b'MJCM1\0\0\0' and struct.unpack('<4I', b[8:24]) == (6, 3, 0, 0)
    chars = struct.unpack('<6I', b[24:48])
    assert chars == (0, 0, 0, ord('拭'), ord('正'), ord('清'))
    assert np.frombuffer(b[48:96], '<f4').tolist() == [-3, 0, 0, -.5, -1, 0, -2, -.25, -1, -.125, -2, -.375]
    n, = struct.unpack('<I', b[96:100])
    assert (n, list(b[100:106])) == (6, [0, 1, 0, 1, 0, 1])                             # <s>、拭、清 に 1 つずつ続きがある
    assert np.frombuffer(b[106:112], '<u2').tolist() == [5, 2, 3]                       # 清、</s>、拭
    table, step = np.frombuffer(b[112:112 + 1024], '<f4'), b[1136:1139]
    assert [float(table[i]) for i in step] == [-.5, -.25, -.25]


def test_one_file_for_the_app(tmp_path, make):
    make(0)
    (tmp_path / 'a.arpa').write_text(ARPA, encoding='utf-8')
    b = sentence_pack.pack(str(tmp_path / 'reader.npz'), str(tmp_path / 'a.arpa'), str(tmp_path / 'rule.tsv'))
    assert b[:8] == b'MJST1\0\0\0'
    n, = struct.unpack('<I', b[8:12])
    assert b[12:12 + n] == (tmp_path / 'rule.tsv').read_bytes()
    m, = struct.unpack('<I', b[12 + n:16 + n])
    reader = b[16 + n:16 + n + m]
    assert reader[:8] == b'MJSR1\0\0\0' and struct.unpack('<3I', reader[8:20]) == (7, 7, 6)
    assert np.frombuffer(reader[20:69], np.int8).reshape(7, 7).tolist() == (127 * np.eye(7)).tolist()
    assert reader.endswith('\n'.join(UNITS).encode())
    assert b[16 + n + m:] == sentence_pack.statistics(str(tmp_path / 'a.arpa'))


def test_sentences_to_read():
    rows = ja_read.items()
    assert len({r['id'] for r in rows}) == len(rows) == 109
    assert {r['half'] for r in rows} == {'tune', 'check'} and not any('|' in r['text'] or '{' in r['text'] for r in rows)
    assert set(ja_read.EVERYDAY) <= {r['id'] for r in rows}
    assert all(word in next(r['text'] for r in rows if r['id'] == i) for i, word in ja_read.EVERYDAY.items())
    # 同じ文が、合わせる側と確かめる側の両方に入らない
    halves = collections.defaultdict(set)
    for r in rows:
        halves[r['text']].add(r['half'])
    assert all(len(h) == 1 for h in halves.values())


def test_numbers_and_longest_terms():
    assert ja_read.plain('三十八度二分') == ja_read.plain('38度2分') and ja_read.plain('百三十八') == '138'
    assert ja_read.terms_in('側臥位と座位', ['臥位', '側臥位', '座位']) == ['側臥位', '座位']
