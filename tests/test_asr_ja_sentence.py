"""介護の用語を文と音で直す仕組み（asr/sentence_repair.py）と、アプリ用にまとめる所（asr/sentence_pack.py）、読み上げの文（asr/ja_read.py）。"""
import collections
import struct
import sys
import types

import numpy as np
import pytest

from asr import ja_context, ja_read, sentence_pack
from asr.sentence_repair import AROUND, NAMES, RULE, SUBJECTS, SentenceTerms, pairs, signs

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
    np.savez(tmp_path / 'a.npz', words=np.array(['軟便']), subject=np.zeros(SUBJECTS, np.int8), around=np.zeros((1, AROUND), np.int8))
    np.savez(tmp_path / 'reader.npz', units=UNITS, mu=zero, sd=zero + 1, aw=np.eye(n, dtype=np.float32), ab=zero, cw=np.zeros((n, n, 5), np.float32), cb=zero,
             ow=out, ob=np.zeros((2, len(UNITS)), np.float32))

    def build(line, **weights):
        with open(tmp_path / 'rule.tsv', 'w', encoding='utf-8') as f:
            f.write(f'line\t{line}\nconst\t0\n' + ''.join(f"{name}\t{weights.get(name, 0)}\n" for name in NAMES))
        return SentenceTerms(VOCAB, str(tmp_path / 'reader.npz'), str(tmp_path / 'a.bin'), str(tmp_path / 'rule.tsv'))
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


def test_the_opposite_side_needs_a_lead(make):
    """健側と患側は、もう一方よりはっきり点が高いときだけ書く。"""
    terms = make(-8, gap=1)
    terms.terms, terms.later = [('健側', None, 4, 0.0), ('患側', None, 4, 0.0)], [True, True]

    def sides(healthy, affected):
        return terms.choose('縁側から', [(k, 0, 2, [gap, *[0] * (len(NAMES) - 1)]) for k, gap in enumerate((healthy, affected))])[0]
    assert (sides(-2, -4), sides(-4, -2)) == ('健側から', '患側から')
    assert sides(-2, -3) == sides(-3, -2) == '縁側から'


def test_both_ways_agree(make):
    """音だけの直しも同じ用語にするときは、低い線で直す。"""
    terms = make(9, letters=.25)                                                          # 「軟便」の点は .5
    near = [(0, 0, 2, [-6.0, .1, 0, 0, 0, 2, *[0] * (len(NAMES) - 6)])]
    assert terms.choose('顔面が', near)[0] == '軟便が'
    near[0][3][0] = -15.0                                                                 # 音だけの直しは、-16 に届かない
    assert terms.choose('顔面が', near)[0] == '顔面が'
    near[0][3][0], terms.later[0] = -6.0, True                                            # 音だけの直しが使わない行
    assert terms.choose('顔面が', near)[0] == '顔面が'


def test_words_beside(make):
    assert pairs('清拭') == [9318] and pairs('部屋') == [8804]                            # アプリの sentence_repair.rs の試験と同じ番号
    terms = make(0)
    terms.care = np.zeros(SUBJECTS)
    terms.care[pairs('部屋') + pairs('屋で') + pairs('で清')] = 1.5, -.5, 5
    terms.around[0][signs('部屋')] = 3
    assert terms.beside(0, '部屋で ', '、部屋で') == [1.0, 12.0]                          # 同じ並びは 1 回。直す所にかかる並びは数えない


def test_signs_of_substance():
    assert signs('してください。') == [0] and signs('部') == [0, 2411]                    # 話し方だけの文は、始めの点だけ
    assert len(signs('部屋')) == 4 and {*signs('部#屋')} == {*signs('部屋')} - {pairs('部屋')[0] * AROUND // SUBJECTS}


def test_tables_of_words_beside(monkeypatch):
    pytest.importorskip('sklearn')
    monkeypatch.setattr(ja_context, 'terms', lambda: ['白癬', '疥癬'])
    web = ['足の爪の白癬に薬を塗ります'] * 30 + ['疥癬の人は最後に入ります'] * 30
    t = ja_context.tables(web, ['白癬の薬を塗ります'], ['今日は電車で映画を見ます'] * 60)

    def points(word, text):
        return t['around'][t['words'].tolist().index(word)][signs(text)].sum() / 20
    assert points('白癬', '足の爪の#に薬を塗ります') > 1 > -1 > points('疥癬', '足の爪の#に薬を塗ります')
    assert points('疥癬', '#の人は最後に入ります') > 1 > -1 > points('白癬', '#の人は最後に入ります') and points('白癬', '電車で映画を見ます') < -1
    assert t['subject'][pairs('薬を')[0]] > 20 > t['subject'][pairs('映画')[0]] and t['subject'][pairs('白癬')[0]] < 10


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
    reader, rest = b[16 + n:16 + n + m], b[16 + n + m:]
    assert reader[:8] == b'MJSR1\0\0\0' and struct.unpack('<3I', reader[8:20]) == (7, 7, 6)
    assert np.frombuffer(reader[20:69], np.int8).reshape(7, 7).tolist() == (127 * np.eye(7)).tolist()
    assert reader.endswith('\n'.join(UNITS).encode())
    size = 4 + SUBJECTS + AROUND + len('軟便'.encode())
    assert struct.unpack('<2I', rest[:8]) == (size, 1) and rest[4:4 + size].endswith('軟便'.encode())
    assert rest[4 + size:] == sentence_pack.statistics(str(tmp_path / 'a.arpa'))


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


def test_an_act_is_not_changing_clothes():
    """「叩く行為」「不潔行為」の行為を、同じ音の更衣にしない。アプリの同じ試験と同じ文。"""
    from asr.sentence_repair import is_action
    assert all(is_action(s, '更衣') for s in ('着替えのときに、叩く', 'その', 'トイレで不潔', '服を破る'))
    assert not any(is_action(s, '更衣') for s in ('', '今朝の', '汗をかいたので、', 'もう一度', 'もう', 'まず', 'お風呂の前に', '早く'))
    assert not is_action('不潔', '清拭')
