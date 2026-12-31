"""主語の無い日本語の訳に「私」（tôi）を足した行を、学習の前に直す（runner/own_subject.py）。文は全部この試験のために作った。"""
import gzip
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'runner'), os.path.join(ROOT, 'pipeline')]
import own_subject as S  # noqa: E402


@pytest.mark.parametrize('ja, vi, made', [
    # 体のこと・ようす・したことは、「私は → tôi」と「主語なし → 人を足さない」の 2 行にする
    ('親指がしびれます。', 'Tôi bị tê ngón cái.', [('私は親指がしびれます。', 'Tôi bị tê ngón cái.'), ('親指がしびれます。', 'Bị tê ngón cái.')]),
    ('昨日は庭の草を抜いた。', 'Hôm qua tôi nhổ cỏ trong vườn.', [('私は昨日は庭の草を抜いた。', 'Hôm qua tôi nhổ cỏ trong vườn.'), ('昨日は庭の草を抜いた。', 'Hôm qua đã nhổ cỏ trong vườn.')]),
    ('皿を洗いました。', 'Tôi rửa bát rồi.', [('私は皿を洗いました。', 'Tôi rửa bát rồi.'), ('皿を洗いました。', 'Rửa bát rồi.')]),
    ('皿を洗いました。', 'Tôi rửa bát.', [('私は皿を洗いました。', 'Tôi rửa bát.'), ('皿を洗いました。', 'Đã rửa bát.')]),              # 過去の印が無いと「洗いなさい」に読める
    ('かかとが乾いて割れています。', 'Gót chân của tôi bị khô nứt.', [('私はかかとが乾いて割れています。', 'Gót chân của tôi bị khô nứt.'), ('かかとが乾いて割れています。', 'Gót chân bị khô nứt.')]),
    ('雪が積もったので、電車で来ました。', 'Vì tuyết đọng nên chúng tôi đã đi tàu điện.',
     [('雪が積もったので、私たちは電車で来ました。', 'Vì tuyết đọng nên chúng tôi đã đi tàu điện.'), ('雪が積もったので、電車で来ました。', 'Vì tuyết đọng nên đã đi tàu điện.')]),
    ('鏡が曇っていて、床で滑った。', 'Gương bị mờ, tôi đã trượt trên sàn.', [('鏡が曇っていて、私は床で滑った。', 'Gương bị mờ, tôi đã trượt trên sàn.'), ('鏡が曇っていて、床で滑った。', 'Gương bị mờ, đã trượt trên sàn.')]),
    # 「〜は」がもうある文には「私は」を足さない（訳から外すだけ）
    ('納豆は食べられません。', 'Tôi không ăn được natto.', [('納豆は食べられません。', 'Không ăn được natto.')]),
    # 訳のほかの所で tôi が要るときは、「私は」を足すだけ
    ('肘に蚊がとまった。', 'Con muỗi đậu lên khuỷu tay bên trái tôi.', [('私は肘に蚊がとまった。', 'Con muỗi đậu lên khuỷu tay bên trái tôi.')]),
    # 書かれていない「ほかの人」まで足した訳は、どちらの形にもならない
    ('足湯のあと、靴下をはかせました。', 'Sau khi ngâm chân, tôi đã đi tất cho bác.', []),
    # 話し手だと分かる手がかり（頼み・希望・気持ち・これからすること）があれば、tôi が正しい
    ('窓を閉めてください。', 'Đóng cửa sổ giúp tôi.', None),
    ('冷たい麦茶が飲みたいです。', 'Tôi muốn uống trà lúa mạch lạnh.', None),
    ('毛布を足しておきますね。', 'Tôi đắp thêm chăn nhé.', None),
    ('これから布団を干します。', 'Bây giờ tôi phơi chăn.', None),
    ('床を拭きます。', 'Tôi lau sàn.', None),
    ('雷がこわいです。', 'Tôi sợ sấm.', None),
    ('触るな！', 'Đừng chạm vào tôi!', None),
    # 人が書かれている文と、tôi の無い訳は見ない
    ('私は皿を洗いました。', 'Tôi rửa bát rồi.', None),
    ('姉が皿を洗いました。', 'Chị tôi rửa bát rồi.', None),
    ('皿を洗いました。', 'Rửa bát rồi.', None),
    ('友達から「皿を洗いました」と聞いた。', 'Nghe bạn nói “Tôi rửa bát rồi”.', None),
])
def test_split(ja, vi, made):
    assert S.split(ja, vi) == made


def test_two_sentences_get_one_subject():
    """2 文とも tôi なら、「私は」は初めの文にだけ足す。"""
    assert S.split('昨日は庭の草を抜いた。腰が痛い。', 'Hôm qua tôi nhổ cỏ. Tôi bị đau lưng.') == [
        ('私は昨日は庭の草を抜いた。腰が痛い。', 'Hôm qua tôi nhổ cỏ. Tôi bị đau lưng.'), ('昨日は庭の草を抜いた。腰が痛い。', 'Hôm qua đã nhổ cỏ. Bị đau lưng.')]
    assert S.split('腰が痛い。', 'Tôi bị đau lưng. Đau lắm.') == [('私は腰が痛い。', 'Tôi bị đau lưng. Đau lắm.'), ('腰が痛い。', 'Bị đau lưng. Đau lắm.')]


ROW = {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '親指がしびれます。', 'domain': 'care'}
TOI, NONE = 'Tôi bị tê ngón cái.', 'Bị tê ngón cái.'


def test_fix_keeps_the_other_fields_and_the_other_directions():
    ne = {**ROW, 'tgt_lang': 'ne', 'target': 'मेरो बुढी औंला लाटो हुन्छ।'}
    back = {'src_lang': 'vi', 'tgt_lang': 'ja', 'source': TOI, 'target': ROW['source']}
    rows, n = S.fix([ne, {**ROW, 'target': TOI}, back, {**ROW, 'chosen': TOI, 'rejected': 'x'}, {'src_lang': 'ja', 'tgt_lang': 'vi', 'src': ROW['source'], 'tgt': TOI}])
    assert rows[0] is ne and rows[3] is back and n == {'2 行に分けた': 3}
    assert rows[1:3] == [{**ROW, 'source': '私は' + ROW['source'], 'target': TOI}, {**ROW, 'target': NONE}]
    assert rows[4:6] == [{**ROW, 'source': '私は' + ROW['source'], 'chosen': TOI, 'rejected': 'x'}, {**ROW, 'chosen': NONE, 'rejected': 'x'}]
    assert [(r['src'], r['tgt']) for r in rows[6:]] == [('私は' + ROW['source'], TOI), (ROW['source'], NONE)]


def test_rows_with_the_apps_rewording_keep_their_source():
    """アプリの言い換え（read）は原文から作ってあるので、原文には「私は」を足さない。"""
    r = {**ROW, 'read': '親指がしびれる。', 'glossary': []}
    assert S.fix([{**r, 'target': TOI}])[0] == [{**r, 'target': NONE}]
    rows, n = S.fix([{**r, 'source': '肘に蚊がとまった。', 'target': 'Con muỗi đậu lên khuỷu tay bên trái tôi.'}])
    assert rows == [] and n == {'捨てた': 1}


@pytest.fixture
def work(tmp_path):
    rows = [{**ROW, 'target': TOI}, {**ROW, 'source': '床を拭きます。', 'target': 'Tôi lau sàn.'}]
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    for fn in ('words.jsonl', 'talk.jsonl', 'eval_benchmark_x.jsonl', *S.KEEP):
        (tmp_path / fn).write_text(text, encoding='utf-8')
    with gzip.open(tmp_path / 'old.jsonl.gz', 'wt', encoding='utf-8') as f:
        f.write(text)
    return tmp_path, text


def _lines(p):
    with (gzip.open if p.suffix == '.gz' else open)(p, 'rt', encoding='utf-8') as f:
        return len(f.readlines())


def test_apply_touches_only_the_files_it_is_told(work, capsys):
    d, text = work
    os.link(d / 'words.jsonl', d / 'linked')
    S.apply(str(d), ['words.jsonl'])
    assert {p.name: _lines(p) for p in d.iterdir()} == {'words.jsonl': 3, 'linked': 2, 'talk.jsonl': 2, 'old.jsonl.gz': 2, 'eval_benchmark_x.jsonl': 2, S.KEEP[0]: 2}
    out = capsys.readouterr().out
    assert '1 ファイル' in out and '親指' not in out and 'ngón' not in out                                         # 文は出さない


def test_apply_to_all_leaves_the_questions_and_the_pinned_file(work):
    d, text = work
    S.apply(str(d), 'all')
    assert {p.name: _lines(p) for p in d.iterdir()} == {'words.jsonl': 3, 'talk.jsonl': 3, 'old.jsonl.gz': 3, 'eval_benchmark_x.jsonl': 2, S.KEEP[0]: 2}


def test_apply_stops_when_a_file_has_nothing_to_fix(work):
    """直すはずの材料に直す行が無ければ、版がちがう。黙って続けない。"""
    d, _ = work
    S.apply(str(d), ['words.jsonl'])
    with pytest.raises(SystemExit, match='words.jsonl'):
        S.apply(str(d), ['words.jsonl', 'talk.jsonl'])
    with pytest.raises(SystemExit, match='none.jsonl'):
        S.apply(str(d), ['none.jsonl'])


def test_the_plan_names_files_that_can_be_fixed():
    with open(os.path.join(ROOT, 'tools', 'tpu_train.json'), encoding='utf-8') as f:
        plan = json.load(f)
    assert plan.get('subject_fix', 'all') == 'all' or not set(plan['subject_fix']) & set(S.KEEP)
    pinned = {fn for r in plan['runs'] for fn in r.get('sha') or {}}
    assert pinned <= set(S.KEEP)                                                                                 # sha で固定した材料を書き換えると、学習の前に取り直しになる
