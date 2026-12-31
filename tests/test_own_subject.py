"""主語の無い日本語の訳に「私」（tôi）を足した行を、学習の前に直す（runner/own_subject.py）。文は全部この試験のために作った。"""
import gzip
import json
import os
import re
import sys
import types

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
    ('手首をひねったので、湿布を貼っています。', 'Tôi bị trẹo cổ tay nên đang dán cao.', [('私は手首をひねったので、湿布を貼っています。', 'Tôi bị trẹo cổ tay nên đang dán cao.'), ('手首をひねったので、湿布を貼っています。', 'Bị trẹo cổ tay nên đang dán cao.')]),
    # 「〜は」がもうある文には「私は」を足さない（訳から外すだけ）
    ('納豆は食べられません。', 'Tôi không ăn được natto.', [('納豆は食べられません。', 'Không ăn được natto.')]),
    # 訳のほかの所で tôi が要るときは、「私は」を足すだけ
    ('肘に蚊がとまった。', 'Con muỗi đậu lên khuỷu tay bên trái tôi.', [('私は肘に蚊がとまった。', 'Con muỗi đậu lên khuỷu tay bên trái tôi.')]),
    # 動作の言葉で始まり、「しなさい」に読める訳は作らない（「私は」を足した行だけ）
    ('坂道を歩いて通っています。', 'Tôi đi bộ lên dốc đi làm.', [('私は坂道を歩いて通っています。', 'Tôi đi bộ lên dốc đi làm.')]),
    ('あめを一つだけなめました。', 'Tôi chỉ ngậm một viên kẹo.', [('私はあめを一つだけなめました。', 'Tôi chỉ ngậm một viên kẹo.')]),
    ('座布団を並べました。', 'Tôi chuẩn bị đệm ngồi.', [('私は座布団を並べました。', 'Tôi chuẩn bị đệm ngồi.'), ('座布団を並べました。', 'Đã chuẩn bị đệm ngồi.')]),   # chuẩn bị の bị は印ではない
    ('縁側も拭きました。', 'Tôi cũng lau hiên nhà.', [('私は縁側も拭きました。', 'Tôi cũng lau hiên nhà.'), ('縁側も拭きました。', 'Cũng đã lau hiên nhà.')]),
    ('腕が上がりません。', 'Tôi không giơ tay lên được.', [('私は腕が上がりません。', 'Tôi không giơ tay lên được.'), ('腕が上がりません。', 'Không giơ tay lên được.')]),
    ('米袋を運んで、肩が痛いです。', 'Tôi khiêng bao gạo nên đau vai.', [('私は米袋を運んで、肩が痛いです。', 'Tôi khiêng bao gạo nên đau vai.'), ('米袋を運んで、肩が痛いです。', 'Khiêng bao gạo nên đau vai.')]),
    ('毎朝、雨戸をあけています。', 'Sáng nào tôi cũng mở cửa chớp.', [('私は毎朝、雨戸をあけています。', 'Sáng nào tôi cũng mở cửa chớp.'), ('毎朝、雨戸をあけています。', 'Sáng nào cũng mở cửa chớp.')]),
    ('きれいなタオルがありません。', 'Tôi không có cái khăn nào sạch sẽ.', [('私はきれいなタオルがありません。', 'Tôi không có cái khăn nào sạch sẽ.'), ('きれいなタオルがありません。', 'Không có cái khăn nào sạch sẽ.')]),   # sạch sẽ の sẽ は「これから」ではない
    # 書かれていない医師は足さない
    ('ばね指だと言われました。', 'Bác sĩ nói tôi bị ngón tay cò súng.',
     [('私はばね指だと言われました。', 'Tôi được chẩn đoán là bị ngón tay cò súng.'), ('ばね指だと言われました。', 'Được chẩn đoán là bị ngón tay cò súng.')]),
    # 書かれていない「ほかの人」まで足した訳は、どちらの形にもならない
    ('足湯のあと、靴下をはかせました。', 'Sau khi ngâm chân, tôi đã đi tất cho bác.', []),
    # 話し手だと分かる手がかり（頼み・希望・気持ち・これからすること）があれば、tôi が正しい
    ('窓を閉めてください。', 'Đóng cửa sổ giúp tôi.', None),
    ('冷たい麦茶が飲みたいです。', 'Tôi muốn uống trà lúa mạch lạnh.', None),
    ('毛布を足しておきますね。', 'Tôi đắp thêm chăn nhé.', None),
    ('これから布団を干します。', 'Bây giờ tôi phơi chăn.', None),
    ('床を拭きます。', 'Tôi lau sàn.', None),
    ('雪なので、長靴をはきます。', 'Trời có tuyết nên tôi sẽ đi ủng.', None),
    ('眠いので、縁側で横になります。', 'Tôi buồn ngủ nên sẽ nằm ở hiên nhà.', None),
    ('土曜は縁日へ出かける予定です。', 'Thứ bảy tôi định đi hội chợ.', None),
    ('梅干しは食べません。', 'Tôi không ăn mơ muối.', None),
    ('押し入れを片づけなくては。', 'Tôi phải dọn tủ âm tường.', None),
    # 自分の経験・我慢・事情を話して聞かせる形も、話し手のこと
    ('能登には行ったことがないです。', 'Tôi chưa từng đến Noto.', None),
    ('この蒸し暑さには我慢できない。', 'Tôi không chịu nổi cái oi bức này.', None),
    ('昨日、鍋を焦がしたんです。', 'Hôm qua tôi làm cháy nồi.', None),
    ('障子は張り替えたよ。', 'Tôi dán lại cửa giấy rồi.', None),
    ('いいえ、寄りませんでした。', 'Không, tôi không ghé qua.', None),
    ('道に迷いました。', 'Tôi bị lạc đường.', [('私は道に迷いました。', 'Tôi bị lạc đường.'), ('道に迷いました。', 'Bị lạc đường.')]),   # 迷う（決められない）ではない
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
    for fn in ('words.jsonl', 'talk.jsonl', 'eval_benchmark_x.jsonl', 'external_bench_x.jsonl', *S.KEEP):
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
    assert {p.name: _lines(p) for p in d.iterdir()} == {'words.jsonl': 3, 'linked': 2, 'talk.jsonl': 2, 'old.jsonl.gz': 2, 'eval_benchmark_x.jsonl': 2, 'external_bench_x.jsonl': 2, S.KEEP[0]: 2}
    out = capsys.readouterr().out
    assert '1 ファイル' in out and '親指' not in out and 'ngón' not in out                                         # 文は出さない


def test_apply_to_all_leaves_the_questions_and_the_pinned_file(work):
    d, text = work
    S.apply(str(d), 'all')
    assert {p.name: _lines(p) for p in d.iterdir()} == {'words.jsonl': 3, 'talk.jsonl': 3, 'old.jsonl.gz': 3, 'eval_benchmark_x.jsonl': 2, 'external_bench_x.jsonl': 2, S.KEEP[0]: 2}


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
    for fn in filter(None, map(plan.get, ('drop_rows', 'who_rows'))):
        with open(os.path.join(ROOT, 'tools', fn), encoding='utf-8') as f:
            rows = f.read().split()
        assert rows == sorted(set(rows)) and all(re.fullmatch(r'[0-9a-f]{64}', x) for x in rows)                   # 文そのものは書かない
    pinned = {fn for r in plan['runs'] for fn in r.get('sha') or {}}
    assert pinned <= set(S.KEEP)                                                                                 # sha で固定した材料を書き換えると、学習の前に取り直しになる


def test_public_translations_lose_the_row_and_get_no_new_text(tmp_path):
    """公開の人の訳（映画の会話など）は、読んで確かめた文でないので、直した文は作らずに外す。"""
    rows = [{'src_lang': 'ja', 'tgt_lang': 'vi', 'source': 'ゆうべ釘を踏みました。', 'target': 'Đêm qua tôi giẫm phải đinh.'}, {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '霧が出ています。', 'target': 'Trời có sương mù.'}]
    for fn in ('pivot_human_talk.jsonl', 'mine.jsonl'):
        (tmp_path / fn).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    done = S.apply(str(tmp_path), 'all')
    read = lambda fn: [json.loads(x) for x in (tmp_path / fn).read_text(encoding='utf-8').splitlines()]
    assert done['pivot_human_talk.jsonl'] == {'捨てた': 1} and read('pivot_human_talk.jsonl') == rows[1:]
    assert len(read('mine.jsonl')) == 3


def test_who_a_translation_adds_or_loses():
    ja = '廊下の電球を替えました。'
    assert S.person(ja, 'Đã thay bóng đèn hành lang.', 'Tôi đã thay bóng đèn hành lang.') == 'me'
    assert S.person(ja, 'Đã thay bóng đèn hành lang.', 'Anh ấy đã thay bóng đèn hành lang.') == 'other'
    assert S.person(ja, 'Tôi đã thay bóng đèn hành lang.', 'Tôi đã thay bóng đèn.') == ''             # 手本にもある人は数えない
    assert S.person(ja, 'Đã thay bóng đèn hành lang.', 'Đã thay đèn hành lang.') == ''
    assert S.person('英語の説明を紙に写しました。', 'Đã chép lời giải thích ra giấy.', 'Đã chép phần tiếng Anh ra giấy ghi chú.') == ''   # 英語・メモ。人の呼び方と同じ字
    me = ('私は' + ja, 'Tôi đã thay bóng đèn hành lang.')                                               # 日本語に書かれている
    assert [S.person(*me, y) for y in (me[1], 'Đã thay bóng đèn hành lang.', 'Em đã thay bóng đèn hành lang.')] == ['', 'lost', '']
    assert S.person('兄が' + ja, 'Anh tôi đã thay bóng đèn hành lang.', 'Anh trai đã thay bóng đèn hành lang.') == ''
    # 相手に向けて言う文では、相手の呼び方（Bác など）を足した訳もていねいで正しい。「私」を足すのは、ここでもまちがい
    for ask in ('廊下の電球を替えてください。', '廊下の電球を替えましょう。', '廊下の電球は替えましたか。', '廊下の電球は替えても大丈夫です。'):
        assert [S.person(ask, 'Thay bóng đèn hành lang.', y) for y in ('Bác thay bóng đèn hành lang ạ.', 'Tôi thay bóng đèn hành lang.')] == ['', 'me']


def test_only_the_checked_questions_are_counted(tmp_path, monkeypatch):
    """人のまちがいを数えるのは、試験の文に似ていないと確かめた文だけ。あとから入った問題は数えない。"""
    T = pytest.importorskip('tpu_train')
    os.makedirs(tmp_path / 'tools')
    seen, new = '廊下の電球を替えました。', '植木に水をやりました。'
    (tmp_path / 'tools' / 'rows.txt').write_text(T.sha(seen) + '\n', encoding='utf-8')
    dev = [{'sl': 'ja', 'tl': tl, 'src': x, 'ref': 'x', 'set': 'care'} for x in (new, seen) for tl in ('vi', 'ne')]
    monkeypatch.setattr(T, 'ROOT', str(tmp_path))
    monkeypatch.setattr(T, 'read_plan', lambda: {'who_rows': 'rows.txt'})
    assert T.who_items(dev) == [2]
    monkeypatch.setattr(T, 'read_plan', lambda: {})
    assert T.who_items(dev) == []


@pytest.fixture
def session():
    np, T = pytest.importorskip('numpy'), pytest.importorskip('tpu_train')
    s = T.Session.__new__(T.Session)
    s.np, s.cfg, s.no_me = np, {}, True
    s.P = types.SimpleNamespace(_PROMPT={}, _build_pfml3_prefix=lambda r: r['source'], _has_repetition_loop=lambda y: False, _messy_target=lambda lang, y: False,
                                _faithfulness_issue=lambda *a: None, _import_sacrebleu=lambda: types.SimpleNamespace(sentence_chrf=lambda *a, **k: types.SimpleNamespace(score=0)))
    return s


def test_the_base_models_own_i_is_not_used_as_a_model_answer(session, tmp_path, monkeypatch, capsys):
    """一般文の手本は元のモデル自身の訳。元のモデルには「私」を足す癖があるので、足した訳をそのまま教えると、材料を直しても癖が残る。"""
    import tpu_train as T
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    says = {'昨日、写真を焼き増しした。': 'Hôm qua tôi đã rửa thêm ảnh.', '私は本を返した。': 'Tôi đã trả sách.', '霧が出ています。': 'Trời có sương mù.', '明日は早く起きます。': 'Ngày mai tôi sẽ dậy sớm.'}
    s = session
    s.rows = {'p1': [{'src_lang': 'ja', 'tgt_lang': 'vi', 'source': k, 'target': 'x', 'domain': 'opus_x'} for k in says], 'p2': []}
    s.enc, s.M = types.SimpleNamespace(ids=lambda t, special: t), types.SimpleNamespace(lora_init=lambda n: 0)
    s.c = types.SimpleNamespace(n=1, put=lambda x: x, translate=lambda base, lora, scale, prompts, *a: [[says[p] for p in prompts[0]]])
    s.tok = types.SimpleNamespace(decode=lambda y, **k: y)
    s.base, s.stops, s.max_new = {'bf16': 0}, [], 999
    assert set(says) - {k[2] for k in s.own_targets()} == {'昨日、写真を焼き増しした。'}
    said = capsys.readouterr().out
    assert '「私」を足したので使わない 1' in said and 'ja>vi 3/4（「私」で外した 1）' in said
    os.remove(tmp_path / 'own.json')
    s.no_me = False   # 計画に subject_fix が無ければ、前と同じ
    assert len(s.own_targets()) == 4


def test_a_model_file_that_cannot_be_fetched_stops_the_preparation(tmp_path, monkeypatch):
    """受け取れないまま「用意が済んだ」ことになると、やり直しても取りに行かず、順番待ちで得た TPU の時間がむだになる。"""
    T = pytest.importorskip('tpu_train')
    tries, naps = [], []

    def refuse(url, dst):
        tries.append(url)
        raise OSError('429')
    monkeypatch.setattr(T.urllib.request, 'urlretrieve', refuse)
    monkeypatch.setattr(T.time, 'sleep', naps.append)
    with pytest.raises(OSError, match='x/model'):
        T.download('https://x/model', str(tmp_path / 'a' / 'model'))
    assert len(tries) == 8 and sum(naps) >= 300
    (tmp_path / 'a' / 'model').write_text('ok')
    assert T.download('https://x/model', str(tmp_path / 'a' / 'model')) and len(tries) == 8


def test_public_pairs_must_arrive_before_the_data_is_made(tmp_path, monkeypatch):
    """材料作りの中では、受け取れない対訳は飛ばされる。先に受け取り、だめなら止める。"""
    import tpu_train as T
    import zipfile
    got, good = [], [True]

    def fetch(url, dst):
        if not os.path.exists(dst):
            got.append(os.path.basename(dst))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with (zipfile.ZipFile(dst, 'w') if good[0] else open(dst, 'w')):
                pass
        return dst
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    monkeypatch.setattr(T, 'download', fetch)
    src = lambda *names: [{'name': n, 'url': f'https://x/{n}.zip'} for n in names]
    cfg = {'data_prep': {'opus_sources': {'ja-ne': src('TED2020_ja_ne', 'OpenSubtitles_ja_ne'), 'ja-vi': src('ALT_ja_vi')}}}
    (tmp_path / 'opus_cache').mkdir()
    (tmp_path / 'opus_cache' / 'ALT_ja_vi.zip').write_text('<html>busy</html>')   # 前の回に受け取った、壊れたファイル
    T.public_pairs(cfg)
    assert got == ['TED2020_ja_ne.zip', 'ALT_ja_vi.zip']
    T.public_pairs(cfg)
    assert len(got) == 2
    (tmp_path / 'opus_cache' / 'ALT_ja_vi.zip').unlink()
    good[0] = False
    with pytest.raises(OSError, match='ALT_ja_vi'):
        T.public_pairs(cfg)


def test_human_general_text_with_an_added_i_is_not_used_either(session):
    """TED の人の訳は、話の流れから「私」を足していることがある。文だけを見せて教えると、足す癖になる。自分の訳のほうが良ければ、そちらは使う。"""
    row = lambda ja, vi, domain='opus_x': {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': ja, 'target': vi, 'domain': domain}
    me, no, own = row('ゆうべ釘を踏みました。', 'Đêm qua tôi giẫm phải đinh.'), row('霧が出ています。', 'Trời có sương mù.'), row('ゆうべ釘を踏みました。', 'Đêm qua tôi giẫm phải đinh.', 'human_x')
    s = session
    s.rows = {'p1': [me, no, own]}
    says = {('ja', 'vi', me['source']): 'Đêm qua giẫm phải đinh.'}
    assert s.general_rows('p1', 'human', {}) == [no, own]
    assert s.general_rows('p1', 'both', says) == [{**me, 'target': 'Đêm qua giẫm phải đinh.'}, no, own]
    assert s.general_rows('p1', 'self', says) == [{**me, 'target': 'Đêm qua giẫm phải đinh.'}, own]
    s.no_me = False
    assert s.general_rows('p1', 'human', {}) == [me, no, own]


def test_pairs_that_teach_adding_i_are_left_out(session, capsys):
    pair = lambda a, b, ja='ゆうべ釘を踏みました。', tl='vi': {'src_lang': 'ja', 'tgt_lang': tl, 'source': ja, 'chosen': a, 'rejected': b}
    me, no = 'Đêm qua tôi giẫm phải đinh.', 'Đêm qua giẫm phải đinh.'
    rows = [pair(me, no), pair(me, 'Đêm qua tôi giẫm đinh.'), pair(no, me), pair(me, no, '私はゆうべ釘を踏みました。'), pair('म', 'क', tl='ne')]
    assert session.allowed(rows) == rows[2:] and '2 組を外しました' in capsys.readouterr().out
    session.no_me = False
    assert session.allowed(rows) == rows


def test_people_added_or_lost_cost_points_like_lost_numbers(session, capsys):
    """足した「私」だけを引くと、書いてある「私」まで消す候補が選ばれる。"""
    s = session
    s.dev = [{'sl': 'ja', 'tl': 'vi', 'src': f'{x}を落としました。', 'ref': f'Đã làm rơi {y}.', 'set': 'care'} for x, y in (('皿', 'đĩa'), ('箸', 'đũa'), ('鍵', 'chìa khóa'))]
    s.dev += [{'sl': 'ja', 'tl': 'vi', 'src': f'私は{x}を落としました。', 'ref': f'Tôi đã làm rơi {y}.', 'set': 'care'} for x, y in (('皿', 'đĩa'), ('箸', 'đũa'))]
    s.dev.append({'sl': 'vi', 'tl': 'ja', 'src': 'Đã làm rơi đĩa.', 'ref': '皿を落としました。', 'set': 'care'})
    s.clean, s.who, s.LS, s.meaning = [0], [0, 1, 2, 3, 4], types.SimpleNamespace(table_row=lambda sb, dev, ys: {'care': {'x': 50.0}}), lambda res, preds: None
    no, me, he = 'Đã làm rơi đĩa.', 'Tôi đã làm rơi đĩa.', 'Ông ấy đã làm rơi đĩa.'
    says = {'p': [no] * 3 + [me] * 2, 'a': [me] * 5, 'b': [he] * 3 + [me] * 2, 'c': [no] * 5}
    got = s.grade({n: {'train': y + ['落とした'], 'app': y + ['落とした']} for n, y in says.items()})
    assert [[got[n]['app'][k] for k in ('me', 'other', 'lost')] for n in 'pabc'] == [[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 2]]
    out = s.show(got, got['p'])
    assert [out[n]['score'] for n in 'pabc'] == [0, -0.3, -0.3, -0.2] and {out[n]['before'] for n in 'abc'} == {out[n]['plain'] for n in 'abc'} == {0}
    assert out['a']['who']['app'] == {'me': 3, 'other': 0, 'lost': 0} and '足した私 3 足したほかの人 0 落とした私 0' in capsys.readouterr().out
    s.who = []   # 計画に数える文が無ければ、前の式のまま
    got = s.grade({n: {'app': y + ['落とした']} for n, y in says.items()})
    out = s.show(got, got['p'])
    assert out['a']['score'] == out['a']['plain'] and not {'who', 'before'} & set(out['a'])
