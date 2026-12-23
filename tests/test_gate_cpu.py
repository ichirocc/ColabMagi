"""GPU なしの昇格の判定（tools/gate_cpu.py）を確かめる。"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'tools'), os.path.join(HERE, '..', 'pipeline')]
import gate_cpu as C  # noqa: E402
import semantic_eval as SE  # noqa: E402


def _w(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        f.write(d if isinstance(d, str) else json.dumps(d, ensure_ascii=False))


def _r(p):
    with open(p, encoding='utf-8') as f:
        return f.read()


def test_file_names_are_the_ones_the_gate_and_store_use():
    """候補の GGUF の名前が違うと、判定は「GGUF未生成」で必ず不合格になる（2026-12-22 に実際に取り違えた）。"""
    sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
    import store
    pipe = json.load(open(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))['pipeline']
    assert (C.CAND, C.STAGE_GGUF, C.PROD_GGUF) == (pipe['output_adapter_name'], pipe['stage_gguf_name'], pipe['latest_gguf_name'])
    assert C.STAGE_GGUF in store.PULL_PATTERNS and C.PROD_GGUF in store.PULL_PATTERNS
    wf = open(os.path.join(HERE, '..', '.github', 'workflows', 'phone-gap.yml'), encoding='utf-8').read()
    assert wf.count(C.STAGE_GGUF) == 2


def test_missing_translation_stops_the_gate(tmp_path):
    p = str(tmp_path / 't.jsonl')
    C.write_jsonl(p, [{'k': C.ask_key('a', 128, 'x'), 't': '訳'}])
    look = C._table([p])
    assert look('a', 128, 'x') == '訳'
    for args in (('b', 128, 'x'), ('a', 192, 'x'), ('a', 128, 'y')):
        with pytest.raises(C.Stop):
            look(*args)
    assert not issubclass(C.Stop, Exception)  # 判定の中の except Exception に飲み込まれない


def test_table_judge_gives_same_verdicts_and_fails_on_missing(tmp_path):
    items = [{'id': i, 'set': 'blind', 'sl': 'ja', 'tl': 'ne', 'src': f's{i}', 'cand': f'c{i}', 'base': f'b{i}'} for i in range(3)]

    class J:
        memo = {}

        def prob_first(self, ps, bs=0):
            for p in ps:
                self.memo[('A', p)] = 0.9 if 'Translation A (Nepali): c' in p else 0.2
            return [self.memo[('A', p)] for p in ps]
    want, _ = SE._judge_items(J(), items, 0.1)
    p = str(tmp_path / 'j.jsonl')
    C.write_jsonl(p, [{'h': SE.table_key(w, q), 'p': v} for (w, q), v in J.memo.items()])
    assert SE._judge_items(SE.TableJudge(p), items, 0.1)[0] == want and want['wins'] == 3
    with pytest.raises(KeyError):
        SE.TableJudge(p).prob_first(['ない質問'])


def test_clean_caches_drops_cpu_precision_only(tmp_path):
    _w(str(tmp_path / 'flores_cache.json'), {'a|x|torch.float32': 1, 'a|x|torch.bfloat16': 2})
    _w(str(tmp_path / 'semantic_cache.json'), {})
    _w(str(tmp_path / 'gen_cache' / 'k.json'), {})
    _w(str(tmp_path / 'phase1_cache.json'), {'float32': 1})
    C.clean_caches(str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ['flores_cache.json', 'phase1_cache.json']
    assert json.loads(_r(tmp_path / 'flores_cache.json')) == {'a|x|torch.bfloat16': 2} and 'float32' in _r(tmp_path / 'phase1_cache.json')


@pytest.fixture
def dirs(tmp_path):
    work, fresh = str(tmp_path / 'work'), str(tmp_path / 'fresh')
    for d, c in ((work, '新'), (fresh, '旧')):
        for a in (C.CAND, C.PROD):
            _w(f'{d}/{a}/adapter_model.safetensors', '本番' if (a == C.PROD and d == fresh) else c)
        for f in (C.STAGE_GGUF, C.PROD_GGUF, 'loop_report_reboot_v2.json', 'stat_eval_fresh_x.json'):
            _w(f'{d}/{f}', c)
    _w(str(tmp_path / 'gate.log'), 'log')
    return work, fresh, str(tmp_path / 'gate.log')


def _sig(d, a):
    return _r(f'{d}/{a}/adapter_model.safetensors')


def _apply(dirs, promoted, made, start, **kw):
    work, fresh, log = dirs
    _w(f'{work}/stat_eval_2000_reboot_v2.json', {'promoted': promoted})
    ok = C.apply_result(work, fresh, log, made, start, _sig, **kw)
    return ok, {k: _r(f'{fresh}/{k}') for k in (f'{C.CAND}/adapter_model.safetensors', f'{C.PROD}/adapter_model.safetensors', C.PROD_GGUF, 'stat_eval_fresh_x.json')}


def test_made_candidate_that_fails_leaves_the_store_alone(dirs):
    ok, f = _apply(dirs, False, True, {C.PROD: '本番', C.CAND: 'どれでも'})
    assert not ok and list(f.values()) == ['旧', '本番', '旧', '旧'] and len(os.listdir(dirs[1] + '/logs')) == 1


def test_passing_candidate_is_copied_for_approval(dirs):
    ok, f = _apply(dirs, True, True, {C.PROD: '本番', C.CAND: '旧'})
    assert ok and set(f.values()) == {'新'}  # 本番ファイルは store.push(pending=True) が承認待ちに回す


def test_store_candidate_that_fails_saves_reports_only(dirs):
    ok, f = _apply(dirs, False, False, {C.PROD: '本番', C.CAND: '旧'})
    assert not ok and list(f.values()) == ['旧', '本番', '旧', '新']


@pytest.mark.parametrize('made,waiting,start', [(True, False, {C.PROD: '前の本番', C.CAND: '旧'}), (False, False, {C.PROD: '本番', C.CAND: '前の候補'}),
                                                (True, True, {C.PROD: '本番', C.CAND: '前の候補'})])
def test_result_is_not_saved_when_the_store_changed_meanwhile(dirs, made, waiting, start):
    if waiting:
        _w(f'{dirs[1]}/pending_promotion/{C.PROD_GGUF}', 'ほかの合格')
    with pytest.raises(SystemExit):
        _apply(dirs, True, made, start)
    assert _sig(dirs[1], C.CAND) == '旧'


def test_passing_candidate_made_here_replaces_one_already_judged(dirs):
    """2026-12-23: 判定の間に Colab の学習が終わり、保管場所の候補だけが変わる。合格した候補はそのまま承認待ちに置ける。"""
    ok, f = _apply(dirs, True, True, {C.PROD: '本番', C.CAND: '前の候補'})
    assert ok and set(f.values()) == {'新'}


@pytest.mark.parametrize('promoted', [True, False])
def test_waiting_candidate_is_replaced_only_by_a_passing_one_the_user_chose(dirs, promoted):
    """2026-12-23: Colab の候補も合格して承認待ちになった。ユーザーがこちらを選んだときだけ（replace）、合格した候補で置き換える。"""
    pend = f'{dirs[1]}/pending_promotion'
    _w(f'{pend}/{C.PROD_GGUF}', 'ほかの合格')
    ok, f = _apply(dirs, promoted, True, {C.PROD: '本番', C.CAND: '前の候補'}, replace=True)
    assert ok is promoted and os.path.isdir(pend) is not promoted and (set(f.values()) == {'新'}) is promoted
    with pytest.raises(SystemExit):  # 本番が変わっていたら、選ばれていても写さない
        _apply(dirs, True, True, {C.PROD: '前の本番', C.CAND: '旧'}, replace=True)


def test_public_summary_has_no_sentences():
    rep = {'promoted': False, 'promotion_reason': '昇格見送り: x', 'field_regression_48': {'hits': 40, 'n': 48, 'failures': [{'src': '秘密の文', 'pred': '秘密の訳'}]},
           'semantic': {'judge': {'n': 3, 'wins': 1, 'losses': 1, 'ties': 1, 'p_sign': 1.0}}}
    s = '\n'.join(C.public_summary(rep))
    assert '40/48' in s and '秘密' not in s


def test_comet_table_matches_direct_scores(tmp_path, monkeypatch):
    class Fake:
        def __init__(self, **k):
            pass

        def score(self, src, mt, ref, bs=0):
            return [round(len(m) / 10 + len(s) / 100, 5) for s, m, r in zip(src, mt, ref)]
    monkeypatch.setattr(SE, 'CometScorer', Fake)
    sets = {'general': {'src': ['あ', 'いい', 'ううう'], 'ref': ['x', 'y', 'z'], 'cand': ['aa', 'b', 'ccc'], 'base': ['a', 'b', 'c'], 'dirs': ['ja->ne'] * 3}}
    sp = str(tmp_path / 'spec.json')
    _w(sp, {'comet_sets': sets, 'comet_sets_ref': {'fresh': sets['general']}})
    parts = [str(tmp_path / f'{i}.jsonl') for i in range(2)]
    for i, q in enumerate(parts):
        C.comet([sp, q, f'{i}/2'])
    t = str(tmp_path / 'all.jsonl')
    _w(t, ''.join(_r(q) for q in parts))
    assert SE._score_comet_sets(SE.TableComet(t), sets, 50) == SE._score_comet_sets(Fake(), sets, 50)


def test_candidate_can_come_from_the_tpu_results(tmp_path):
    """TPU の結果のまとめ（top.tar）から、選んだ条件の重みだけが候補の元になる。"""
    import tarfile
    src = tmp_path / 'out' / 'r4' / 'cpo2-ann'
    for n in ('cpo2-ann', 'other'):
        d = tmp_path / 'out' / 'r4' / n
        d.mkdir(parents=True)
        (d / 'adapter_model.safetensors').write_bytes(n.encode())
        (d / 'adapter_config.json').write_text('{}')
    tar = str(tmp_path / 'top.tar')
    with tarfile.open(tar, 'w') as t:
        t.add(tmp_path / 'out' / 'r4', 'r4')
    work = tmp_path / 'work'
    work.mkdir()
    assert C.tpu([str(work), tar, 'r4/cpo2-ann']) == 0
    got = work / C.FROM_TPU
    assert (got / 'adapter_model.safetensors').read_bytes() == (src / 'adapter_model.safetensors').read_bytes()
    assert sorted(os.listdir(got)) == ['adapter_config.json', 'adapter_model.safetensors']
    with pytest.raises(KeyError):
        C.tpu([str(work), tar, 'r4/none'])


def test_candidate_can_come_from_a_small_local_training(tmp_path):
    """手元で少しだけ学ばせた重みは、保管場所に届き（SIDE）、保存しても残り（KEEP）、本番と同じ設定で候補の元になる。測る側・判定する側の呼び名もそろえる。"""
    sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
    import store
    fn = 'adapter_try_a1.safetensors'
    assert store._match(fn, store.SIDE_PATTERNS) and store._match(fn, store.KEEP_PATTERNS) and not store._match(fn, store.PROMOTION_PATTERNS + store.SOURCE_PATTERNS)
    _w(str(tmp_path / fn), 'new')
    _w(str(tmp_path / C.PROD / 'adapter_config.json'), {'r': 32})
    _w(str(tmp_path / C.FROM_TPU / 'old.txt'), 'x')
    assert C.tried([str(tmp_path), 'a1']) == 0
    assert sorted(os.listdir(tmp_path / C.FROM_TPU)) == ['adapter_config.json', 'adapter_model.safetensors'] and _r(tmp_path / C.FROM_TPU / 'adapter_model.safetensors') == 'new'
    wf = {n: open(os.path.join(HERE, '..', '.github', 'workflows', n), encoding='utf-8').read() for n in ('phone-gap.yml', 'gate-cpu.yml')}
    with open(os.path.join(HERE, '..', 'tools', 'gate_work.sh'), encoding='utf-8') as f:
        assert 'try:*) python tools/gate_cpu.py tried' in f.read() and 'bash tools/gate_work.sh\n' in wf['gate-cpu.yml']
    assert 'try_*) L="/tmp/w/$LORA.gguf"' in wf['phone-gap.yml'] and '"$W/adapter_$t.safetensors"' in wf['phone-gap.yml']


def test_rules_can_be_tried_out_on_a_copy(tmp_path):
    """「もし規則をこう変えたら」の試しは、写しだけを書き換え、保管場所には保存しない（公開する依頼の書き間違いは止める）。"""
    src = os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json')
    before = json.load(open(src, encoding='utf-8'))
    copy, req = str(tmp_path / 'rules.json'), str(tmp_path / 'again.json')
    _w(copy, before)
    new = [{'sl': 'ne', 'tl': 'ja', 'reason': 'wound_mistranslation', 'src_any': ['a'], 'gen_none': ['b']}] * 2
    _w(req, {'run': 1, 'try': {'pipeline.field_regression_accept_add.FR30': ['x'], 'reason:wound_mistranslation': new}})
    C.again([copy, req])
    r = json.load(open(copy, encoding='utf-8'))
    assert r['pipeline']['field_regression_accept_add'] == dict(before['pipeline']['field_regression_accept_add'], FR30=['x'])
    olds = [x for x in before['semantic_weakness_rules'] if x['reason'] != 'wound_mistranslation']
    assert [x for x in r['semantic_weakness_rules'] if x['reason'] != 'wound_mistranslation'] == olds
    assert [x for x in r['semantic_weakness_rules'] if x['reason'] == 'wound_mistranslation'] == new
    assert {k: v for k, v in r.items() if k not in ('pipeline', 'semantic_weakness_rules')} == {
        k: v for k, v in before.items() if k not in ('pipeline', 'semantic_weakness_rules')}
    with pytest.raises(SystemExit):
        C.patch_rules(before, {'reason:no_such_rule': []})
    _w(copy, before), _w(req, {'run': 1})
    C.again([copy, req])
    assert json.load(open(copy, encoding='utf-8')) == before
    wf = open(os.path.join(HERE, '..', '.github', 'workflows', 'gate-again.yml'), encoding='utf-8').read()
    assert "if: steps.r.outputs.try == '0'\n        run: python tools/gate_cpu.py save" in wf
    main = open(os.path.join(HERE, '..', '.github', 'workflows', 'gate-cpu.yml'), encoding='utf-8').read()
    same = [ln.strip() for ln in main.split('  final:')[1].splitlines() if '/tmp/enc/' in ln or 'gate_cpu.py final' in ln or 'pip install' in ln]
    assert len(same) == 6 and all(ln in wf for ln in same)  # 本番の判定と同じ手順のまま
    # 控えが消えていたら、同じ道具（同じ版のモデルと変換）で候補を作り直す
    assert 'bash tools/gate_work.sh\n' in wf and "if: steps.c.outputs.cache-hit != 'true'" in wf
    pins = [ln for ln in main.splitlines() if ln.startswith(('  MODEL', '  LCP'))]
    assert len(pins) == 3 and all(p in wf.splitlines() for p in pins)


def test_translations_of_an_earlier_gate_are_reused_and_checked(tmp_path, monkeypatch):
    """前の判定の候補が本番になったら、その訳は今回の本番の訳として使える。役を書きまちがえたら、訳し直しの比べで止まる。"""
    asks, req, out = (str(tmp_path / n) for n in ('asks.jsonl', 'req.json', 'tr.jsonl'))
    qs = [f'{"あ" * i}問{i}' for i in range(300)]
    rows = [{'k': C.ask_key(a, 128, q), 'a': a, 'n': 128, 'p': q} for a in (C.CAND, C.PROD) for q in qs]
    # 前の判定 7: 候補 = いまの本番（訳は「新」）、本番 = 前の本番（訳は「旧」）。最後の 1 問は、前の判定には無い
    C.write_jsonl(str(tmp_path / '7.jsonl'), [{'k': C.ask_key(a, 128, q), 't': w + q} for a, w in ((C.CAND, '新'), (C.PROD, '旧')) for q in qs[:-1]])
    _w(req, {'reuse': [{'run': 7, 'prod': 'cand'}]})
    C.write_jsonl(asks, rows)
    C.reuse([asks, req, str(tmp_path), out])
    left, old = C.read_jsonl(asks), {r['k']: r['t'] for r in C.read_jsonl(out)}
    assert old == {C.ask_key(C.PROD, 128, q): '新' + q for q in qs[:-1]}
    todo, check = [x for x in left if 'old' not in x], [x for x in left if 'old' in x]
    assert [x['k'] for x in todo] == [r['k'] for r in rows if r['a'] == C.CAND or r['p'] == qs[-1]]
    assert len(check) == C.CHECK_N and all(x['a'] == C.PROD and x['old'] == '新' + x['p'] for x in check) and min(len(x['p']) for x in check) > 150

    import phone_gap_cpu as G
    word = {C.STAGE_GGUF: '次', C.PROD_GGUF: '新'}

    class Llama:
        def __init__(self, model, lora):
            self.w = word[os.path.basename(lora)]

        def translate(self, ps, ns, log=None):
            return [self.w + p for p in ps]
    monkeypatch.setattr(G, 'Llama', Llama)
    parts = [str(tmp_path / f'tr.{i}') for i in range(3)]
    for i in range(3):
        C.tr([str(tmp_path), asks, 'm', parts[i], f'{i}/3'])
    look = C._table(parts + [out])
    assert all(look(a, 128, q) == w + q for a, w in ((C.CAND, '次'), (C.PROD, '新')) for q in qs)
    assert sum(len(C.read_jsonl(p)) for p in parts) == len(todo)
    word[C.PROD_GGUF] = '旧'  # 重みが違うとき
    C.tr([str(tmp_path), asks, 'm', parts[1], '1/3'])
    with pytest.raises(SystemExit, match=C.PROD):
        C.tr([str(tmp_path), asks, 'm', parts[0], '0/3'])
    # 頼んでいなければ、全部を訳す
    _w(req, {'reuse': None}), C.write_jsonl(asks, rows)
    C.reuse([asks, req, str(tmp_path), out])
    assert C.read_jsonl(asks) == rows and C.read_jsonl(out) == []
