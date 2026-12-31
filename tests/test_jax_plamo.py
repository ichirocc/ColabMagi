"""TPU 用の学習（runner/jax_plamo.py・runner/tpu_train.py）の確認。小さなモデルで、式と手順だけを見る（JAX が無い環境では飛ばす）。

本物の重みでの照合は 2026-12-22 に手元で実施: 点（logits）の差は最大 6e-5・いちばん確率の高い語は全部一致、貪欲の訳 3 文は llama.cpp と一致、
本番の LoRA を付けたときの損失は PyTorch 0.410371 に対し 0.410373、LoRA の 128 個の勾配の差は最大 0.01%。"""
import json
import os
import random
import sys
import time
import types

import pytest

np = pytest.importorskip('numpy')
jax = pytest.importorskip('jax')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'runner'), os.path.join(ROOT, 'pipeline')]
import jax.numpy as jnp  # noqa: E402
import jax_plamo as M  # noqa: E402
import tpu_train as T  # noqa: E402

V = 97


@pytest.fixture(autouse=True)
def tiny():
    M.configure(layers=8, d=24, heads=2, hd=12, ff=32, vocab=V)  # 8 層目だけ「全体を見る層」
    yield
    M.configure()


def model(seed=0):
    r = np.random.default_rng(seed)
    base = {'embed': r.normal(0, 1, (V, M.D)), 'head': r.normal(0, .3, (V, M.D)), 'norm': r.normal(0, .1, M.D)}
    base |= {m: r.normal(0, .2, (M.N_LAYERS, b, a)) for m, (_, a, b) in M.MODS.items()}
    base |= {m: r.normal(0, .1, (M.N_LAYERS, M.HD if m in ('q_norm', 'k_norm') else M.D)) for m in M.NORMS}
    lora = {m: (a, r.normal(0, .05, b.shape).astype(np.float32)) for m, (a, b) in M.lora_init(1, r=4).items()}
    return {k: jnp.asarray(v, jnp.float32) for k, v in base.items()}, lora, jnp.asarray(M.rope_tables(64))



def test_every_development_set_has_a_weight():
    import lora_strength as LS
    import reboot_v2_pipeline as P
    new = {x['set'] for x in LS.dev_items(P, '/nowhere', '/nowhere', {}, {**LS.DEFAULTS, 'general_per_dir': 0})}
    assert new == {'care_new'} and set(T.WEIGHT) == {'general', 'app', 'care', 'field'} | new and abs(sum(T.WEIGHT.values()) - 1) < 1e-9


def sents(n=9, seed=0):
    r = random.Random(seed)
    return [([r.randrange(4, V) for _ in range(r.randint(6, 20))], r.randint(2, 4)) for _ in range(n)]


def test_pack_keeps_every_target_once():
    rows = sents(40)
    bs = M.pack(rows, 48, 3, random.Random(1))
    assert sum(b['w'].sum() for b in bs) == sum(len(i) - p for i, p in rows)
    got = sorted(tuple(b['ids'][l][b['seg'][l] == s]) for b in bs for l in range(3) for s in np.unique(b['seg'][l]) if s)
    assert got == sorted(tuple(i) for i, _ in rows)
    assert np.mean([(b['seg'] > 0).mean() for b in bs[:-1]]) > .8


def test_packed_loss_equals_one_by_one():
    base, lora, ropes = model()
    rows, s = sents(), jnp.float32(2)
    one = [np.asarray(M.pack_nll(base, lora, s, ropes, b) * b['w']).sum() for r in rows for b in M.pack([r], 32, 1, None)]
    tot = sum(np.asarray(M.pack_nll(base, lora, s, ropes, b, chunk=16) * b['w']).sum() for b in M.pack(rows, 48, 2, None))
    assert abs(sum(one) - tot) < 1e-2 * abs(tot) * .01 + 1e-2


def test_generate_matches_full_forward():
    base, lora, ropes = model()
    s, ps, stop = jnp.float32(2), [i[:n] for (i, _), n in zip(sents(5, 3), (3, 9, 6, 12, 5))], 7
    ids, n = M.left_pad(ps, 16)
    out = np.asarray(M.generate(base, lora, s, ropes, ids, n, jnp.array([stop]), 10))
    for p, o in zip(ps, out):
        seq = list(p)
        for t in range(10):
            b = M.pack([(seq + [0], 1)], 32, 1, None)[0]
            h = M.hidden(base, lora, s, b['ids'], *M.pack_ctx(b, ropes))
            nx = int(jnp.argmax(h[0, len(seq) - 1] @ base['head'].T))
            if nx == stop:
                assert (o[t:] == -1).all()
                break
            assert o[t] == nx
            seq.append(nx)


def test_drawing_follows_the_probabilities():
    base, lora, ropes = model()
    s, ids = jnp.float32(2), np.tile(np.arange(4, 14, dtype=np.int32), (4000, 1))
    n = np.full(4000, 10, np.int32)
    got = np.asarray(M.generate(base, lora, s, ropes, ids, n, jnp.asarray([2]), 1, jax.random.key(7, impl='rbg'), 1.0, 1.0))[:, 0]
    b = M.pack([(list(range(4, 14)) + [5], 10)], 16, 1, None)[0]
    pr = np.array([float(np.exp(-np.asarray(M.pack_nll(base, lora, s, ropes, {**b, 'tgt': np.where(b['w'] > 0, t, b['tgt'])}) * b['w']).sum())) for t in range(8)])
    pr[2] = 0  # 止める印は出力に残らない
    assert np.abs(np.array([(got == t).mean() for t in range(8)]) - pr)[[0, 1, 3, 4, 5, 6, 7]].max() < .02
    assert len(set(got.tolist())) > 5
    top = np.asarray(M.generate(base, lora, s, ropes, ids[:64], n[:64], jnp.asarray([2]), 1, jax.random.key(7, impl='rbg'), 1.0, 1e-9))[:, 0]
    assert len(set(top.tolist())) == 1  # top_p が 0 に近ければ、いちばん確率の高い語だけ


def test_training_step_learns_and_waits():
    base, lora, ropes = model()
    b = M.pack(sents(6), 48, 2, None)[0]
    f = jax.jit(lambda l: jax.value_and_grad(lambda l: (M.pack_nll(base, l, jnp.float32(2), ropes, b) * b['w']).sum() / b['w'].sum())(l))
    opt, first = M.adamw_init(lora), None
    l = lora
    for _ in range(25):
        v, g = f(l)
        first = first or float(v)
        l, opt, _ = M.adamw(l, g, opt, 3e-3, 1e-2, 0.0, 1.0, on=jnp.float32(1))
    assert float(f(l)[0]) < first * .9
    l2, opt2, _ = M.adamw(l, g, opt, 3e-3, 1e-2, 0.0, 1.0, on=jnp.float32(0))  # 束が尽きた条件は動かない
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(l), jax.tree.leaves(l2))) and int(opt2['n']) == int(opt['n'])


def test_adamw_one_step_by_hand():
    l = {'qkv': (np.full((1, 2), 1.0, np.float32), np.full((1, 2), 2.0, np.float32))}
    g = {'qkv': (np.full((1, 2), .3, np.float32), np.full((1, 2), .4, np.float32))}
    n, _, gn = M.adamw(l, g, M.adamw_init(l), .1, .2, .5, 1e9, on=jnp.float32(1))
    assert np.allclose(n['qkv'][0], 1.0 * (1 - .1 * .5) - .1) and np.allclose(n['qkv'][1], 2.0 * (1 - .2 * .5) - .2) and abs(float(gn) - .5 ** .5) < 1e-5


def test_lr_schedule():
    at = lambda s: float(M.lr_at(jnp.int32(s), jnp.int32(100), jnp.float32(10)))
    assert at(0) == pytest.approx(.1) and at(9) == pytest.approx(1) and at(10) == pytest.approx(1) and at(100) == pytest.approx(.1) and at(55) == pytest.approx(.55)


def test_lora_file_roundtrip(tmp_path):
    lora = M.lora_init(3, r=4)
    M.lora_save(lora, str(tmp_path), r=4)
    back = M.lora_load(str(tmp_path / 'adapter_model.safetensors'))
    assert all(np.array_equal(lora[m][j], back[m][j]) for m in lora for j in (0, 1))
    assert json.load(open(tmp_path / 'adapter_config.json'))['target_modules'] == ['qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj']


def test_average_uses_best_three():
    snaps = [{'val': [v], 'lora': {'qkv': (np.full((1, 1), x), np.full((1, 1), x))}} for v, x in ((1.0, 1.0), (.5, 2.0), (.5, 4.0), (.5, 6.0))]
    best, avg, low = T.average(snaps, 0)
    assert low == .5 and best['qkv'][0] == 2.0 and avg['qkv'][1] == pytest.approx(4.0)


def test_example_bank_follows_the_app():
    pairs = [('車いすを押してもよろしいですか', 'a'), ('車いすを止めてもよろしいですか', 'b'), ('今日は天気がいいですね', 'c')]
    b = T.Bank(pairs)
    assert b.best('車いすを押してもよろしいですか。') == [pairs[1]]  # 同じ文は除き、次に似た文
    assert b.best('全然ちがう長い文をここに置きます') == [] and b.best('短い') == []


def test_casual_japanese_is_shown_only_without_the_polite_mark(monkeypatch):
    """くだけた日本語の訳は、判定の形では見せない（mix はアプリの形に回し、train だけの条件では外す）。一般文と、ていねいな訳はそのまま。"""
    import reboot_v2_pipeline as P
    row = lambda s, t, d='care', b='ja': {'src_lang': 'ne', 'tgt_lang': b, 'source': s, 'target': t, 'domain': d}
    rows = [row('a', '準備しておこうね。'), row('b', '準備しておきましょう。'), row('c', '彼は行った。', 'opus_ted'), row('d', 'だよ', b='ne')]
    enc = T.Encoder(P, None, [])
    monkeypatch.setattr(T.Encoder, 'row', lambda self, r, f, parity, turns=(): (r['source'], f))
    for ep in range(2):
        got = dict(enc.epoch(rows, 'mix', 0, ep, 0.0, 1))
        assert got['a'] == 'app' and set(got) == set('abcd')
        assert dict(enc.epoch(rows, 'train', 0, ep, 0.0, 1)) == {k: 'train' for k in 'bcd'}
        assert dict(enc.epoch(rows, 'app', 0, ep, 0.0, 1)) == {k: 'app' for k in 'abcd'}
    # 音声認識が書く形（句読点なし・文の終わりの「।」だけ）
    ne = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'गिलास फुट्यो, नजिक नआउनुहोस्।', 'target': 'コップが割れました。近づかないでください。'}]
    assert {x[0] for ep in range(20) for x in enc.epoch(ne, 'app', 0, ep, 0.0, 1, 1.0)} == {'गिलास फुट्यो नजिक नआउनुहोस्', 'गिलास फुट्यो नजिक नआउनुहोस्।'}
    vi = [{**ne[0], 'src_lang': 'vi', 'source': 'Cốc vỡ rồi, đừng lại gần.'}]
    assert enc.epoch(vi, 'app', 0, 0, 0.0, 1, 1.0) == [('Cốc vỡ rồi, đừng lại gần.', 'app')]
    assert T.spoken('तापक्रम 38.5 डिग्री छ, बिहान 8:30 मा?', False) == 'तापक्रम 38.5 डिग्री छ बिहान 8:30 मा'


def test_plan_is_valid():
    plan = T.read_plan()
    done = []
    for r in plan.get('runs', []):
        assert r['id'] not in done and set(r.get('from_best', [])) | {x for v in r.get('variants', []) for x in v.get('from', [])} <= set(done)
        done.append(r['id'])
        if 'mixes' in r:
            assert 1 <= len(r['mixes']) <= 8 and all(set(m) <= {*'pabcdef', *r['from_best']} for m in r['mixes'])
            continue
        assert 1 <= len(r['variants']) <= 8 and len({v['name'] for v in r['variants']}) == len(r['variants'])
        for v in r['variants']:
            m = T.merged(v)
            assert set(v) <= set(T.DEFAULT) | {'name', 'from', 'mix'} and m['form'] in ('train', 'app', 'mix') and m['general'] in ('human', 'self', 'none', 'both', 'more', 'pure')
            assert all(set(v.get(p) or {}) <= set(T.DEFAULT[p] or T.OPTIONAL[p]) for p in T.PHASES)
            assert set((v.get('cpo') or {}).get('rank') or {}) <= set(T.RANK)


def test_next_run_builds_on_the_best(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    run = {'id': 'b', 'from_best': ['a'], 'variants': [{'name': 'x', 'p1': {'lr': 9}}, {'name': 'y', 'init': '@best', 'p1': None}]}
    with pytest.raises(SystemExit, match='run b の始まりの重みを選びません: a: （点がありません）'):   # 前の run が失敗したら、黙って本番から始めない
        T.resolve(run)
    with pytest.raises(SystemExit, match='y が始める重みがありません'):
        T.resolve({**run, 'partial_ok': True})
    os.makedirs(tmp_path / 'a')
    vs = [{'name': 'm', 'form': 'app'}, {'name': 'k', 'general': 'self', 'p1': {'epochs': 3}}]
    json.dump({'run': {'variants': vs}, 'result': {'p1': {'m': {'score': 9}, 'k': {'score': 0}}, 'p2': {'m': {'score': .1}, 'k': {'score': .4}}}}, open(tmp_path / 'a' / 'result.json', 'w'))
    r = T.resolve(run)
    assert r['best'] == ['a', 'k'] and r['variants'][0] == {'name': 'x', 'general': 'self', 'p1': {'epochs': 3, 'lr': 9}}
    assert r['variants'][1] == {'name': 'y', 'general': 'self', 'init': 'a/k', 'scale': 1.0, 'p1': None} and T.merged(r['variants'][1])['p1'] is None


def test_ranking_settings_are_carried_to_the_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    os.makedirs(tmp_path / 'a')
    vs = [{'name': 'm', 'cpo': {'lr': 1, 'rank': {'by': 'mx', 'seed': 1}}}]
    json.dump({'run': {'variants': vs}, 'result': {'cpo': {'m': {'score': 9}}}}, open(tmp_path / 'a' / 'result.json', 'w'))
    r = T.resolve({'id': 'b', 'from_best': ['a'], 'variants': [{'name': 'x', 'init': '@best', 'cpo': {'lr': 2, 'rank': {'seed': 2}}}, {'name': 'y', 'cpo': {'rank': None}}]})
    assert r['variants'][0]['cpo'] == {'lr': 2, 'rank': {'by': 'mx', 'seed': 2}} and r['variants'][1]['cpo'] == {'lr': 1, 'rank': None}
    assert T.merged(r['variants'][1])['cpo']['usual'] is True


def test_one_run_can_grow_two_starting_points(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    for rid, name, score in (('new', 'n', 2), ('old', 'o', 1)):
        os.makedirs(tmp_path / rid)
        json.dump({'run': {'variants': [{'name': name, 'form': 'app', 'seed': score}]}, 'result': {'p2': {name: {'score': score}}}}, open(tmp_path / rid / 'result.json', 'w'))
    vs = [{'name': 'x', 'init': '@best'}, {'name': 'y', 'from': ['old'], 'init': '@best'}]
    r = T.resolve({'id': 'b', 'from_best': ['new', 'old'], 'variants': vs})
    assert [v['init'] for v in r['variants']] == ['new/n', 'old/o'] and r['best'] == ['new', 'n']
    assert [v.get('seed') for v in r['variants']] == [2, 1]
    with pytest.raises(SystemExit, match='none: （点がありません）'):
        T.resolve({'id': 'b', 'from_best': ['new'], 'variants': [{'name': 'z', 'from': ['none'], 'init': '@best'}]})


def test_a_run_cut_short_is_not_chosen_from(tmp_path, monkeypatch):
    """[12-29] 時間切れで切れた run の、できかけの点の表から、次の回の始まりの重みを選んでいた。全部の組が最後の段まで終わるまで選ばない。"""
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    os.makedirs(tmp_path / 'a')
    vs = [{'name': 'm'}, {'name': 'k'}, {'name': 'late', 'p2': None, 'cpo': {}}, {'name': 'mixed', 'mix': [['a/m', 1]]}]
    full = {'p1': {'m': {'score': 1}, 'k': {'score': 9}}, 'p2': {'m': {'score': 2}, 'k': {'score': 1}}, 'cpo': {'late': {'score': 0}}, 'mix': {'mixed': {'score': 0}}}

    def put(res):
        json.dump({'run': {'variants': vs}, 'result': res}, open(tmp_path / 'a' / 'result.json', 'w'))
    run = {'id': 'b', 'from_best': ['a'], 'variants': [{'name': 'x', 'init': '@best'}]}
    put(full)
    assert T.unfinished(['a']) == {} and T.resolve(run)['variants'][0]['init'] == 'a/m'
    put({**full, 'p2': {'m': {'score': 2}}})   # k は 1 段目まで。途中の点 9 がいちばん高い
    with pytest.raises(SystemExit, match='選びません: a: k'):
        T.resolve(run)
    assert T.resolve({**run, 'partial_ok': True})['variants'][0]['init'] == 'a/m'   # 進むと決めても、途中の重みは選ばない
    put({'p1': full['p1']})
    assert T.unfinished(['a', 'none']) == {'a': ['m', 'k', 'late', 'mixed'], 'none': ['（点がありません）']}


def test_the_base_model_is_always_measured_beside_production(tmp_path, monkeypatch, capsys):
    """[12-22] 本番とだけ比べていて、一般文が元のモデルより悪くなっていくのに気づかなかった。1 台でも、refs が 1 でも、元のモデルを測る。"""
    for k in ('WORK', 'TMP'):
        monkeypatch.setattr(T, k, str(tmp_path))
    os.makedirs(tmp_path / 'adapter_production_current')
    (tmp_path / 'adapter_production_current' / 'adapter_model.safetensors').write_text('')
    row = lambda c: {f: {'mean': {'general': c, 'care': c}, 'mx': {'general': 3.0, 'care': 3.0}, 'fatal': 0, 'right': 0} for f in ('train', 'app')}
    points, asked = {'production': 50.0, T.BASE: 52.0, '本番x0.8': 51.0}, []
    s = T.Session.__new__(T.Session)
    s.dev, s.clean, s.run, s.c, s.M = [0], [0], {'refs': 1}, types.SimpleNamespace(n=1), types.SimpleNamespace(lora_load=lambda p: p)
    s.score = lambda names, loras, scales, tag: asked.extend(n for n in names if n) or {n: row(points[n]) for n in names if n}
    ref = s.reference()
    assert asked == ['production', T.BASE] and s.reference() == ref and len(asked) == 2   # 2 度目は測らない
    json.dump({'production': row(50.0)}, open(tmp_path / 'ref_1_1.json', 'w'))            # 本番だけの古い物差しは、測り直す
    assert set(s.reference()) == {'production', T.BASE} and len(asked) == 4
    out = s.show({'a': row(51.0), 'b': row(53.0)}, ref['production'], ref[T.BASE])
    assert out['a']['base'] == {'plain': -.5, 'general': -.5} and out['b']['base']['general'] == .5 and out['a']['score'] == .5   # 順位の点は、本番との差のまま
    s.show({'c': row(49.0)}, ref['production'], ref[T.BASE])
    said = capsys.readouterr().out.splitlines()
    assert ['⚠️ 一般文が元のモデルより悪い' in x for x in said if '元のモデルとの差' in x] == [False, False, True]


def test_mixes_name_the_best_adapters(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    os.makedirs(tmp_path / 'a')
    json.dump({'run': {'variants': [{'name': 'm', 'form': 'app'}, {'name': 'k'}]}, 'result': {'p2': {'m': {'score': 2}, 'k': {'score': 1}}}}, open(tmp_path / 'a' / 'result.json', 'w'))
    r = T.resolve({'id': 'x', 'from_best': ['a'], 'mixes': [{'a': .8, 'p': .2}, {'b': 1}, {'c': 1}]})
    assert [v['name'] for v in r['variants']] == ['a0.8+p0.2', 'b1'] and r['variants'][0]['form'] == 'app'
    assert r['variants'][0]['mix'] == [['a/m', .8], ['adapter_production_current', .2]] and r['variants'][1]['mix'] == [['a/k', 1]]


def test_a_run_can_be_mixed_by_its_name(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    for rid, pts in (('k1', {'x': 1, 'y': 5}), ('n3', {'z': -3})):
        os.makedirs(tmp_path / rid)
        json.dump({'run': {'variants': [{'name': n} for n in pts]}, 'result': {'p2': {n: {'score': p} for n, p in pts.items()}}}, open(tmp_path / rid / 'result.json', 'w'))
    r = T.resolve({'id': 'm', 'from_best': ['k1', 'n3'], 'mixes': [{'k1': .6, 'n3': .4}, {'p': .5, 'n3': .5}]})
    assert [v['mix'] for v in r['variants']] == [[['k1/y', .6], ['n3/z', .4]], [['adapter_production_current', .5], ['n3/z', .5]]]


def test_answers_of_the_pairs_become_rows_without_the_questions_kept_for_scoring():
    s = T.Session.__new__(T.Session)
    row = lambda k, **x: {'src_lang': 'ja', 'tgt_lang': 'ne', 'source': k, 'chosen': k + '正', 'rejected': k + '誤', **x}
    s.P, s.pipe, s.held = types.SimpleNamespace(_load_cpo_pairs=lambda w, p: ([row('一', domain='day'), row('二'), row('一', domain='day')], {})), {}, {('ja', 'ne', '二')}
    assert s.answers() == [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '一', 'target': '一正', 'domain': 'answer_day'}]


def test_questions_like_the_learned_answers_are_not_scored():
    row = lambda a, b, s, t: {'src_lang': a, 'tgt_lang': b, 'source': s, 'target': t}
    q = lambda a, b, s, t: {'set': 'field', 'sl': a, 'tl': b, 'src': s, 'ref': t}
    dev = [q('ja', 'ne', '朝の薬は8時に3錠飲ませてください。', 'क'), q('ne', 'ja', 'ख', '朝の薬は、7時に3錠飲ませてください'), q('ja', 'ne', '窓を開けて空気を入れ替えます。', 'ग'), q('ja', 'vi', '廊下を走らないでください。', 'a')]
    rows = [row('ja', 'ne', '朝の薬は7時に3錠飲ませてください。', 'घङचछज')]
    assert T.unlike(dev, rows, few=1) == [2, 3]            # 数だけ違う文と、逆向きの対の文を外す
    assert T.unlike(dev + [dev[2]], rows, few=2) == [2, 4]  # 1 問しか残らない方向は使わない
    assert T.unlike(dev[:2], rows, few=1) == [0, 1]         # 1 問も残らなければ全部


def test_scores_of_finished_runs_are_given_again(tmp_path, monkeypatch):
    """採点に使う問題が変わったら、残してある訳から点を付け直す。段の順番（最後の段で順位が決まる）は変えない。"""
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    s = T.Session.__new__(T.Session)
    s.dev = [{'set': 'app', 'sl': 'ja', 'tl': 'vi', 'src': str(i), 'ref': f'câu trả lời {i}'} for i in range(4)]
    s.clean, s.cfg, s.LS = [2, 3], {}, __import__('lora_strength')
    s.P = types.SimpleNamespace(_import_sacrebleu=lambda: pytest.importorskip('sacrebleu'), _faithfulness_issue=lambda *a: None)
    s.judge = lambda trios: [0.0 if y == r else 5.0 for _, y, r in trios]
    good, bad = [x['ref'] for x in s.dev], ['sai', 'sai', 'sai', 'sai']
    s.reference = lambda: s.grade({'production': {f: good[:3] + ['sai'] for f, _ in T.VIEWS}})
    same = lambda y: {f: y for f, _ in T.VIEWS}
    for rid, stages in (('a', {'p1': {'x': bad}, 'cpo': {'x': bad[:2] + good[2:]}}), ('b', {'mix': {'y': good[:2] + bad[2:], 'z': good}})):
        (tmp_path / rid).mkdir()
        for ph, names in stages.items():
            for i, (n, y) in enumerate(names.items()):
                (tmp_path / rid / f"preds_{ph}{f'_{i}' if i else ''}.json").write_text(json.dumps({n: same(y)}))
        (tmp_path / rid / 'result.json').write_text(json.dumps({'run': {'id': rid, 'variants': [{'name': n} for n in list(stages.values())[-1]]}, 'ref': {},
                                                                'result': {ph: {n: {'score': 9.0} for n in names} for ph, names in stages.items()}}))
    (tmp_path / 'c').mkdir()   # 問題を増やす前の run: 訳の数が合わないので、点はそのまま
    (tmp_path / 'c' / 'preds_p1.json').write_text(json.dumps({'w': same(bad[:3])}))
    (tmp_path / 'c' / 'result.json').write_text(json.dumps({'run': {'id': 'c', 'variants': [{'name': 'w'}]}, 'ref': {}, 'result': {'p1': {'w': {'score': -7.0}}}}))
    s.regrade()
    assert T.ranking(['c'])[0][0] == -7.0
    got = T.ranking(['a', 'b'])
    assert [(r, v['name']) for _, r, v in got] == [('a', 'x'), ('b', 'z'), ('b', 'y')] and got[0][0] == got[1][0] > 0 > got[2][0]
    x = json.loads((tmp_path / 'a' / 'result.json').read_text())
    assert list(x['result']) == ['p1', 'cpo'] and x['graded'] == 2


def test_more_lost_numbers_than_production_cost_points(tmp_path, monkeypatch):
    """数字落ちが本番より多い条件は、ほかが良くても順位を下げる。前の付け方の点は、問題が同じなら、引くだけで直す（何度直しても同じ）。"""
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    s, ref = T.Session.__new__(T.Session), {f: {'mean': {'app': 50.0}, 'fatal': 20} for f in ('train', 'app')}
    out = s.show({'a': {f: {'mean': {'app': 52.0}, 'fatal': 34, 'right': 0} for f in ref}, 'b': {f: {'mean': {'app': 51.0}, 'fatal': n, 'right': 0} for f, n in (('train', 10), ('app', 22))}}, ref)
    assert (out['a']['plain'], out['a']['score']) == (2.0, 0.6) and (out['b']['plain'], out['b']['score']) == (1.0, 0.9)
    s.clean = [1, 2]
    for rid, r in out.items():
        (tmp_path / rid).mkdir()
        old = {**{k: v for k, v in r.items() if k != 'plain'}, 'score': r['plain']}
        (tmp_path / rid / 'result.json').write_text(json.dumps({'run': {'id': rid, 'variants': [{'name': 'x'}]}, 'ref': {'production': ref}, 'graded': 2, 'result': {'cpo': {'x': old}}}))
    assert [r for _, r, _ in T.ranking(['a', 'b'])] == ['a', 'b']
    for _ in range(2):
        s.regrade()
        assert [(p, r) for p, r, _ in T.ranking(['a', 'b'])] == [(0.9, 'b'), (0.6, 'a')] and T.ranking(['a', 'b'], 'plain')[0][:2] == (2.0, 'a')
    assert T.resolve({'id': 'k', 'by': 'plain', 'from_best': ['a', 'b'], 'variants': [{'name': 'n', 'init': '@best'}]})['variants'][0]['init'] == 'a/x'


def test_saving_memory_does_not_change_the_training():
    """途中の値を残さず計算し直す作り（TPU の 16GB に収めるため）でも、損失と勾配は同じ（ドロップアウトとノイズも同じ乱数）。"""
    base, lora, ropes = model()
    b = {k: v for k, v in M.pack(sents(), 48, 2, None)[0].items() if k != 'rows'}

    def run(remat):
        key = jax.random.key(3, impl='rbg')
        return jax.value_and_grad(lambda l: (M.pack_nll(base, l, jnp.float32(2), ropes, b, key, .1, 5.0, remat, chunk=16) * b['w']).sum())(lora)
    want = run('')
    for r in ('dots', 'full'):
        got = run(r)
        assert float(got[0]) == pytest.approx(float(want[0]), rel=1e-5)
        jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-3, atol=1e-4), got[1], want[1])


def test_pairs_stay_together_and_loss_matches_by_hand():
    base, lora, ropes = model()
    rows = sents(14, 5)
    two = [(p[:2] + list(x), 2) for i, (x, p) in enumerate(((s[0], s[0]) for s in rows))]
    bs = M.pack(two, 48, 3, random.Random(0), group=2, max_groups=3)
    assert all(len(b['rows']) % 2 == 0 and len(b['rows']) <= 6 and all(b['rows'][i] + 1 == b['rows'][i + 1] and b['rows'][i] % 2 == 0 for i in range(0, len(b['rows']), 2)) for b in bs)
    assert sorted(i for b in bs for i in b['rows']) == list(range(14))
    b, s = bs[0], jnp.float32(2)
    one = {}
    for i in b['rows']:
        q = M.pack([two[i]], 48, 1, None)[0]
        one[i] = -float((M.pack_nll(base, lora, s, ropes, q) * q['w']).sum() / q['w'].sum())
    c, r = np.array([one[i] for i in b['rows'][::2]]), np.array([one[i] for i in b['rows'][1::2]])
    want = np.mean(np.log1p(np.exp(-1.5 * (c - r))) - 1.0 * c)
    dev = {k: v for k, v in b.items() if k != 'rows'}
    got, (win, n) = M.cpo_loss(M.pack_nll(base, lora, s, ropes, dev), dev, 5, 1.5, 1.0)
    assert float(got) == pytest.approx(want, rel=1e-4) and int(n) == len(c) and int(win) == int((c > r).sum())


def test_change_from_the_first_weights_is_measured_by_hand():
    """「変えたくない文」の損失 = 学習前の重みの確率からの離れ方（KL）。同じ重みなら 0、違えば手計算と同じ。"""
    base, lora, ropes = model()
    other = {m: (a, b * 1.5) for m, (a, b) in lora.items()}
    b = {k: v for k, v in M.pack(sents(), 48, 2, None)[0].items() if k != 'rows'}
    s, w = jnp.float32(2), b['w'] > 0
    assert float(jnp.abs(M.pack_kl(base, lora, lora, s, ropes, b, chunk=16)[w]).max()) < 1e-5
    cs, mask = M.pack_ctx(b, ropes)
    q, p = (jax.nn.log_softmax(M.logits(base, M.hidden(base, l, s, b['ids'], cs, mask)), -1) for l in (other, lora))
    np.testing.assert_allclose(M.pack_kl(base, other, lora, s, ropes, b, chunk=16)[w], (jnp.exp(p) * (p - q)).sum(-1)[w], atol=1e-5)


def test_holding_other_sentences_limits_the_change(tmp_path, monkeypatch):
    """対と一緒に「変えたくない文」を流すと、その文での確率が、流さないときより学習前に近いまま残る。強さ 0 なら、流さない学習と同じ重みになる。"""
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    base, lora, ropes = model()
    c = T.Chips()
    pairs = M.pack([(p, 2) for p, _ in sents(14, 5)], 128, 3, None, group=2, max_groups=8)[0]
    still = M.pack([(p, 1) for p, _ in sents(9, 11)], 128, 2, None)[0]
    both = {**pairs, **{'a_' + k: v for k, v in still.items() if k != 'rows'}}
    num = {'lr': 3e-3, 'ratio': 1.0, 'wd': 0.0, 'drop': 0.0, 'neft': 0.0, 'clip': 1.0, 'beta': 1.5, 'nll': 0.2}

    def train(kind, batch, hold):
        hp = c.put([{**{k: np.float32(v) for k, v in num.items()}, 'hold': np.float32(hold), 'seed': np.int32(1), 'scale': np.float32(2), 'total': np.int32(12), 'warm': np.float32(1), **({'ref': lora} if kind == 'cpo_hold' else {})}] * c.n)
        l, o = c.put([lora] * c.n), c.put([M.adamw_init(lora)] * c.n)
        for i in range(12):
            l, o, _ = c.step(kind, c.put([base] * c.n), l, o, c.feed([[batch]] * c.n, 0), hp, c.put([np.int32(i)] * c.n))
        l = jax.tree.map(lambda x: np.asarray(x)[0], l)
        b = {k: v for k, v in still.items() if k != 'rows'}
        return l, float((M.pack_kl(base, l, lora, jnp.float32(2), ropes_long, b) * b['w']).sum() / b['w'].sum())
    ropes_long = jnp.asarray(M.rope_tables(128))
    plain, free = train('cpo', pairs, 0.0)
    same, _ = train('cpo_hold', both, 0.0)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=2e-5), plain, same)
    _, kept = train('cpo_hold', both, 5.0)
    assert kept < 0.6 * free, (kept, free)


def test_only_pairs_not_yet_told_apart_are_learned(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    base, lora, _ = model()
    c = T.Chips()
    enc = [(p, 2) for p, _ in sents(14, 5)]
    batches = M.pack(enc, 128, 3, random.Random(0), group=2, max_groups=3)   # 組の順番を混ぜて束ねても、差は元の順番で返る
    one = c.row_loss(c.put([base] * c.n), c.put([lora] * c.n), c.put([np.float32(2)] * c.n), [enc] * c.n)[0]
    got = c.gaps(c.put([base] * c.n), c.put([lora] * c.n), c.put([np.float32(2)] * c.n), [batches] * c.n)[0]
    np.testing.assert_allclose(got, one[1::2] - one[0::2], atol=1e-3)
    assert c.gaps(None, None, None, [[]] * c.n)[0].size == 0
    rows, h = list('abcdefg'), {'hard': float(np.sort(got)[3]), 'easy': 0.0}
    assert T.unlearned(rows, got, h, 1) == [r for r, g in zip(rows, got) if g < h['hard']] and len(T.unlearned(rows, got, h, 1)) == 3
    assert T.unlearned(rows, got, {'hard': None}, 1) == rows and T.unlearned(rows, got, {**h, 'easy': 1.0}, 1) == rows


def test_new_material_is_fetched_when_the_plan_asks_for_it(tmp_path, monkeypatch):
    import store
    monkeypatch.setattr(T, 'TMP', str(tmp_path))
    for k in ('WORK', 'BUILD', 'BIG'):
        monkeypatch.setattr(T, k, str(tmp_path / k))
        (tmp_path / k).mkdir()
    for f in ('prepared', 'own.json', 'ref_9.json', 'keep.txt'):
        (tmp_path / f).write_text('')
    pulled, plan = [], {}
    monkeypatch.setattr(store, 'pull', pulled.append)
    monkeypatch.setattr(T, 'read_plan', lambda: plan)
    monkeypatch.setenv('TPU_PACK', 'もとの場所')
    T.prepare()
    assert not pulled and (tmp_path / 'WORK').exists()   # 計画に pull が無ければ、そのまま使い回す
    plan['pull'] = 1

    def stop(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(T.os, 'makedirs', stop)   # 取り直したあとの、展開の始まりで止める
    with pytest.raises(KeyboardInterrupt):
        T.prepare()
    assert pulled == [str(tmp_path / 'fresh')] and sorted(os.listdir(tmp_path)) == ['keep.txt', 'prepared'] and os.environ['TPU_PACK'].endswith(store.PACK)


def test_mix_adds_the_matrices():
    a, b = ({m: (x, np.random.default_rng(s).normal(size=y.shape).astype(np.float32)) for m, (x, y) in M.lora_init(s, r=4).items()} for s in (1, 2))
    full = lambda l, m, i: l[m][1][i] @ l[m][0][i]
    got, kept = M.lora_mix([(a, .7), (b, .2)], r=8)
    assert kept == pytest.approx(1) and all(np.allclose(full(got, m, 3), .7 * full(a, m, 3) + .2 * full(b, m, 3), atol=1e-4) for m in a)
    small, kept = M.lora_mix([(a, .7), (b, .2)], r=4)
    assert .5 < kept < 1 and small['qkv'][0].shape == a['qkv'][0].shape
    assert np.allclose(M.lora_mix([(a, .5)])[0]['o'][1], a['o'][1] * .5)


def test_forgotten_rows_alternate_directions():
    rows = [{'src_lang': 'ja', 'tgt_lang': t, 'source': str(i)} for i, t in enumerate(['ne', 'ne', 'ne', 'vi', 'vi'])]
    got = T.forgotten(rows, [.1, .5, .3, .2, .01], 3, .05)
    assert [r['source'] for r in got] == ['1', '3', '2']


def test_waits_for_a_fix_when_the_tpu_is_not_usable(tmp_path, monkeypatch):
    """TPU が見えないときは枠を手放さずに待ち、直したコードが届いたら入れ替えて続ける。届かなければ fix_min で終わる。"""
    import shutil

    import tpu_boot
    clock = [1000.0]
    monkeypatch.setattr(time, 'time', lambda: clock[0])
    monkeypatch.setattr(time, 'sleep', lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(T, 'OUT', str(tmp_path / 'out'))
    monkeypatch.setattr(T, 'TMP', str(tmp_path / 'tmp'))
    monkeypatch.setattr(T, 'pip', lambda *a: True)
    monkeypatch.setattr(T, 'tpu_env', lambda: None)
    monkeypatch.delenv('TPU_FAKE', raising=False)
    monkeypatch.delenv('TPU_T0', raising=False)
    new_code = [False]

    def fetch(dst):
        shutil.rmtree(dst, ignore_errors=True)
        for d in ('runner', 'tools'):
            os.makedirs(os.path.join(dst, d))
        with open(os.path.join(ROOT, 'runner', 'tpu_train.py'), encoding='utf-8') as f, open(os.path.join(dst, 'runner', 'tpu_train.py'), 'w', encoding='utf-8') as g:
            g.write(f.read() + ('# 直した\\n' if new_code[0] and clock[0] > 5000 else ''))
        with open(os.path.join(dst, 'tools', 'tpu_train.json'), 'w') as f:
            json.dump({'n': 1, 'fix_min': 90, 'idle_min': 1, 'runs': [{'id': 'x', 'variants': []}]}, f)
        return True
    monkeypatch.setattr(tpu_boot, 'fetch', fetch)
    assert T.supervise() == 1 and 90 * 60 < clock[0] - 1000 < 95 * 60  # 直しが来ない

    class Swap(Exception):
        pass

    def execve(exe, argv, env):
        assert argv[-1].endswith('cm/runner/tpu_train.py') and env['TPU_T0'] == str(start)
        raise Swap
    monkeypatch.setattr(os, 'execve', execve)
    monkeypatch.delenv('TPU_T0', raising=False)
    clock[0], new_code[0] = 1000.0, True
    start = 1000.0
    with pytest.raises(Swap):
        T.supervise()
    assert 5000 < clock[0] < 5400


def test_a_run_that_fails_early_is_tried_once_more(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    for d in ('runner', 'tools'):
        (root / d).mkdir(parents=True)
    (root / 'runner/tpu_train.py').write_text(
        "import os, sys\nn = f'{os.environ[\"TPU_OUT\"]}/n_{sys.argv[2]}'\nk = int(open(n).read()) if os.path.exists(n) else 0\n"
        "open(n, 'w').write(str(k + 1))\nsys.exit(0 if sys.argv[2] == 'a' and k else 1)\n")
    (root / 'tools/tpu_train.json').write_text(json.dumps({'n': 3, 'runs': [{'id': 'a'}, {'id': 'b'}]}))
    monkeypatch.setattr(T, 'ROOT', str(root))
    monkeypatch.setattr(T, 'OUT', str(tmp_path / 'out'))
    monkeypatch.setattr(T, 'TMP', str(tmp_path / 'tmp'))
    monkeypatch.setattr(T, 'bundle', lambda runs: None)
    monkeypatch.setenv('TPU_OUT', str(tmp_path / 'out'))
    monkeypatch.setenv('TPU_FAKE', '1')
    monkeypatch.setenv('TPU_T0', str(time.time()))
    assert T.supervise() == 0
    state = json.loads((tmp_path / 'out/state.json').read_text())
    assert state['done'] == ['a'] and state['failed'] == {'b': 3}                       # a は 2 回目で成功
    assert [(tmp_path / f'out/n_{r}').read_text() for r in 'ab'] == ['2', '2']            # やり直しは 1 回だけ


def test_choice_looks_at_both_letters_and_meaning():
    s = T.Session.__new__(T.Session)
    row = lambda c, m: {f: {'mean': {'general': c, 'care': c}, 'mx': {'general': m, 'care': m}, 'fatal': 0, 'right': 0} for f in ('train', 'app')}
    ref = row(50.0, 3.0)
    out = s.show({'a': row(51.0, 3.0), 'b': row(50.0, 2.8)}, ref)
    assert out['a']['score'] == 0.5 and out['b']['score'] == 1.0 and out['b']['chrf'] == 0
    for r in ref.values():
        r.pop('mx')
    assert s.show({'b': row(51.0, 9.0)}, ref)['b']['score'] == 1.0   # 物差しに無ければ、文字の近さだけで比べる


def test_pairs_with_a_mistake_of_today_come_first():
    s = T.Session.__new__(T.Session)
    row = lambda k: {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': k}
    good, ok, poor = ('良', 80.0, 1.0, False), ('並', 60.0, 1.0, False), ('遠', 10.0, 9.0, False)
    drawn = [(row('a'), [good, poor]), (row('b'), [ok, good, poor]), (row('c'), [good, ok]), (row('d'), [good, ('近', 79.0, 1.0, False)]), (row('e'), [('反', 95.0, 0.0, True)])]
    how = {**T.RANK, 'gap': 0.1}
    got = [(r['source'], r['chosen'], r['rejected']) for r in s.ranked(drawn, how)]
    assert got == [('b', '良', '並'), ('a', '良', '遠')]   # いまの訳の誤りが先。遠い訳は同じ数まで、差の大きいものから
    assert len(s.ranked(drawn, {**how, 'far': 2})) == 3 and len(s.ranked(drawn, {**how, 'most': 1})) == 1


def test_numbers_stay_in_digits():
    w = T.written
    assert w('ne', '2時間のスピーチ', 'दुई घण्टाको भाषण') == ('2 घण्टाको भाषण', 'दुई घण्टाको भाषण')      # いまの訳が言葉 → 数字に直したものが正
    assert w('ne', '2時間のスピーチ', '२ घण्टाको भाषण') == ('२ घण्टाको भाषण', 'दुई घण्टाको भाषण')          # いまの訳が数字 → 言葉に変えたものが誤
    assert w('vi', '史上5回目', 'lần thứ năm trong lịch sử') == ('lần thứ 5 trong lịch sử', 'lần thứ năm trong lịch sử')
    assert w('vi', '5人いました', 'năm ngoái có người') is None and w('vi', '3人で火曜日に', 'thứ ba') is None  # 去年の năm、火曜日の thứ ba は数字ではない
    assert w('ja', '2 người lúc 3 giờ', '二人で3時に') == ('2人で3時に', '二人で3時に')
    assert w('ja', 'lúc 3 giờ', 'おやつの時間に') is None and w('ne', '3時と4時', 'तीन बजे') is None           # 落ちている数があれば使わない
    assert w('ja', '37.5 độ', '37.5度') is None and w('ja', '1 lần', '一緒に') is None


def test_digit_pairs_take_the_mistakes_of_today_first():
    import reboot_v2_pipeline as P
    s = T.Session.__new__(T.Session)
    s.P, s.cfg, s.run = P, {}, {}
    row = lambda k: {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': k}
    hy = lambda y: [(y, 50.0, 1.0, False), ('別の訳', 40.0, 2.0, False)]
    drawn = [(row('2人います'), hy('Có 2 người.')), (row('3人います'), hy('Có ba người.')), (row('人がいます'), hy('Có người.')), (row('4人います'), hy('Có người.')), (row('空'), [])]
    got = [(r['chosen'], r['rejected'], r['domain']) for r in s.digit_pairs(drawn, 9)]
    assert got == [('Có 3 người.', 'Có ba người.', 'rank_digits'), ('Có 2 người.', 'Có hai người.', 'rank_digits')]
    assert len(s.digit_pairs(drawn, 1)) == 1 and len(s.ranked(drawn, {**T.RANK, 'gap': 9, 'digits': 9})) == 2 and s.ranked(drawn, {**T.RANK, 'gap': 9}) == []


def test_the_app_path_teaches_the_plain_sentence(tmp_path, monkeypatch):
    """アプリの言い換えとヒントで良くなった訳は、ヒントを付けた形と、話したままの文の両方の手本になる。"""
    import reboot_v2_pipeline as P
    monkeypatch.setattr(T, 'WORK', str(tmp_path))
    rows = [{'src_lang': 'vi', 'tgt_lang': 'ja', 'source': 'Phụ em với', 'read': 'Giúp em với', 'glossary': [['Giúp em', '私を手伝って']], 'target': '私を手伝ってください。'},
            {'src_lang': 'vi', 'tgt_lang': 'ja', 'source': 'Bác há miệng ra ạ', 'read': 'Bác hãy há miệng ra ạ', 'glossary': [], 'target': ''},
            {'src_lang': 'vi', 'tgt_lang': 'ja', 'source': 'Xin chào', 'read': 'Xin chào.', 'glossary': [], 'target': ''}]
    (tmp_path / T.HINTED).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    asked = []

    def answer(lora, ps, draw=None):
        asked.append((draw is not None, ps))
        return ['こんにちは。' if 'Xin chào' in p else '口を開けてください。' if 'hãy há' in p else '口を開けています。' if 'há miệng' in p else '妹さんと。' if 'Phụ em' in p else
                ('手伝ってください。' if draw is None else '私を手伝ってください。') for p in ps]
    s = T.Session.__new__(T.Session)
    s.P, s.cfg, s.run, s.enc, s.translate_all = P, {}, {}, T.Encoder(P, None, []), answer
    s.judge = lambda trios: [{'私を手伝ってください。': 0.0, '手伝ってください。': 2.0}.get(y, 9.0) for _, y, _ in trios]
    got = s.helped({}, 'app', {**T.HELPED, 'n': 2})
    assert [(r['domain'], r['source'], r['chosen'], r['rejected']) for r in got] == [
        ('helped_told', 'Giúp em với', '私を手伝ってください。', '手伝ってください。'),
        ('helped_plain', 'Phụ em với', '私を手伝ってください。', '妹さんと。'),
        ('helped_plain', 'Bác há miệng ra ạ', '口を開けてください。', '口を開けています。')]
    assert got[0]['told'] and got[0]['glossary'] and 'told' not in got[1]
    assert [d for d, _ in asked] == [False, False, True] and not any('glossary' in p for p in asked[0][1]) and 'Giúp em<|plamo:item|>私を手伝って' in ''.join(asked[1][1])
    assert all('form<|plamo:val|>polite' in p for _, ps in asked for p in ps)
    assert [r['domain'] for r in s.helped({}, 'app', {**T.HELPED, 'n': 2, 'told': False})] == ['helped_plain'] * 2
    # 言葉の授業: ヒントを付けると言葉が出て、付けないと出ない文だけ。src の数には入らない
    sound = {'hinted': {'セミ': 'Con ve sầu đang kêu.', 'カエル': 'Có con ếch.', 'トンボ': 'Có con bọ.'}, 'plain': {'セミ': 'Con sâu bướm đang kêu.', 'カエル': 'Có con ếch ạ.', 'トンボ': 'Có con ong.'}}
    word = [{'src_lang': 'ja', 'tgt_lang': 'vi', 'source': f'{w}がいます。', 'read': f'{w}がいます。', 'glossary': [[w, v]], 'target': '', 'word': v} for w, v in (('セミ', 'con ve sầu'), ('カエル', 'con ếch'), ('トンボ', 'con chuồn chuồn'))]
    (tmp_path / T.HINTED).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in word), encoding='utf-8')
    s.translate_all = lambda lora, ps, draw=None: [next(v for k, v in sound['hinted' if '<|plamo:item|>' in p else 'plain'].items() if k in p) for p in ps]
    assert [(r['domain'], r['chosen'], r['rejected']) for r in s.helped({}, 'app', {**T.HELPED, 'src': 0})] == [('helped_word', 'Con ve sầu đang kêu.', 'Con sâu bướm đang kêu.')]
    assert s.helped({}, 'app', {**T.HELPED, 'words': 0}) == []
    assert T.shows('रातभर जाग्राम', 'हिजो रातभर जागेर पढेँ।') and T.shows('ब्वाँसो', 'मैले ब्वाँसोलाई देखेँ।') and T.shows('đi làm xa nhà', 'Bố đi làm xa nhà.') and not T.shows('セミ', '虫が鳴いています。')
    s.enc = types.SimpleNamespace(prefix=lambda r, f, drop, turns=(): f'{f}|{drop}|{r["source"]}', ids=lambda t, special: [t])
    monkeypatch.setattr(T, 'LENGTH', 9)
    assert [two[0][0][0] for _, two in s.pair_ids(got, 'train', 0)] == ['app|False|Giúp em với', 'train|True|Phụ em với', 'train|True|Bác há miệng ra ạ']


def test_a_reversed_answer_is_never_the_good_one():
    """「忘れませんでした」が「忘れました」になった訳は、人の訳に字面が近くても手本にしない。"""
    import reboot_v2_pipeline as P
    for tl, human, y, bad in (('ja', '薬を忘れませんでした。', '薬を忘れました。', True), ('ja', '薬を飲まなければなりません。', '薬を飲む必要があります。', False), ('ja', '寒くないですか？', '寒いですか？', False),
                              ('ja', 'すみません、少しお待ちください。', '少し待ってください。', False), ('ne', 'मैले औषधि बिर्सिनँ।', 'मैले औषधि बिर्सेँ।', True), ('ne', 'झ्याल नखोल्नुहोस्।', 'झ्याल खोल्नु हुँदैन।', False),
                              ('ne', 'नयाँ नर्स नेपालबाट आउनुभयो।', 'ट्रेनबाट आउनुभयो।', False), ('vi', 'Bác không được uống nước.', 'Bác uống nước đi ạ.', True), ('vi', 'Bác có đau không ạ?', 'Bác đau hả?', False)):
        assert T.turned(tl, human, y) == bad, (human, y)
    s = T.Session.__new__(T.Session)
    s.P, s.cfg, s.run = P, {}, {}
    r = {'src_lang': 'vi', 'tgt_lang': 'ja', 'source': 'Tôi không quên thuốc.', 'target': '薬を忘れませんでした。'}
    said = [s.scored(P._import_sacrebleu(), r, r['target'], y, 1.0) for y in ('薬を忘れました。', '私はお薬のことを忘れていません。')]
    assert [x[3] for x in said] == [True, False] and T.best_pair(said, 'both', 0.1)[:3] == ('私はお薬のことを忘れていません。', '薬を忘れました。', 'いまの訳')


def test_own_sentences_can_be_kept_too(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'WORK', str(tmp_path))
    row = lambda x, y: {'src_lang': 'vi', 'tgt_lang': 'ja', 'source': x, 'target': y}
    (tmp_path / T.KEPT).write_text('\n'.join(json.dumps(row(*z), ensure_ascii=False) for z in (('hột gà', '卵'), ('đi tiêu ra máu', '血便'))), encoding='utf-8')
    s = T.Session.__new__(T.Session)
    s.rows = {'p1': [row(f'Câu người dịch số {i}', f'人の訳 {i}') for i in range(9)], 'p2': []}
    s.enc = types.SimpleNamespace(row=lambda r, form, x: r['source'])
    s.M = types.SimpleNamespace(pack=lambda enc, length, lanes, rnd: enc)
    assert len(s.held_still(4, 'mix', frozenset())) == 4
    got = s.held_still(4, 'mix', frozenset({'hột gà'}), True)
    assert len(got) == 5 and got[-1] == 'đi tiêu ra máu'


def test_sentences_with_numbers_can_be_drawn_first():
    s = T.Session.__new__(T.Session)
    mk = lambda i, d: {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': f'これは試しに書いた文です{chr(0x3042 + i)}' + ('、2人' if d else ''), 'target': 'câu thử nghiệm', 'domain': 'human_x' if i % 2 else 'care_x'}
    s.rows = {'big': [mk(i, i % 5 == 0) for i in range(40)], 'p2': []}
    n = lambda rs: sum('2人' in r['source'] for r in rs)
    a, b = s.draw_sources(10, 1), s.draw_sources(10, 1, 0.5)
    assert len(a) == len(b) == 10 and n(b) >= 5 and len({r['source'] for r in b}) == 10
    assert a == s.draw_sources(10, 1, 0.0)


def test_ranked_pairs_are_not_refused_for_being_hard():
    import reboot_v2_pipeline as P
    cc = {'max_val_loss_increase': 0.02, 'min_pref_acc': 0.7}
    ask = lambda v, a, b, h, i, x, y: T.adoption(P, T.merged({'cpo': v})['cpo'], cc, (a, h, x), (b, i, y), x, 137)[0]
    hard = (0.45, 0.60, None, None, 0.70, 0.73)   # 学習前 45% → 60%、検証損失 +0.03
    assert not ask({}, *hard) and ask({'rank': {}}, *hard)
    assert not ask({'rank': {}}, 0.45, 0.60, None, None, 0.70, 0.80) and not ask({'rank': {}}, 0.60, 0.45, None, None, 0.70, 0.73)
    assert not ask({'rank': {}}, 0.45, 0.60, 0.9, 0.8, 0.70, 0.71)   # 禁止・数字が下がったら、これまでどおり採らない
    full = (0.978, 0.978, 0.490, 0.4965)   # 12-26 の run z2 の形: 取り置きは変わらず、検証損失が少し上がる
    assert all(ask(v, 0.48, 0.56, *full) for v in ({'rank': {}}, {'helped': {}}, {'hold': 1.0}))
    assert not ask({}, 0.75, 0.80, *full) and not ask({'rank': {}}, 0.56, 0.55, *full)


def test_a_training_thrown_away_is_marked_and_not_ranked_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(T, 'OUT', str(tmp_path))
    v = lambda n, **k: {'name': n, 'init': 'w1/a', 'p1': None, 'p2': None, 'cpo': {}, **k}
    s = T.Session.__new__(T.Session)
    s.c, s.run, s.clean, s.dir = types.SimpleNamespace(n=4), {'id': 'w2', 'variants': [v('same'), v('new'), v('weak', scale=0.9)]}, [], str(tmp_path / 'w2')
    s.use([T.merged(x) for x in s.run['variants']])
    s.start_lora = lambda v: {}
    s.M = types.SimpleNamespace(lora_save=lambda *a: None)
    s.score = lambda names, *a: {n: 1.0 for n in names if n}
    s.show = lambda res, *a: {n: {'score': x} for n, x in res.items()}

    def cpo(loras):
        s.undone['cpo'] = {'same': '検証損失が上がりすぎ', 'weak': '学ばせる対が無い'}
        return loras
    s.cpo = cpo
    for rid, res in (('w1', {'p2': {'a': {'score': 1.0}}}), ('w2', None)):
        (tmp_path / rid).mkdir()
        if res:
            (tmp_path / rid / 'result.json').write_text(json.dumps({'run': {'variants': [{'name': 'a', 'p2': {}}]}, 'result': res}), encoding='utf-8')
    s.part({'production': None, T.BASE: None}, {}, '')
    x = json.loads((tmp_path / 'w2' / 'result.json').read_text(encoding='utf-8'))
    assert [T.untrained(x, v) for v in x['run']['variants']] == ['検証損失が上がりすぎ', '', '学ばせる対が無い']
    assert {n for _, _, v in T.ranking(['w1', 'w2']) for n in [v['name']]} == {'a', 'new', 'weak'}   # 「same」は w1/a と同じ重み
    assert {v['name'] for _, _, v in T.ranking(['w2'])} == {'same', 'new', 'weak'}
