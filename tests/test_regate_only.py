import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import colab_run


def _mk(tmp, fails, sem_newer=True):
    os.makedirs(tmp / 'adapter_reboot_v2')
    a = tmp / 'adapter_reboot_v2' / 'adapter_model.safetensors'
    a.write_bytes(b'x')
    s = tmp / 'stat_eval_semantic_adapter_reboot_v2.json'
    s.write_text(json.dumps({'guard': {'ok': False, 'fails': fails}}), encoding='utf-8')
    now = time.time()
    os.utime(a, (now - 100, now - 100))
    os.utime(s, (now, now) if sem_newer else (now - 200, now - 200))
    return str(tmp)


def test_regate_when_only_unmeasured(tmp_path):
    assert colab_run.regate_only(_mk(tmp_path, ['未測定の条件あり（判定役 LLM 未測定）→ この環境では合格にしない']))


def test_no_regate_when_really_lost(tmp_path):
    assert colab_run.regate_only(_mk(tmp_path, ['判定役 LLM で本番が有意に優勢'])) == ''


def test_no_regate_when_candidate_changed(tmp_path):
    assert colab_run.regate_only(_mk(tmp_path, ['未測定の条件あり'], sem_newer=False)) == ''


def test_no_regate_without_files(tmp_path):
    assert colab_run.regate_only(str(tmp_path)) == ''


def test_new_rounds_stop_at_the_shorter_limit(tmp_path):
    p = tmp_path / 'r.json'
    p.write_text(json.dumps({'colab': {'new_round_within_hours': 1.2}}), encoding='utf-8')
    assert colab_run.round_hours(8.0, str(p)) == 1.2 and colab_run.round_hours(1.0, str(p)) == 1.0
    p.write_text('{}', encoding='utf-8')
    assert colab_run.round_hours(8.0, str(p)) == 8.0 and colab_run.round_hours(8.0, str(tmp_path / 'none')) == 8.0


def test_care_ref_guard_modes():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
    import reboot_v2_pipeline as P
    sig = {'care_ref_guard': {'mode': 'significant', 'alpha': 0.05, 'hard_floor': -1.0}}
    assert P._care_ref_guard_ok(-0.54, 0.254, sig)            # 誤差の範囲 → 止めない
    assert not P._care_ref_guard_ok(-0.54, 0.01, sig)         # 有意に悪い → 止める
    assert not P._care_ref_guard_ok(-1.2, 0.30, sig)          # 下限より悪い → 止める
    assert P._care_ref_guard_ok(+0.3, 0.01, sig)              # 良いほうに有意 → 止めない
    assert not P._care_ref_guard_ok(-0.54, None, sig)         # p が無ければ今までの基準
    assert not P._care_ref_guard_ok(-0.54, 0.254, {})         # 設定なし = 固定 -0.20
    assert P._care_ref_guard_ok(-0.10, 0.254, {})


def test_regate_token_once(tmp_path):
    work = _mk(tmp_path, ['CareRef'])
    rep = tmp_path / 'stat_eval_2000_reboot_v2.json'
    rep.write_text('{}')
    rules = tmp_path / 'rules.json'
    rules.write_text(json.dumps({'colab': {'regate_token': 't1'}}))
    assert colab_run.regate_token(work, str(rules)) == 't1'
    colab_run.mark_regate_done(work, 't1')
    assert colab_run.regate_token(work, str(rules)) == ''            # 同じ合図は 1 回だけ
    rules.write_text(json.dumps({'colab': {'regate_token': 't2'}}))
    assert colab_run.regate_token(work, str(rules)) == 't2'
    old = time.time() - 500
    os.utime(rep, (old, old))
    assert colab_run.regate_token(work, str(rules)) == ''            # 候補が判定より新しい（学習し直した）→ 使わない
    rules.write_text('{}')
    assert colab_run.regate_token(work, str(rules)) == ''


def test_care_ref_anchor_seeded_once_from_previous_gate(tmp_path):
    import json
    import importlib
    pl = importlib.import_module('pipeline.reboot_v2_pipeline') if 'pl' not in globals() else globals()['pl']
    items = [{'src': 'a', 'sl': 'ja', 'tl': 'ne', 'ref': 'x'}, {'src': 'b', 'sl': 'ja', 'tl': 'vi', 'ref': 'y'}]
    w = str(tmp_path)
    assert pl._care_ref_anchor(w, items, 'adapter_x') is None  # 前回の出力が無ければ作らない
    json.dump({'baseline': 'adapter_production_current', 'items': [dict(items[0], cand='c1', base='b1'), dict(items[1], cand='c2', base='b2')]},
              open(tmp_path / 'stat_eval_care_ref_outputs_adapter_x.json', 'w'))
    anc = pl._care_ref_anchor(w, items, 'adapter_x')
    assert anc['preds'] == ['b1', 'b2']
    # 2 回目は出力ファイルが書き換わっていても、最初の訳のまま
    json.dump({'baseline': 'z', 'items': [dict(items[0], cand='c1', base='NEW'), dict(items[1], cand='c2', base='NEW')]},
              open(tmp_path / 'stat_eval_care_ref_outputs_adapter_x.json', 'w'))
    assert pl._care_ref_anchor(w, items, 'adapter_x')['preds'] == ['b1', 'b2']
    # 問題が変わったら使わない
    assert pl._care_ref_anchor(w, items[:1], 'adapter_x') is None


def test_care_ref_anchor_prefers_older_production_in_cache(tmp_path):
    import importlib
    import json
    pl = importlib.import_module('pipeline.reboot_v2_pipeline') if 'pl' not in globals() else globals()['pl']
    items = [{'src': 'a'}, {'src': 'b'}]
    cur = 'adapter_production_current|NEW|sig|model|bf16'
    cache = {'adapter_production_current|OLD0|sig0|model|fp32': {'preds': ['x', 'x']},  # 問題も精度も違う
             'adapter_reboot_v2|CAND|sig|model|bf16': {'preds': ['c', 'c']},             # 本番ではない
             'adapter_production_current|OLD|sig|model|bf16': {'preds': ['o1', 'o2']},
             cur: {'preds': ['n1', 'n2']}}
    # 昇格の直後: 前回のゲートの base はもう新しい本番 → 使わず、保管にある前の本番を使う
    json.dump({'baseline': 'adapter_production_current', 'items': [{'src': 'a', 'base': 'n1'}, {'src': 'b', 'base': 'n2'}]},
              open(tmp_path / 'stat_eval_care_ref_outputs_x.json', 'w'))
    no_old = {k: v for k, v in cache.items() if '|OLD|' not in k}
    assert pl._care_ref_anchor(str(tmp_path), items, 'x', no_old, cur) is None
    assert not (tmp_path / 'care_ref_anchor.json').exists()
    anc = pl._care_ref_anchor(str(tmp_path), items, 'x', cache, cur)
    assert anc['preds'] == ['o1', 'o2'] and 'OLD' in anc['label']
    # 次の昇格のあとも、最初に決めた比較相手のまま
    cur2 = 'adapter_production_current|NEWER|sig|model|bf16'
    assert pl._care_ref_anchor(str(tmp_path), items, 'x', {**cache, cur2: {'preds': ['m', 'm']}}, cur2)['preds'] == ['o1', 'o2']


def test_care_ref_anchor_is_separate_per_prompt_form(tmp_path, monkeypatch):
    import importlib
    import json
    import store
    pl = importlib.import_module('pipeline.reboot_v2_pipeline')
    items = [{'src': 'a'}, {'src': 'b'}]
    out = tmp_path / 'stat_eval_care_ref_outputs_x.json'
    rows = [{'src': 'a', 'base': 'b1'}, {'src': 'b', 'base': 'b2'}]
    json.dump({'baseline': 'old', 'items': rows}, open(out, 'w'))
    assert pl._care_ref_anchor(str(tmp_path), items, 'x')['preds'] == ['b1', 'b2']  # 今までの形
    monkeypatch.setitem(pl._PROMPT, 'form', 'app')
    # 形を変えた直後: 前回の出力は別の形で訳したものなので、比較相手にしない（今までの形のファイルも使わない）
    assert pl._care_ref_anchor(str(tmp_path), items, 'x') is None
    # 同じ形で訳した前回の出力なら使う。今までの形の比較相手はそのまま残る
    json.dump({'baseline': 'old', 'prompt_form': 'app', 'items': [dict(r, base=r['base'] + '-app') for r in rows]}, open(out, 'w'))
    assert pl._care_ref_anchor(str(tmp_path), items, 'x')['preds'] == ['b1-app', 'b2-app']
    assert json.load(open(tmp_path / 'care_ref_anchor.json'))['preds'] == ['b1', 'b2']
    for name in ('care_ref_anchor.json', 'care_ref_anchor_app.json'):
        assert store._match(name, store.PUSH_PATTERNS)
    assert store._match('care_ref_anchor_app.json', store.SIDE_PATTERNS)


def test_casual_japanese_targets_stay_out_of_the_finishing_step(tmp_path):
    """会話集のくだけた訳は仕上げに入れない（入れると介護の文の訳まで「〜だよ」に寄る）。体言止めと、日本語が原文の行は残す。"""
    import json
    import importlib
    pl = importlib.import_module('pipeline.reboot_v2_pipeline')
    for t in ('お薬を飲んでください。', 'そうですね。', '痛みはありますか？', 'お連れします', 'いいですよ！'):
        assert pl._polite_ja(t) and not pl._casual_ja(t), t
    for t in ('準備しておこうね。', '持ってきてくれる予定だよ。', 'お願いできる？', '手洗いをしてね', '彼は行った。', '片手で作業できないよ。'):
        assert pl._casual_ja(t) and not pl._polite_ja(t), t
    for t in ('入浴介助を実施', 'はい、左側。', '次の休みの予定？'):
        assert not pl._casual_ja(t) and not pl._polite_ja(t), t
    rows = [('ne', 'ja', 'a', '見せて。'), ('ne', 'ja', 'b', '見せてください。'), ('ja', 'ne', '見せて。', 'c'), ('ne', 'ja', 'd', '右側')]
    with open(tmp_path / 'human_phrases_x.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(dict(zip(('src_lang', 'tgt_lang', 'source', 'target'), r)), ensure_ascii=False) + '\n' for r in rows)
    spec = {'file': 'human_phrases_x.jsonl', 'max_rows': 9}
    assert [r['source'] for r in pl._annealing_extra_rows(str(tmp_path), {'extra_files': [{**spec, 'polite_ja': True}]})] == ['b', '見せて。', 'd']
    assert len(pl._annealing_extra_rows(str(tmp_path), {'extra_files': [spec]})) == 4
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    assert {f['file']: bool(f.get('polite_ja')) for f in cfg['training']['phase4_annealing']['extra_files']}['human_phrases_app_ja_ne.jsonl']


def test_annealing_extra_rows_take_first_rows_and_skip_eval(tmp_path):
    import json
    import importlib
    import store
    pl = importlib.import_module('pipeline.reboot_v2_pipeline')
    rows = [{'src_lang': 'ja', 'tgt_lang': 'vi', 'source': f's{i}', 'target': f't{i}', 'origin': 'x'} for i in range(6)]
    with open(tmp_path / 'pivot_human_a.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    cfg = {'extra_files': [{'file': 'pivot_human_a.jsonl', 'max_rows': 3}, {'file': 'pivot_human_missing.jsonl', 'max_rows': 5}]}
    got = pl._annealing_extra_rows(str(tmp_path), cfg, {('ja', 'vi', 's1'), ('vi', 'ja', 't2')})
    assert [r['source'] for r in got] == ['s0', 's3', 's4']  # s1 = 原文が評価と一致、s2 = 訳文が逆向きの評価と一致
    assert set(got[0]) == {'src_lang', 'tgt_lang', 'source', 'target'}
    assert pl._annealing_extra_rows(str(tmp_path), {}, None) == []
    # 保管場所から取り出す対象・追加ファイルとして届く対象の両方に入っている
    assert store._match('pivot_human_alt_ja_vi.jsonl', store.PULL_PATTERNS)
    assert store._match('pivot_human_alt_ja_vi.jsonl', store.SIDE_PATTERNS)
    rules = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    ex = rules['training']['phase4_annealing']['extra_files']
    assert sum(x['max_rows'] for x in ex if x['file'].startswith('pivot_')) <= 600  # 一般文は少量だけ
    assert all(store._match(x['file'], store.PULL_PATTERNS) and store._match(x['file'], store.SIDE_PATTERNS) for x in ex)


def test_annealing_rotates_through_big_file_by_round(tmp_path):
    import json
    import importlib
    pl = importlib.import_module('pipeline.reboot_v2_pipeline')
    with open(tmp_path / 'human_phrases_a.jsonl', 'w', encoding='utf-8') as f:
        for i in range(7):
            f.write(json.dumps({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f's{i}', 'target': f't{i}'}) + '\n')
    cfg = {'extra_files': [{'file': 'human_phrases_a.jsonl', 'max_rows': 3, 'rotate': True}]}
    seen = []
    for rnd in range(3):
        json.dump({'rounds': rnd}, open(tmp_path / 'distill_rounds.json', 'w'))
        got = [r['source'] for r in pl._annealing_extra_rows(str(tmp_path), cfg)]
        assert got == [r['source'] for r in pl._annealing_extra_rows(str(tmp_path), cfg)]  # 同じ回の再開では同じ行
        seen.append(got)
    assert seen == [['s0', 's1', 's2'], ['s3', 's4', 's5'], ['s6', 's0', 's1']]
    (tmp_path / 'distill_rounds.json').unlink()  # 番号が無ければ先頭から
    assert [r['source'] for r in pl._annealing_extra_rows(str(tmp_path), cfg)] == ['s0', 's1', 's2']


def test_fresh_judge_rows_are_isolated_from_training(tmp_path):
    import json
    import importlib
    import store
    pl = importlib.import_module('pipeline.reboot_v2_pipeline')
    assert pl._fresh_judge_rows(str(tmp_path)) == []
    rows = [{'id': 'fj-0', 'set': 'owner', 'sl': 'ja', 'tl': 'ne', 'src': 'お茶をどうぞ召し上がってください', 'ref': 'चिया पिउनुहोस्'},
            {'id': 'fj-1', 'set': 'owner', 'sl': 'ja', 'tl': 'vi', 'src': 'お茶をどうぞ召し上がってください', 'ref': None}]
    with open(tmp_path / pl.FRESH_JUDGE_FILE, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    keys = pl.leak_keys_for_annealing(str(tmp_path), {})
    assert ('ja', 'ne', rows[0]['src']) in keys and ('ne', 'ja', rows[0]['ref']) in keys and ('vi', 'ja', '') not in keys
    bench = pl._distill_bench_index(str(tmp_path), {})
    assert pl._distill_too_similar('ja', 'お茶をどうぞ召し上がってくださいね', bench)  # 似た文も採取・自己蒸留に使わない
    for pats in (store.PULL_PATTERNS, store.SIDE_PATTERNS):
        assert store._match(pl.FRESH_JUDGE_FILE, pats)
    assert not store._match(pl.FRESH_JUDGE_FILE, store.SOURCE_PATTERNS)  # 届けても prepare のやり直しにしない
    assert store._match(pl.FRESH_JUDGE_CACHE_FILE, store.PULL_PATTERNS) and store._match(pl.FRESH_JUDGE_CACHE_FILE, store.PUSH_PATTERNS)


def test_stale_pending_promotion_is_dropped(tmp_path):
    import tarfile
    import store
    work = tmp_path / 'w'
    (work / 'pending_promotion').mkdir(parents=True)
    (work / 'personal_lora.gguf').write_bytes(b'PROD')
    (work / 'pending_promotion' / 'personal_lora.gguf').write_bytes(b'PROD')  # 本番と同じ = 反映済みの残り
    os.makedirs(store._side(str(work)), exist_ok=True)
    prev = tmp_path / 'prev.pack'
    with tarfile.open(prev, 'w') as t:
        t.add(work / 'personal_lora.gguf', arcname='personal_lora.gguf')
        t.add(work / 'pending_promotion' / 'personal_lora.gguf', arcname='pending_promotion/personal_lora.gguf')
    store._drop_stale_pending(str(work))
    assert not (work / 'pending_promotion').exists()
    out = tmp_path / 'out.pack'
    store._build_pack(str(work), str(prev), str(out), False, False)
    with tarfile.open(out) as t:
        names = t.getnames()
    assert 'personal_lora.gguf' in names and not any(n.startswith('pending_promotion/') for n in names)
    # 入れ替えないと決めた候補も、反映済みの残りと同じように消す対象になる
    (tmp_path / 'r' / 'pending_promotion').mkdir(parents=True)
    (tmp_path / 'r' / 'pending_promotion' / 'personal_lora.gguf').write_bytes(b'NO')
    assert store._stale_pending(str(tmp_path / 'r'), [store._sha(str(tmp_path / 'r' / 'pending_promotion' / 'personal_lora.gguf'))])
    assert not store._stale_pending(str(tmp_path / 'r'), [])
    # 本番と違う候補（本物の承認待ち）は消さない
    work2 = tmp_path / 'w2'
    (work2 / 'pending_promotion').mkdir(parents=True)
    (work2 / 'personal_lora.gguf').write_bytes(b'PROD')
    (work2 / 'pending_promotion' / 'personal_lora.gguf').write_bytes(b'NEWC')
    os.makedirs(store._side(str(work2)), exist_ok=True)
    store._drop_stale_pending(str(work2))
    assert (work2 / 'pending_promotion' / 'personal_lora.gguf').exists()
