"""机上検証（CPUだけで動く）: 統計関数・ルール定義・ステージ間の受け渡しを確認する。"""
import json
import math
import os
import re
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
sys.path.insert(0, os.path.join(ROOT, 'runner'))
import hashlib  # noqa: E402
import importlib  # noqa: E402

import pytest  # noqa: E402

import reboot_v1_pipeline as P  # noqa: E402  (トップレベルは定数と関数定義のみ。torch 不要)
import store  # noqa: E402

VERSIONS = ['v1', 'v2']


def _rules(ver):
    return json.load(open(os.path.join(ROOT, 'pipeline', f'reboot_{ver}_rules.json'), encoding='utf-8'))


RULES = _rules('v1')


@pytest.mark.parametrize('ver', VERSIONS)
def test_pipeline_api_is_what_run_stage_calls(ver):
    """run_stage.py が呼ぶ関数と引数が、その版のパイプラインにそろっているか。"""
    import inspect
    M = importlib.import_module(f'reboot_{ver}_pipeline')
    need = {'check_environment': {'work_dir', 'extract_dir'},
            'prepare_reboot_v1_data': {'work_dir', 'extract_dir', 'out_dir'},
            'train_reboot_v1': {'work_dir', 'out_dir'},
            'run_smart_loop_and_triage': {'work_dir', 'out_dir'},
            'run_blind_statistical_gate_2000': {'work_dir', 'out_dir'},
            '_translate_batched_safe': set(), '_load_rules_cfg': set()}
    for fn, args in need.items():
        assert hasattr(M, fn), f'{ver}: {fn} がない'
        assert args <= set(inspect.signature(getattr(M, fn)).parameters), f'{ver}: {fn} の引数'
    assert M._load_rules_cfg(os.path.join(ROOT, 'pipeline'))['pipeline']['output_adapter_name'] == \
        _rules(ver)['pipeline']['output_adapter_name']


@pytest.mark.parametrize('ver', VERSIONS)
def test_mcnemar_exact_matches_binomial(ver):
    P = importlib.import_module(f'reboot_{ver}_pipeline')
    r = P._mcnemar_exact_test(10, 25)
    n, k = 35, 10
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    assert abs(r['p_exact'] - round(min(1.0, 2 * tail), 6)) < 1e-9
    assert r['net_gain'] == 15
    assert P._mcnemar_exact_test(0, 0)['p_exact'] == 1.0
    assert P._mcnemar_exact_test(7, 7)['p_exact'] == 1.0


def test_wilson_ci_bounds():
    p, lo, hi = P._wilson_ci(50, 100)
    assert p == 0.5 and 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert P._wilson_ci(0, 0) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('ver', VERSIONS)
def test_rules_regexes_compile(ver):
    RULES = _rules(ver)
    bad = []

    def walk(o, path=''):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ('gen_regex', 'gen_regex_ci') and isinstance(v, str):
                    try:
                        re.compile(v)
                    except re.error as e:
                        bad.append(f'{path}.{k}: {e}')
                walk(v, f'{path}.{k}')
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f'{path}[{i}]')
    walk(RULES)
    assert not bad, bad


@pytest.mark.parametrize('ver', VERSIONS)
def test_pipeline_files_are_synced(ver):
    """rules.json が参照するファイルが 保管場所の pull/push 対象から漏れていないか。"""
    RULES = _rules(ver)
    pipe, prep = RULES['pipeline'], RULES['data_prep']
    reads = [pipe['eval_benchmark_file'], pipe['stat_eval_benchmark_file'], pipe['fix_bank_file'],
             pipe['cpo_pairs_file'], pipe['progress_file'], pipe['scoreboard_file'],
             pipe['latest_gguf_name'], pipe['stage_gguf_name'], pipe['backup_gguf_name']]
    reads += pipe['fix_bank_files'] + prep['priority_datasets_ordered']
    reads += [pipe[k] for k in ('external_flores_gz',) if k in pipe]
    if ver != 'v1':
        reads.append(f'reboot_{ver}_rules.json')
        assert store._match(reads[-1], store.KEEP_PATTERNS)
        reads.pop()
    reads += [f'{a}/adapter_config.json' for a in pipe['baseline_adapter_candidates'] + [pipe['output_adapter_name']]]
    missing = [f for f in reads if not store._match(f, store.PULL_PATTERNS)]
    assert not missing, f'pull 対象外: {missing}'
    writes = [pipe['progress_file'], pipe['loop_report_file'], pipe['eval_report_file'], pipe['scoreboard_file'],
              pipe['stat_eval_report_json'], pipe['stat_eval_report_md'], pipe['stage_gguf_name'],
              f"{pipe['output_adapter_name']}/adapter_model.safetensors"]
    missing = [f for f in writes if not store._match(f, store.PUSH_PATTERNS)]
    assert not missing, f'push 対象外: {missing}'


def test_promotion_files_are_guarded():
    assert store._match('personal_lora.gguf', store.PROMOTION_PATTERNS)
    assert store._match('adapter_production_current/adapter_model.safetensors', store.PROMOTION_PATTERNS)
    assert not store._match('personal_lora_reboot_v1.gguf', store.PROMOTION_PATTERNS)


def _fake_kaggle(tmp_path, monkeypatch):
    """Kaggle を偽物に差し替える: datasets version/create で store.pack を保存し、download で返す。"""
    import shutil as _sh
    remote = tmp_path / 'remote'
    remote.mkdir()
    versions = []

    def fake(*args):
        if args[:2] in (('datasets', 'version'), ('datasets', 'create')):
            src = args[args.index('-p') + 1]
            _sh.copy2(os.path.join(src, store.PACK), remote / store.PACK)
            versions.append(args[args.index('-m') + 1] if '-m' in args else 'create')
        elif args[:2] == ('datasets', 'download'):
            dst = args[args.index('-p') + 1]
            _sh.copy2(remote / store.PACK, os.path.join(dst, store.PACK))
        return ''
    monkeypatch.setattr(store, '_kaggle', fake)
    monkeypatch.setenv('KAGGLE_USERNAME', 'me')
    return remote, versions


def _members(pack):
    import tarfile
    with tarfile.open(pack) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def test_store_roundtrip_keeps_mtimes_and_guards_production(tmp_path, monkeypatch):
    remote, versions = _fake_kaggle(tmp_path, monkeypatch)
    src = tmp_path / 'drive'
    (src / 'adapter_reboot_v1').mkdir(parents=True)
    (src / 'OLD_DELETE_x.py').write_text('old')
    a = src / 'adapter_reboot_v1' / 'adapter_model.safetensors'
    g = src / 'personal_lora_reboot_v1.gguf'
    prod = src / 'personal_lora.gguf'
    for f, t in ((a, 1_000_000), (g, 1_000_100), (prod, 1_000_200)):
        f.write_bytes(b'v1')
        os.utime(f, (t, t))
    store.create_from_folder(str(src))
    assert 'OLD_DELETE_x.py' not in _members(remote / store.PACK)

    w = tmp_path / 'w' / 'work'
    store.pull(str(w))
    assert int(os.path.getmtime(w / 'adapter_reboot_v1' / 'adapter_model.safetensors')) == 1_000_000
    assert os.path.getmtime(w / 'personal_lora_reboot_v1.gguf') >= os.path.getmtime(w / 'adapter_reboot_v1' / 'adapter_model.safetensors')

    # ゲートが本番を書き換えた想定 → allow_promote=False なら本番は前のまま、pending に候補
    (w / 'personal_lora.gguf').write_bytes(b'v2')
    (w / 'adapter_reboot_v1' / 'adapter_model.safetensors').write_bytes(b'v2')
    store.push(str(w), 'gate', allow_promote=False, pending=True)
    m = _members(remote / store.PACK)
    assert m['personal_lora.gguf'] == b'v1'
    assert m['pending_promotion/personal_lora.gguf'] == b'v2'
    assert m['adapter_reboot_v1/adapter_model.safetensors'] == b'v2'

    # 次の候補も合格したら、前の候補と入れ替わる（同じ名前を 2 つ入れない）
    store.pull(str(tmp_path / 'w1' / 'work'))
    (tmp_path / 'w1' / 'work' / 'personal_lora.gguf').write_bytes(b'v2b')
    store.push(str(tmp_path / 'w1' / 'work'), 'gate again', allow_promote=False, pending=True)
    with tarfile.open(remote / store.PACK) as t:
        names = t.getnames()
    assert len(names) == len(set(names)) and _members(remote / store.PACK)['pending_promotion/personal_lora.gguf'] == b'v2b'

    # 承認されたファイルと違えば、反映しない
    with pytest.raises(RuntimeError, match='承認されていない候補'):
        store.promote(str(tmp_path / 'w3' / 'work'), 'promote', approved='0' * 64)
    assert _members(remote / store.PACK)['personal_lora.gguf'] == b'v1'

    # 承認 → 本番に反映、pending は消える
    store.promote(str(tmp_path / 'w2' / 'work'), 'promote', approved=hashlib.sha256(b'v2b').hexdigest())
    m = _members(remote / store.PACK)
    assert m['personal_lora.gguf'] == b'v2b'
    assert not any(k.startswith('pending_promotion/') for k in m)
    assert versions == ['create', 'gate', 'gate again', 'promote']


def test_kaggle_entry_and_collect(tmp_path, monkeypatch):
    """Kaggle 用ノートブックが生成でき、結果の回収で magi-store に保存できる（Kaggle は偽物）。"""
    import tarfile
    import kaggle_gpu
    remote, versions = _fake_kaggle(tmp_path, monkeypatch)
    src = tmp_path / 'drive'
    src.mkdir()
    (src / 'personal_lora.gguf').write_bytes(b'prod')
    store.create_from_folder(str(src))

    kd = tmp_path / 'k'
    kaggle_gpu.kernel(str(kd), 'train,loop', 'abc1234')
    compile((kd / 'entry.py').read_text(), 'entry.py', 'exec')
    meta = json.loads((kd / 'kernel-metadata.json').read_text())
    assert meta['enable_gpu'] and meta['is_private'] and meta['dataset_sources'] == ['me/magi-store']

    out = tmp_path / 'out'
    (out / 'r' / 'adapter_reboot_v1').mkdir(parents=True)
    (out / 'r' / 'adapter_reboot_v1' / 'adapter_model.safetensors').write_bytes(b'w')
    (out / 'r' / 'personal_lora.gguf').write_bytes(b'new')
    with tarfile.open(out / 'result.tar', 'w') as t:
        for rel, p in store._walk(str(out / 'r')):
            t.add(p, arcname=rel)
    (out / 'result.json').write_text(json.dumps({'done': ['gate'], 'promoted': True, 'returncode': 0}))
    assert kaggle_gpu.collect(str(out), str(tmp_path / 'w' / 'work'), allow_promote=False) == 0
    m = _members(remote / store.PACK)
    assert m['adapter_reboot_v1/adapter_model.safetensors'] == b'w'
    assert m['personal_lora.gguf'] == b'prod'                 # 本番は直接書き換えない
    assert m['pending_promotion/personal_lora.gguf'] == b'new'  # 承認待ちに置く


def test_kaggle_collect_resume_and_stall(tmp_path, monkeypatch):
    """止まる前提の回収: 失敗でも途中のチェックポイントは保存 / 同じ所での打ち切りが2回続いたら自動続行を止める /
    学習が終わったら再開データを消す / 二重回収しない。"""
    import tarfile
    import kaggle_gpu
    remote, versions = _fake_kaggle(tmp_path, monkeypatch)
    src = tmp_path / 'drive'
    src.mkdir()
    (src / 'progress.json').write_text('{}')
    store.create_from_folder(str(src))

    def result(n, res, resume=True, ck=None):
        out = tmp_path / f'out{n}'
        ck = ck or n
        (out / 'r' / 'resume' / 'ckpt_reboot_v1_p1' / f'checkpoint-{ck}').mkdir(parents=True, exist_ok=True)
        (out / 'r' / 'resume' / 'ckpt_reboot_v1_p1' / f'checkpoint-{ck}' / 'trainer_state.json').write_text('{}')
        with tarfile.open(out / 'result.tar', 'w') as t:
            if resume:
                t.add(out / 'r' / 'resume', arcname='resume')
        res.setdefault('nonce', f'run{n}')
        (out / 'result.json').write_text(json.dumps(res))
        return str(out), str(tmp_path / f'w{n}' / 'work')

    # 1) 例外で失敗。でもチェックポイントは保存される
    r1 = {'stages': 'train', 'done': [], 'returncode': 1, 'reason': 'ok'}
    assert kaggle_gpu.collect(*result(1, r1), False) == 5  # 1回目の異常終了は自動でやり直す
    assert kaggle_gpu.next_stages(r1, 5) == 'train'
    m = _members(remote / store.PACK)
    assert 'resume/ckpt_reboot_v1_p1/checkpoint-1/trainer_state.json' in m
    # 2) 固まって打ち切り → 一時停止。古いチェックポイントは置き換え
    r2 = {'stages': 'train', 'done': [], 'paused': 'train', 'reason': 'freeze', 'returncode': -15}
    assert kaggle_gpu.collect(*result(2, r2), False) == 3
    m = _members(remote / store.PACK)
    assert 'resume/ckpt_reboot_v1_p1/checkpoint-2/trainer_state.json' in m
    assert not any(k.startswith('resume/ckpt_reboot_v1_p1/checkpoint-1') for k in m)
    assert kaggle_gpu.next_stages(r2, 3) == 'train'
    # 同じ実行をもう一度回収しても何も変えない
    n = len(versions)
    assert kaggle_gpu.collect(*result(2, dict(r2)), False) == 3 and len(versions) == n
    # 3) 前進なし（同じ checkpoint）で固まりが2回続いたら自動続行しない(4)。前進していれば続ける
    assert kaggle_gpu.collect(*result(3, dict(r2, nonce='run3'), ck=2), False) == 3
    assert kaggle_gpu.collect(*result(5, dict(r2, nonce='run5'), ck=2), False) == 4
    # 4) 学習が最後まで終わった → 再開データは消える、次は loop
    r4 = {'stages': 'train', 'done': ['train'], 'returncode': 0, 'reason': 'ok'}
    assert kaggle_gpu.collect(*result(4, r4, resume=False), False) == 0
    m = _members(remote / store.PACK)
    assert not any(k.startswith('resume/') for k in m) and 'magi_flags/stall_streak' in m
    assert kaggle_gpu.next_stages(r4, 0) == 'loop'


def test_sync_from_drive(tmp_path, monkeypatch):
    """Drive の元データの変更を magi-store に取り込む（確認のみ → 取り込み）。build/ と resume/ は消える。"""
    remote, versions = _fake_kaggle(tmp_path, monkeypatch)
    src = tmp_path / 'drive'
    (src / 'build').mkdir(parents=True)
    (src / 'care_a.jsonl').write_text('old')
    (src / 'care_gone.jsonl').write_text('x')
    (src / 'eval_benchmark_159.json').write_text('[]')
    store.create_from_folder(str(src))
    # 既に build/ と resume/ がある状態を作る
    w0 = tmp_path / 'w0'
    store.pull(str(w0))
    (w0 / 'build').mkdir(exist_ok=True)
    (w0 / 'build' / 'phase1.jsonl').write_text('b')
    (w0 / 'resume').mkdir()
    (w0 / 'resume' / 'DATA_ID').write_text('z')
    store.push(str(w0), 'setup')
    # Drive 側で変更
    (src / 'care_a.jsonl').write_text('new')
    (src / 'care_gone.jsonl').unlink()
    (src / 'care_b.jsonl').write_text('b')
    (src / 'OLD_DELETE_care_a.jsonl').write_text('old')
    (src / 'OLD_DELETE_reboot_v2_care_core_x.jsonl').write_text('old')
    (src / 'reboot_v2_care_core.jsonl').write_text('v2')
    (src / 'reboot_v2_legacy_cleaned.jsonl.gz').write_bytes(b'gz')
    (src / 'adapter_production_current').mkdir()
    (src / 'adapter_production_current' / 'adapter_config.json').write_text('{}')
    (src / 'personal_lora.gguf').write_bytes(b'prod')  # 本番 GGUF は取り込まない
    (src / 'adapter_other').mkdir()
    (src / 'adapter_other' / 'x.json').write_text('{}')
    n = len(versions)
    d = store.sync_from_folder(str(src), apply=False, work=str(tmp_path / 's1'))
    assert d == {'changed': ['care_a.jsonl'],
                 'added': ['adapter_production_current/adapter_config.json', 'care_b.jsonl',
                           'reboot_v2_care_core.jsonl', 'reboot_v2_legacy_cleaned.jsonl.gz'],
                 'removed': ['care_gone.jsonl']}
    assert len(versions) == n  # 確認のみでは何も変えない
    store.sync_from_folder(str(src), apply=True, work=str(tmp_path / 's2'))
    m = _members(remote / store.PACK)
    assert m['care_a.jsonl'] == b'new' and m['care_b.jsonl'] == b'b' and 'care_gone.jsonl' not in m
    assert not any(k.startswith(('build/', 'resume/', 'OLD_DELETE')) for k in m)
    assert m['eval_benchmark_159.json'] == b'[]'
    # Drive の現行本番アダプター（ゲートの比較相手）は写すが、本番 GGUF は触らない
    assert m['adapter_production_current/adapter_config.json'] == b'{}'
    assert m['reboot_v2_care_core.jsonl'] == b'v2' and m['reboot_v2_legacy_cleaned.jsonl.gz'] == b'gz'
    assert 'personal_lora.gguf' not in m and not any(k.startswith('adapter_other') for k in m)


def test_wait_sync(tmp_path, monkeypatch):
    """Drive 取り込み待ち: --since より後の更新で、必要なファイルが入った版が来たら終わる。"""
    import wait_sync
    remote, versions = _fake_kaggle(tmp_path, monkeypatch)
    src = tmp_path / 'drive'
    src.mkdir()
    (src / 'eval_benchmark_159.json').write_text('[]')
    store.create_from_folder(str(src))
    times = iter(['2026-12-17 21:00:00', '2026-12-17 21:50:00.123', '2026-12-17 21:50:00.123', '2026-12-17 22:05:00'])
    added = {'n': 0}
    orig = store._kaggle

    def fake(*args):
        if args[:2] == ('datasets', 'list'):
            t = next(times)
            if t.startswith('2026-12-17 22:05'):  # 2回目の更新で v2 データが入る
                (src / 'reboot_v2_care_core.jsonl').write_text('v2')
                store.sync_from_folder(str(src), apply=True, work=str(tmp_path / f"s{added['n']}"))
                added['n'] += 1
            return f'ref,title,size,lastUpdated\nme/magi-store,magi-store,1,{t}\n'
        return orig(*args)
    monkeypatch.setattr(store, '_kaggle', fake)
    monkeypatch.setattr(wait_sync.time, 'sleep', lambda s: None)
    monkeypatch.setattr(sys, 'argv', ['w', '--since', '2026-12-17T21:40:00Z', '--need', 'reboot_v2_care_core.jsonl',
                                      '--max-min', '1'])
    assert wait_sync.main() == 0
    assert added['n'] == 1


def test_flores_find_and_load(tmp_path, monkeypatch):
    """FLORES-200: 作業フォルダに無くても下の階層から見つけ、列名の違いを吸収して方向別に読む。"""
    import gzip
    M = importlib.import_module('reboot_v2_pipeline')
    monkeypatch.setattr(M, 'DEFAULT_EXTRACT_DIR', str(tmp_path / 'none'))
    work = tmp_path / 'work'
    (work / 'sub').mkdir(parents=True)
    name = 'external_bench_flores200_devtest_4dir.jsonl.gz'
    p, searched = M._find_flores_file(str(work), str(tmp_path / 'out'), name)
    assert p is None and str(work) in searched
    rows = [{'direction': 'ja->ne', 'source': 'a', 'target': 'b'},
            {'src_lang': 'vi', 'tgt_lang': 'ja', 'src': 'c', 'ref': 'd'},
            {'direction': 'ja->vi', 'source': '', 'target': 'x'},  # 空は捨てる
            {'direction': 'ja->ne', 'input': 'e', 'output': 'f'},
            # 実ファイル（FLORES/NTREX）の形式: src_lang/tgt_lang + reference。旧コードはこれを0件と数えていた
            {'id': 'x', 'dataset': 'flores200', 'split': 'devtest', 'src_lang': 'ne', 'tgt_lang': 'ja',
             'source': 'g', 'reference': 'h'}]
    with gzip.open(work / 'sub' / name, 'wt', encoding='utf-8') as f:
        f.write('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\nnot json\n')
    p, _ = M._find_flores_file(str(work), str(tmp_path / 'out'), name)
    assert p == str(work / 'sub' / name)
    items, counts, keys = M._load_flores_items(p, ['ja->ne', 'ne->ja', 'ja->vi', 'vi->ja'], per_dir=1)
    assert counts == {'ja->ne': 1, 'ne->ja': 1, 'ja->vi': 0, 'vi->ja': 1}
    assert {'sl': 'ne', 'tl': 'ja', 'src': 'g', 'ref': 'h'} in items
    assert items[0] == {'sl': 'ja', 'tl': 'ne', 'src': 'a', 'ref': 'b'} and items[-1]['ref'] == 'd'
    # 作業フォルダ直下にあればそちらを優先
    import shutil
    shutil.copy2(p, work / name)
    assert M._find_flores_file(str(work), '', name)[0] == str(work / name)
    # キャッシュの鍵: 重みが変われば変わる
    (work / 'adp').mkdir()
    (work / 'adp' / 'adapter_model.safetensors').write_bytes(b'1')
    s1 = M._adapter_sig(str(work), 'adp')
    (work / 'adp' / 'adapter_model.safetensors').write_bytes(b'2')
    assert s1 != M._adapter_sig(str(work), 'adp') and M._adapter_sig(str(work), 'nope') == 'nofile'
    M._write_json_safe(str(work / 'c.json'), {'k': {'overall': 1.0}})
    assert M._read_json_safe(str(work / 'c.json')) == {'k': {'overall': 1.0}}
    assert M._read_json_safe(str(work / 'missing.json')) == {}


def test_flores_stage_wiring():
    """flores ステージ: v2 に関数があり、結果ファイルが持ち帰り対象で、自動続行の連鎖には入らない。"""
    import inspect
    import kaggle_gpu
    M = importlib.import_module('reboot_v2_pipeline')
    assert {'work_dir', 'out_dir'} <= set(inspect.signature(M.run_flores_only).parameters)
    for f in ('flores_eval_reboot_v2.json', 'flores_eval_reboot_v2.md', 'flores_cache.json'):
        assert store._match(f, store.PUSH_PATTERNS)
    assert kaggle_gpu.next_stages({'stages': ['flores'], 'done': ['flores']}, 0) == ''
    src = open(os.path.join(ROOT, 'runner', 'run_stage.py'), encoding='utf-8').read()
    assert "'flores'" in src and 'run_flores_only' in src


def test_plamo_kv_cache_fix():
    """transformers 5.2x は KV キャッシュを `cache=` で渡す。PLaMo-3 は past_key_values しか読まないため付け替える。"""
    P2 = importlib.import_module('reboot_v2_pipeline')
    seen = {}

    def prep(self, input_ids, past_key_values=None, attention_mask=None, **kw):
        seen['pkv'] = past_key_values
        return {}
    Fake = type('Plamo3ForCausalLM', (), {'prepare_inputs_for_generation': prep, '__module__': 'transformers_modules.plamo3'})
    P2._fix_plamo_kv_class(Fake)
    P2._fix_plamo_kv_class(Fake)  # 二重適用しない
    import inspect
    assert 'attention_mask' in inspect.signature(Fake.prepare_inputs_for_generation).parameters
    Fake().prepare_inputs_for_generation([1], cache='C', attention_mask=None)
    assert seen['pkv'] == 'C'
    Fake().prepare_inputs_for_generation([1], past_key_values='K')
    assert seen['pkv'] == 'K'
    Other = type('LlamaForCausalLM', (), {'prepare_inputs_for_generation': prep, '__module__': 'transformers.models.llama'})
    P2._fix_plamo_kv_class(Other)
    assert Other.prepare_inputs_for_generation is prep  # PLaMo 以外は触らない


def test_gate_generation_cache_wiring():
    """ゲートの訳キャッシュ: 鍵に重み・問題・設定・精度を含め、magi-store で次回へ引き継ぐ。"""
    src = open(os.path.join(ROOT, 'pipeline', 'reboot_v2_pipeline.py'), encoding='utf-8').read()
    assert "f'{adapter_name}|{sig}|{_prompts_sig}|{max_new_toks}|{MODEL_ID}|{eval_dtype}'" in src
    assert 'gen_cache/*' in store.PULL_PATTERNS and 'gen_cache/*' in store.PUSH_PATTERNS
