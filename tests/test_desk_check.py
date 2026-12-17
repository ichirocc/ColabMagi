"""机上検証（CPUだけで動く）: 統計関数・ルール定義・ステージ間の受け渡しを確認する。"""
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
sys.path.insert(0, os.path.join(ROOT, 'runner'))
import reboot_v1_pipeline as P  # noqa: E402  (トップレベルは定数と関数定義のみ。torch 不要)
import store  # noqa: E402

RULES = json.load(open(os.path.join(ROOT, 'pipeline', 'reboot_v1_rules.json'), encoding='utf-8'))


def test_mcnemar_exact_matches_binomial():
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


def test_rules_regexes_compile():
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


def test_pipeline_files_are_synced():
    """rules.json が参照するファイルが 保管場所の pull/push 対象から漏れていないか。"""
    pipe, prep = RULES['pipeline'], RULES['data_prep']
    reads = [pipe['eval_benchmark_file'], pipe['stat_eval_benchmark_file'], pipe['fix_bank_file'],
             pipe['cpo_pairs_file'], pipe['progress_file'], pipe['scoreboard_file'],
             pipe['latest_gguf_name'], pipe['stage_gguf_name'], pipe['backup_gguf_name']]
    reads += pipe['fix_bank_files'] + prep['priority_datasets_ordered']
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

    # 承認 → 本番に反映、pending は消える
    store.promote(str(tmp_path / 'w2' / 'work'), 'promote')
    m = _members(remote / store.PACK)
    assert m['personal_lora.gguf'] == b'v2'
    assert not any(k.startswith('pending_promotion/') for k in m)
    assert versions == ['create', 'gate', 'promote']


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
