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
import hfsync  # noqa: E402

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
    """rules.json が参照するファイルが HF の pull/push 対象から漏れていないか。"""
    pipe, prep = RULES['pipeline'], RULES['data_prep']
    reads = [pipe['eval_benchmark_file'], pipe['stat_eval_benchmark_file'], pipe['fix_bank_file'],
             pipe['cpo_pairs_file'], pipe['progress_file'], pipe['scoreboard_file'],
             pipe['latest_gguf_name'], pipe['stage_gguf_name'], pipe['backup_gguf_name']]
    reads += pipe['fix_bank_files'] + prep['priority_datasets_ordered']
    reads += [f'{a}/adapter_config.json' for a in pipe['baseline_adapter_candidates'] + [pipe['output_adapter_name']]]
    missing = [f for f in reads if not hfsync._match(f, hfsync.PULL_PATTERNS)]
    assert not missing, f'pull 対象外: {missing}'
    writes = [pipe['progress_file'], pipe['loop_report_file'], pipe['eval_report_file'], pipe['scoreboard_file'],
              pipe['stat_eval_report_json'], pipe['stat_eval_report_md'], pipe['stage_gguf_name'],
              f"{pipe['output_adapter_name']}/adapter_model.safetensors"]
    missing = [f for f in writes if not hfsync._match(f, hfsync.PUSH_PATTERNS)]
    assert not missing, f'push 対象外: {missing}'


def test_promotion_files_are_guarded():
    assert hfsync._match('personal_lora.gguf', hfsync.PROMOTION_PATTERNS)
    assert hfsync._match('adapter_production_current/adapter_model.safetensors', hfsync.PROMOTION_PATTERNS)
    assert not hfsync._match('personal_lora_reboot_v1.gguf', hfsync.PROMOTION_PATTERNS)


def test_push_pull_keeps_mtimes(tmp_path, monkeypatch):
    """HF を偽物に差し替え、mtime の記録と復元（GGUF鮮度判定の前提）を確認する。"""
    import types
    store = {}

    class FakeApi:
        def __init__(self, token=None):
            pass

        def upload_folder(self, repo_id, repo_type, folder_path, allow_patterns, ignore_patterns, commit_message, **kw):
            for rel, p in hfsync._walk(folder_path):
                if hfsync._match(rel, allow_patterns) and not hfsync._match(rel, ignore_patterns):
                    store[rel] = open(p, 'rb').read()

    def fake_snapshot(repo_id, repo_type, local_dir, token, allow_patterns, ignore_patterns=()):
        for rel, data in store.items():
            if hfsync._match(rel, allow_patterns):
                os.makedirs(os.path.dirname(os.path.join(local_dir, rel)) or local_dir, exist_ok=True)
                open(os.path.join(local_dir, rel), 'wb').write(data)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(HfApi=FakeApi, snapshot_download=fake_snapshot))
    monkeypatch.setenv('HF_TOKEN', 'x')
    monkeypatch.setenv('HF_REPO', 'me/repo')

    w1 = tmp_path / 'w1'
    (w1 / 'adapter_reboot_v1').mkdir(parents=True)
    a = w1 / 'adapter_reboot_v1' / 'adapter_model.safetensors'
    g = w1 / 'personal_lora_reboot_v1.gguf'
    prod = w1 / 'personal_lora.gguf'
    for f, t in ((a, 1_000_000), (g, 1_000_100), (prod, 1_000_200)):
        f.write_bytes(b'x')
        os.utime(f, (t, t))
    hfsync.push(str(w1), 'test')
    assert 'personal_lora.gguf' not in store  # allow_promote=False では本番を書き戻さない

    w2 = tmp_path / 'w2'
    hfsync.pull(str(w2))
    assert os.path.getmtime(w2 / 'personal_lora_reboot_v1.gguf') >= os.path.getmtime(w2 / 'adapter_reboot_v1' / 'adapter_model.safetensors')
    assert int(os.path.getmtime(w2 / 'adapter_reboot_v1' / 'adapter_model.safetensors')) == 1_000_000


def test_kaggle_entry_and_collect(tmp_path, monkeypatch):
    """Kaggle 用ノートブックが生成でき、結果の回収で HF に書き戻せる（HF は偽物）。"""
    import tarfile
    import types
    import kaggle_gpu
    store = {}

    class FakeApi:
        def __init__(self, token=None):
            pass

        def upload_folder(self, repo_id, repo_type, folder_path, allow_patterns, ignore_patterns, commit_message, path_in_repo='', **kw):
            for rel, p in hfsync._walk(folder_path):
                if hfsync._match(rel, allow_patterns) and not hfsync._match(rel, ignore_patterns):
                    store[(path_in_repo + '/' if path_in_repo else '') + rel] = open(p, 'rb').read()

    def fake_snapshot(repo_id, repo_type, local_dir, token, allow_patterns, ignore_patterns=()):
        os.makedirs(local_dir, exist_ok=True)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(HfApi=FakeApi, snapshot_download=fake_snapshot))
    monkeypatch.setenv('HF_TOKEN', 'x')
    monkeypatch.setenv('HF_REPO', 'me/repo')
    monkeypatch.setenv('KAGGLE_USERNAME', 'me')

    kd = tmp_path / 'k'
    kaggle_gpu.kernel(str(kd), 'train,loop')
    compile((kd / 'entry.py').read_text(), 'entry.py', 'exec')
    meta = json.loads((kd / 'kernel-metadata.json').read_text())
    assert meta['enable_gpu'] and meta['is_private'] and meta['dataset_sources'] == ['me/magi-work']

    out = tmp_path / 'out'
    out.mkdir()
    src = tmp_path / 'src'
    (src / 'adapter_reboot_v1').mkdir(parents=True)
    (src / 'adapter_reboot_v1' / 'adapter_model.safetensors').write_bytes(b'w')
    (src / 'personal_lora.gguf').write_bytes(b'prod')
    with tarfile.open(out / 'result.tar', 'w') as t:
        for rel, p in hfsync._walk(str(src)):
            t.add(p, arcname=rel)
    (out / 'result.json').write_text(json.dumps({'done': ['gate'], 'promoted': True, 'returncode': 0}))
    assert kaggle_gpu.collect(str(out), str(tmp_path / 'work'), allow_promote=False) == 0
    assert 'adapter_reboot_v1/adapter_model.safetensors' in store
    assert 'personal_lora.gguf' not in store                    # 本番は直接書き換えない
    assert 'pending_promotion/personal_lora.gguf' in store      # 承認待ちに置く
