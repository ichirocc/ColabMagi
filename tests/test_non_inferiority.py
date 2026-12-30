"""非劣性ゲート: 実際の判定値で「有意に悪くない＋どこかで勝つ」だけが通ること。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402

GATE = {'require_p_lt': 0.05, 'max_regression_rate': 0.01}
NI = {'enabled': True, 'max_blind_net_loss': 5}


def _s(delta, lo, hi):
    return {'delta_overall': delta, 'bootstrap': {'overall': {'ci95': [lo, hi]}}}


def test_last_gate_fails_on_flores():  # 2026-12-20 の判定: Blind -4 (p=0.29) / FLORES -0.56 (CI -1.05〜-0.13) / CareRef +0.31
    r = P._non_inferiority_check({'net_gain': -4, 'p_exact': 0.289}, 6 / 1841, GATE, NI, 0, 0,
                                 _s(-0.56, -1.05, -0.13), _s(0.31, -0.86, 1.50))
    assert not r['ok'] and any('FLORES' in b for b in r['bad'])


def test_passes_when_nothing_significantly_worse_and_care_wins():
    r = P._non_inferiority_check({'net_gain': -3, 'p_exact': 0.45}, 5 / 1841, GATE, NI, 0, 0,
                                 _s(-0.20, -0.60, 0.20), _s(0.31, -0.86, 1.50))
    assert r['ok'] and r['wins'] == ['CareRef +0.31']


def test_needs_a_win_and_limits_blind_loss():
    assert not P._non_inferiority_check({'net_gain': 0, 'p_exact': 1.0}, 0.0, GATE, NI, 0, 0,
                                        _s(-0.1, -0.5, 0.3), _s(-0.1, -1, 1))['ok']
    r = P._non_inferiority_check({'net_gain': -6, 'p_exact': 0.06}, 0.004, GATE, NI, 0, 1, None, None)
    assert not r['ok'] and '純減' in r['why']
    assert not P._non_inferiority_check({'net_gain': -9, 'p_exact': 0.01}, 0.005, GATE, NI, 0, 1, None, None)['ok']


def test_merge_extra_general_bench(tmp_path):
    import gzip, json
    def w(name, rows):
        with gzip.open(tmp_path / name, 'wt', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    w('external_bench_ntrex128_4dir.jsonl.gz', [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'文{i}', 'reference': f'r{i}'} for i in range(5)])
    (tmp_path / 'p1.jsonl').write_text(json.dumps({'source': '文3', 'target': 'x'}, ensure_ascii=False) + '\n', encoding='utf-8')
    pipe = {'external_general_extra_files': ['external_bench_ntrex128_4dir.jsonl.gz'], 'train_phase1_jsonl': 'p1.jsonl'}
    base = [{'sl': 'ja', 'tl': 'ne', 'src': '文0', 'ref': 'r0'}]
    out = P._merge_extra_general_bench(base, str(tmp_path), str(tmp_path), pipe, ['ja->ne'], 5000)
    assert [x['src'] for x in out] == ['文0', '文1', '文2', '文4']  # 重複(文0)と学習データの原文(文3)は外す
