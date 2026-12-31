"""崩壊防止の見張り: 候補の多様性・省略率・合成比率の上限・崩壊時の停止。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import reboot_v2_pipeline as P  # noqa: E402
import run_stage as R  # noqa: E402


def _sim(a, b):
    return 100.0 if a == b else 30.0


def test_diversity_stats():
    st = P._diversity_stats([['a', 'b', 'c', 'd'], ['x', 'x', 'x', 'x']], _sim)
    assert st['n'] == 2 and st['distinct'] == round((1.0 + 0.25) / 2, 4)
    assert st['self_chrf'] == round((30.0 + 100.0) / 2, 2)


def test_omission_rate():
    r = P._omission_rate(['短い', 'ちゃんと長さのある訳文です'], ['とても長い正解の訳文です', 'ちゃんと長さのある訳文です'], ['ne->ja', 'ne->ja'])
    assert r['overall'] == 0.5 and r['ne->ja'] == 0.5


def _rep(c, b):
    return {'flores_200_devtest': {'omission': {'candidate': {'overall': c}, 'baseline': {'overall': b}}}}


def test_collapse_signals_stop_rounds():
    rd = {'rounds': 0}
    R._record_collapse_signals(rd, {'diversity': {'distinct': 0.8, 'self_chrf': 60.0}}, _rep(0.02, 0.02))
    assert rd['collapse'] is None
    rd['rounds'] = 1
    R._record_collapse_signals(rd, {'diversity': {'distinct': 0.6, 'self_chrf': 61.0}}, _rep(0.02, 0.02))
    assert '多様性' in rd['collapse']
    cfg = {'distill': {'rounds': {'enabled': True, 'max_rounds': 3}}}
    assert not R._want_next_round(cfg, rd, {'self_cpo_added': 99}, False, {'anchor_dirs': ['ja->ne'], 'reasons': []})
    rd['rounds'] = 2
    R._record_collapse_signals(rd, {'diversity': {'distinct': 0.79, 'self_chrf': 62.0}}, _rep(0.05, 0.02))
    assert '省略' in rd['collapse'] and '多様性' not in rd['collapse']
