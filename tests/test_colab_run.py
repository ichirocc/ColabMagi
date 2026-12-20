"""Colab と Kaggle の共存: 札（期限つき）・途中で切れたときの続き・次のラウンドの規則。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import colab_lock as L  # noqa: E402
import colab_run as C  # noqa: E402
import reboot_v2_pipeline as P  # noqa: E402


def test_lock_is_held_only_until_expiry():
    lk = L.make('colab-1', 'cpo,loop,gate', now=1000.0, ttl_s=100)
    assert L.is_held(lk, now=1050.0)
    assert not L.is_held(lk, now=1101.0)           # Colab が突然切れても期限で無効になる
    assert not L.is_held(L.make('colab-1', '', now=1000.0, held=False), now=1001.0)
    assert not L.is_held(None) and not L.is_held({})


def test_resume_queue_continues_same_request_only(tmp_path):
    now = 1_000_000.0
    m = {'requested': 'cpo,loop,gate', 'rest': ['loop', 'gate'], 'ts': now - 3600}
    assert C.resume_queue('cpo,loop,gate', {}, now) == ['cpo', 'loop', 'gate']
    assert C.resume_queue('cpo,loop,gate', m, now) == ['loop', 'gate']
    assert C.resume_queue('gate', m, now) == ['gate']
    assert C.resume_queue('cpo,loop,gate', dict(m, rest=[]), now) == ['cpo', 'loop', 'gate']
    assert C.resume_queue('cpo,loop,gate', dict(m, ts=now - 25 * 3600), now) == ['cpo', 'loop', 'gate']  # 古い印では再開しない
    assert C.resume_queue('cpo,loop,gate', {'requested': 'cpo,loop,gate', 'rest': ['gate']}, now) == ['cpo', 'loop', 'gate']
    C.write_mark(str(tmp_path), {'requested': 'gate', 'rest': []})
    assert C.read_mark(str(tmp_path))['requested'] == 'gate' and C.read_mark(str(tmp_path / 'none')) == {}


def test_next_round_follows_actions_rule():
    assert C.next_stages(['gate'], {'done': ['gate'], 'next_round': True}, 0) == 'cpo,loop,gate'
    assert C.next_stages(['gate'], {'done': ['gate'], 'next_round': False}, 0) == ''
    assert C.next_stages(['gate'], {'done': ['gate'], 'next_round': True}, 1) == ''


def test_unmeasured_semantic_blocks_only_when_required(monkeypatch):
    gate = {'semantic': {}}
    res = {'comet': None, 'judge': None, 'errors': ['x']}
    monkeypatch.delenv('MAGI_SEMANTIC_REQUIRED', raising=False)
    assert P._semantic_guards(res, gate)['ok']                 # Kaggle: 未測定は止めない（従来どおり）
    monkeypatch.setenv('MAGI_SEMANTIC_REQUIRED', '1')
    assert not P._semantic_guards(res, gate)['ok']             # Colab: 未測定なら合格にしない


def test_translate_restores_padding_side_on_error():
    import pytest
    pytest.importorskip("torch")
    class Tok:
        padding_side = 'right'
        seen = []

        def __call__(self, *a, **k):
            self.seen.append(self.padding_side)
            raise RuntimeError('CUDA out of memory')

    class Model:
        device = 'cpu'
        config = type('C', (), {})()

        def eval(self):
            return self

    tok = Tok()
    try:
        P._translate_batched_safe(Model(), tok, ['x'], [0], init_bs=1)
    except RuntimeError:
        pass
    assert tok.seen == ['left'] and tok.padding_side == 'right'


def test_pull_waits_until_new_version_is_ready(monkeypatch):
    import store as S
    seq = iter(['pending', 'Pending', 'ready'])
    calls = []
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    monkeypatch.setattr(S, '_kaggle', lambda *a: (calls.append(a), next(seq))[1])
    assert S.wait_ready(sleep=lambda s: None) is True and len(calls) == 3

    def boom(*a):
        raise RuntimeError('x')
    monkeypatch.setattr(S, '_kaggle', boom)
    assert S.wait_ready(sleep=lambda s: None) is False   # 状態が読めないときは止めない
