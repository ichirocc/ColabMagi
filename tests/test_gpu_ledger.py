"""Kaggle GPU 枠の共有台帳（ASR スレッドと共通の runner/gpu_ledger.py）。翻訳側で使う計算だけを確認する。"""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import gpu_ledger as L  # noqa: E402

UTC = dt.timezone.utc


def test_week_starts_saturday_utc():
    assert L.week_start(dt.datetime(2026, 12, 20, 3, 0, tzinfo=UTC)) == dt.datetime(2026, 12, 19, tzinfo=UTC)
    assert L.week_start(dt.datetime(2026, 12, 19, 0, 0, tzinfo=UTC)) == dt.datetime(2026, 12, 19, tzinfo=UTC)
    assert L.week_start(dt.datetime(2026, 12, 25, 23, 59, tzinfo=UTC)) == dt.datetime(2026, 12, 19, tzinfo=UTC)


def test_translation_over_its_share_cannot_reserve_this_week():
    now = dt.datetime(2026, 12, 20, 4, 0, tzinfo=UTC)  # 日曜（借用不可の曜日）
    doc = {'policy': L.DEFAULT_POLICY, 'entries': [
        {'owner': 'translation', 'hours': 25.0, 'used': 25.0, 'start': '2026-12-19T00:00:00+00:00', 'expires': '2026-12-19T00:00:00+00:00'}]}
    can_t, _ = L.allowance(doc, 'translation', now)
    can_a, _ = L.allowance(doc, 'asr', now)
    assert can_t == 0.0
    assert 2.9 <= can_a <= 3.0  # 30 - 2 - 25


def test_running_reservation_counts_until_released():
    now = dt.datetime(2026, 12, 27, 1, 0, tzinfo=UTC)
    doc = {'policy': L.DEFAULT_POLICY, 'entries': [
        {'owner': 'asr', 'hours': 10.0, 'used': None, 'start': '2026-12-27T00:30:00+00:00', 'expires': '2026-12-27T11:30:00+00:00'}]}
    assert L.usage(doc, now) == {'asr': 10.0}
    assert L._active(doc['entries'][0], now)
    can_t, _ = L.allowance(doc, 'translation', now)
    assert can_t == 12.0


def _fake(monkeypatch, entries):
    doc = {'policy': L.DEFAULT_POLICY, 'entries': entries}
    monkeypatch.setattr(L, '_ensure_branch', lambda: None)
    monkeypatch.setattr(L, 'load', lambda: (doc, 'sha'))
    monkeypatch.setattr(L, 'save', lambda d, s, m: True)
    monkeypatch.setattr(L, 'kaggle_remaining', lambda: None)
    return doc


def test_same_owner_other_kernel_can_reserve_beside_running_one(monkeypatch):
    start = dt.datetime.now(UTC).isoformat()
    exp = (dt.datetime.now(UTC) + dt.timedelta(hours=4)).isoformat()
    run = {'owner': 'asr', 'run': '1', 'kernel': 'u/magi-gpu-share', 'hours': 3.7, 'used': None, 'start': start, 'expires': exp}
    _fake(monkeypatch, [dict(run)])
    assert L.reserve('asr', 3.0, '2', 'u/magi-asr-ne-gpu') == 0
    _fake(monkeypatch, [dict(run)])
    assert L.reserve('asr', 3.0, '3', 'u/magi-gpu-share') == L.EXIT_DUP  # 同じ kernel の二重起動は止める
    _fake(monkeypatch, [dict(run)])
    assert L.reserve('asr', 3.0, '4') == L.EXIT_DUP  # kernel 名の無い予約は従来どおり 1 つまで


def test_release_without_run_closes_only_that_kernel(monkeypatch):
    start = dt.datetime.now(UTC).isoformat()
    exp = (dt.datetime.now(UTC) + dt.timedelta(hours=4)).isoformat()
    doc = _fake(monkeypatch, [
        {'owner': 'asr', 'run': '1', 'kernel': 'u/magi-gpu-share', 'hours': 3.7, 'used': None, 'start': start, 'expires': exp},
        {'owner': 'asr', 'run': '2', 'kernel': 'u/magi-asr-ne-gpu', 'hours': 3.0, 'used': None, 'start': start, 'expires': exp}])
    assert L.release('asr', None, 1.5, 'u/magi-asr-ne-gpu') == 0
    assert [e['used'] for e in doc['entries']] == [None, 1.5]
