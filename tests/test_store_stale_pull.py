"""保存の直後に 1 つ前の版が届いても、古い中身で上書きしない（2026-12-21 実測の不具合）。"""
import io
import json
import os
import sys
import tarfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import store  # noqa: E402


def _pack(path, files):
    with tarfile.open(path, 'w') as t:
        for name, text in files.items():
            b = text.encode()
            ti = tarfile.TarInfo(name)
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))


def test_is_stale():
    last = {'gen': 'b', 'ts': 200.0}
    assert store.is_stale({'gen': 'a', 'ts': 100.0}, last)
    assert store.is_stale({}, last)                               # 印の無い古い版
    assert not store.is_stale({'gen': 'b', 'ts': 200.0}, last)    # 自分が最後に保存した版
    assert not store.is_stale({'gen': 'c', 'ts': 300.0}, last)    # 別の場所からの新しい保存
    assert not store.is_stale({'gen': 'a', 'ts': 100.0}, {})      # この場所でまだ保存していない


def test_pull_retries_until_new_version(tmp_path, monkeypatch):
    work = str(tmp_path / 'work')
    old = str(tmp_path / 'old.pack')
    new = str(tmp_path / 'new.pack')
    _pack(old, {'a.txt': 'old', store.GEN_FILE: json.dumps({'gen': 'a', 'ts': 100.0})})
    _pack(new, {'a.txt': 'new', store.GEN_FILE: json.dumps({'gen': 'b', 'ts': 200.0})})
    json.dump({'gen': 'b', 'ts': 200.0}, open(store._last_gen_path(work), 'w'))
    served = [old, old, new]
    monkeypatch.setattr(store, '_download_pack', lambda w: served.pop(0))
    monkeypatch.setattr(store, '_dataset', lambda: 'x/y')
    waits = []
    store.pull(work, sleep=waits.append)
    assert open(os.path.join(work, 'a.txt')).read() == 'new' and len(waits) == 2


def test_pull_stops_instead_of_reverting(tmp_path, monkeypatch):
    work = str(tmp_path / 'work')
    old = str(tmp_path / 'old.pack')
    _pack(old, {'a.txt': 'old'})
    json.dump({'gen': 'b', 'ts': 200.0}, open(store._last_gen_path(work), 'w'))
    monkeypatch.setattr(store, '_download_pack', lambda w: old)
    monkeypatch.setattr(store, 'GEN_WAIT_S', -1)
    with pytest.raises(RuntimeError):
        store.pull(work, sleep=lambda s: None)
    assert not os.path.exists(os.path.join(work, 'a.txt'))
