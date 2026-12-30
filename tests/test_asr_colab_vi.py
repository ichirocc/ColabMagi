"""ベトナム語の追加学習を Colab で動かす asr/colab_vi.py。本物の Colab・Kaggle には触れない（学習プログラムは、結果だけを書く作り物）。"""
import json
import os

import pytest

from asr import colab_asr as ca, colab_vi as cv, vi_train as vt

FAKE = '''import json, os, time
OUT, more = '/kaggle/working', __MORE__
assert '__SHA__' == 'abcdef1234' and more[0] == '--until' and 1.3 < (float(more[1]) - time.time()) / 3600 < 1.5
if OK:
    open(OUT + '/new.pt', 'w').close()
    json.dump({'bad': []}, open(OUT + '/result.json', 'w'))
else:
    raise SystemExit(1)
'''


@pytest.fixture
def go(tmp_path, monkeypatch):
    locks, sent = [], []
    monkeypatch.setattr(cv, 'ROOT', str(tmp_path / 'io'))
    monkeypatch.setattr(cv, 'OUT', str(tmp_path / 'io/working'))
    for k in ('LOG', 'SAVED'):
        monkeypatch.setattr(ca, k, str(tmp_path / k))
    monkeypatch.setattr(ca, 'gpu_name', lambda: 'T4')
    monkeypatch.setattr(ca, 'lock_exists', lambda slug: False)
    monkeypatch.setattr(ca, 'write_lock', lambda held, note='', log_path='', slug=ca.LOCK_SLUG: locks.append((slug, held)) or True)
    monkeypatch.setattr(cv.ka, '_user', lambda: 'u')
    monkeypatch.setattr(cv, 'inputs', lambda: dict(os.environ))      # YODAS と v2 を Kaggle から取る所は、ここでは動かさない

    def kaggle(*a, **k):
        sent.append((a[1], sorted(os.listdir(a[a.index('-p') + 1])), '--public' in a))
        return 0, ''
    monkeypatch.setattr(cv.ka, '_kaggle', kaggle)

    def run(ok=True, holder=''):
        monkeypatch.setattr(vt, 'ENTRY', FAKE.replace('OK', str(ok)))
        monkeypatch.setattr(ca, 'read_lock', lambda slug: ({'held': bool(holder), 'holder': holder, 'until': 9e12}, ''))
        return cv.run(2, 'abcdef1234'), locks, sent, os.path.exists(ca.SAVED)
    return run


def test_learns_and_saves_privately_and_never_blocks_the_nepali_training(go):
    rc, locks, sent, saved = go()
    assert rc == 0 and saved and sent == [('create', ['dataset-metadata.json', 'new.pt', 'result.json'], False)]
    assert locks[0] == (ca.SHARED_SLUG, True) and locks[-1] == (ca.SHARED_SLUG, False) and (ca.LOCK_SLUG, True) not in locks


def test_does_not_save_or_start_when_it_should_not(go):
    rc, locks, sent, saved = go(ok=False)
    assert rc == 1 and not sent and not saved and locks[-1] == (ca.SHARED_SLUG, False)
    locks.clear()
    assert go(holder='colab-1')[0] == ca.BUSY_RC and not locks
