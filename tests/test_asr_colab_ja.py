"""日本語の写しの学習を Colab で動かす asr/colab_ja.py。本物の Colab・Kaggle には触れない（学習プログラムは、結果だけを書く作り物）。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from asr import colab_asr as ca, colab_ja as cj, ja_train as jt  # noqa: E402

FAKE = '''import json, os
OUT = '/kaggle/working'
assert os.path.exists('/kaggle/input/magi-asr-ja-data/prep_report.json') and 0 < __HOURS__ < 2
os.makedirs(OUT + '/ck', exist_ok=True)
for f in ('best.ckpt', 'last.ckpt', 'train_state.json'):
    open(OUT + '/ck/' + f, 'w').close()
json.dump({'sha': __SHA__, 'ok': OK, 'error': 'x', 'train': {'state': 'STATE'}}, open(OUT + '/result.json', 'w'))
'''


@pytest.fixture
def go(tmp_path, monkeypatch):
    locks, sent = [], []
    root = str(tmp_path / 'io')
    for k, v in {'ROOT': root, 'DATA': f'{root}/input/{jt.DATA_SLUG}', 'OUT': f'{root}/working'}.items():
        monkeypatch.setattr(cj, k, v)
    for k in ('LOG', 'SAVED'):
        monkeypatch.setattr(ca, k, str(tmp_path / k))
    monkeypatch.setattr(ca, 'gpu_name', lambda: 'T4')
    monkeypatch.setattr(ca, 'lock_exists', lambda slug: False)
    monkeypatch.setattr(ca, 'write_lock', lambda held, note='', log_path='', slug=ca.LOCK_SLUG: locks.append((slug, held)) or True)
    monkeypatch.setattr(cj.ka, '_user', lambda: 'u')

    def fetch(slug, dst, must):
        os.makedirs(dst)
        open(f'{dst}/{must}', 'w').close()
        return ''

    def kaggle(*a, **k):
        d = a[a.index('-p') + 1]
        sent.append((a[1], sorted(os.listdir(d)), json.load(open(f'{d}/dataset-metadata.json'))['id'], '--public' in a))
        return 0, ''
    monkeypatch.setattr(cj.ka, 'fetch_output', fetch)
    monkeypatch.setattr(cj.ka, '_kaggle', kaggle)

    def run(state='DONE', ok=True, holder=''):
        monkeypatch.setattr(jt, 'GPU_ENTRY', FAKE.replace('STATE', state).replace('OK,', f'{ok},'))
        monkeypatch.setattr(ca, 'read_lock', lambda slug: ({'held': bool(holder), 'holder': holder, 'until': 9e12}, ''))
        return cj.run(2, 'abcdef1234'), locks, sent, os.path.exists(ca.SAVED)
    return run


def test_trains_and_saves_privately_and_never_blocks_the_kaggle_training(go):
    rc, locks, sent, saved = go()
    assert rc == 0 and saved
    assert sent == [('create', ['best.ckpt', 'dataset-metadata.json', 'result.json', 'train_state.json'], 'u/magi-asr-ja-trained', False)]
    assert locks[0] == (ca.SHARED_SLUG, True) and locks[-1] == (ca.SHARED_SLUG, False) and (ca.LOCK_SLUG, True) not in locks


def test_keeps_what_is_needed_to_go_on(go):
    assert 'last.ckpt' in go(state='PAUSED')[2][0][1]


def test_does_not_save_or_start_when_it_should_not(go):
    rc, locks, sent, saved = go(ok=False)
    assert rc == 1 and not sent and not saved and locks[-1] == (ca.SHARED_SLUG, False)
    locks.clear()
    assert go(holder='colab-1')[0] == ca.BUSY_RC and not locks
