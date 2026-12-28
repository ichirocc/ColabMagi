"""計画を Colab の何台かで分けて回すときの受け渡し（runner/lab_share.py）。Kaggle のデータセットは手元のフォルダで代える。"""
import json
import os
import shutil
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'runner'))
import lab_share as S  # noqa: E402
import tpu_train as T  # noqa: E402


class FakeKaggle:
    """datasets version / create / download だけ。データセット＝フォルダ。"""

    def __init__(self, root):
        self.root = root

    def __call__(self, *args, timeout=None):
        cmd = args[1]
        if cmd in ('version', 'create'):
            src = args[args.index('-p') + 1]
            meta = json.load(open(os.path.join(src, 'dataset-metadata.json')))
            dst = os.path.join(self.root, meta['id'].replace('/', '__'))
            if cmd == 'version' and not os.path.isdir(dst):
                raise RuntimeError('404 not found')
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
        elif cmd == 'download':
            src = os.path.join(self.root, args[2].replace('/', '__'))
            if not os.path.isdir(src):
                raise RuntimeError('404 not found')
            shutil.copytree(src, args[args.index('-p') + 1])
        return ''


def _run(out, rid, scores):
    """scores = {条件: 点}。重みも置く。"""
    for n in scores:
        (out / rid / n).mkdir(parents=True)
        (out / rid / n / 'adapter_model.safetensors').write_text(f'{rid}/{n}')
    (out / rid / 'result.json').write_text(json.dumps({'run': {'variants': [{'name': n} for n in scores]},
                                                       'result': {'p1': {n: {'score': s} for n, s in scores.items()}}}))


@pytest.fixture
def two(tmp_path, monkeypatch):
    monkeypatch.setenv('KAGGLE_USERNAME', 'me')
    return FakeKaggle(str(tmp_path / 'kaggle')), tmp_path / 'a', tmp_path / 'b'


def test_split_by_number(monkeypatch):
    vs = [{'name': c} for c in 'abcde']
    monkeypatch.setenv('TPU_SHARE', '1/2')
    assert [v['name'] for v in S.mine(vs)] == ['b', 'd']
    monkeypatch.setenv('TPU_SHARE', '0/2')
    assert [v['name'] for v in S.mine(vs)] == ['a', 'c', 'e']
    monkeypatch.delenv('TPU_SHARE')
    assert S.mine(vs) == vs and S.share() is None


def test_needs_from_best_and_from():
    assert S.needs({'from_best': ['w1'], 'variants': [{'from': ['w0', 'w1']}, {}]}) == ['w1', 'w0']
    assert S.needs({'variants': [{}]}) == []


def test_best_is_chosen_from_both_machines(two, monkeypatch):
    kaggle, a, b = two
    _run(a, 'w1', {'self': 1.0, 'pure': 0.5})          # 台 0
    _run(b, 'w1', {'self-s2': 2.0, 'both': 0.1})       # 台 1 のほうが良い
    monkeypatch.setenv('TPU_SHARE', '1/2')
    S.publish(str(b), ['w1'], 'nn', kaggle)
    monkeypatch.setenv('TPU_SHARE', '0/2')
    assert S.missing(str(a), ['w1']) == [('w1', 1)]
    assert S.wait_for(str(a), ['w1'], 'nn', 0, kaggle, sleep=lambda s: None) == []
    assert (a / 'w1' / 'self-s2' / 'adapter_model.safetensors').read_text() == 'w1/self-s2'  # 重みも届く（@best で使う）
    monkeypatch.setattr(T, 'OUT', str(a))
    top = T.ranking(['w1'])
    assert [(r, v['name']) for _, r, v in top] == [('w1', 'self-s2'), ('w1', 'self'), ('w1', 'pure'), ('w1', 'both')]


def test_waits_then_goes_on_with_what_came(two, monkeypatch):
    kaggle, a, _ = two
    _run(a, 'w1', {'self': 1.0})
    monkeypatch.setenv('TPU_SHARE', '0/2')
    naps = []
    assert S.wait_for(str(a), ['w1'], 'nn', 0, kaggle, sleep=naps.append) == [('w1', 1)]


def test_own_files_are_not_overwritten_by_a_peer(two, monkeypatch):
    kaggle, a, b = two
    _run(a, 'w1', {'self': 1.0})
    _run(b, 'w1', {'pure': 0.5})
    monkeypatch.setenv('TPU_SHARE', '0/2')
    S.publish(str(a), ['w1'], 'nn', kaggle)
    S.publish(str(a), ['w1'], 'nn', kaggle)            # 2 度目は新しい版（version）になる
    monkeypatch.setenv('TPU_SHARE', '1/2')
    S.fetch(str(b), 'nn', kaggle)
    assert json.load(open(b / 'w1' / 'result.json'))['run']['variants'] == [{'name': 'pure'}]
    assert (b / 'w1' / 'result_part_0.json').exists() and not (b / 'w1' / 'result_part_1.json').exists()
