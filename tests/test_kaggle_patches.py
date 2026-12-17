"""Kaggle 12時間上限への備え（kaggle_patches）: 止める→続きから再開→完了済みは学習を省略してベストを復元。"""
import os
import subprocess
import sys

import pytest

pytest.importorskip('torch')
pytest.importorskip('peft')
pytest.importorskip('transformers')

FLOW = os.path.join(os.path.dirname(__file__), '_patch_flow.py')


def _run(mode, root):
    p = subprocess.run([sys.executable, FLOW, mode, str(root)], capture_output=True, text=True, timeout=600)
    line = [x for x in p.stdout.splitlines() if x.startswith('RESULT')]
    assert line, p.stdout[-2000:] + p.stderr[-2000:]
    _, res, step, s = line[-1].split()
    return res, int(step), float(s), p.stdout


def test_pause_resume_completed(tmp_path):
    res, step, _, _ = _run('pause', tmp_path)
    assert res == 'paused' and step == 1
    assert os.path.isdir(tmp_path / 'resume' / 'out' / 'checkpoint-1')
    res, step, s_done, log = _run('full', tmp_path)
    assert res == 'done' and step == 16 and '前回の続きから' in log
    assert os.path.isfile(tmp_path / 'resume' / 'out' / 'COMPLETED')
    res, step, s_again, log = _run('full', tmp_path)
    assert res == 'done' and step == 16 and '学習を省略' in log
    assert s_again == pytest.approx(s_done, rel=1e-5)  # 復元したベストの重みが一致
