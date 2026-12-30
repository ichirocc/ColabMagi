"""Kaggle に置いた回の番号の読み取りと、CPU の仕事の打ち切り時間。"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'runner'), os.path.join(ROOT, 'cpu')]
import kaggle_version as V  # noqa: E402
import kernel as C  # noqa: E402


def test_version():
    assert V.version('x\nKernel version 12 successfully pushed.  Please check progress at https://www.kaggle.com/code/me/k') == '12'
    assert V.version('Kernel push error: Maximum batch CPU session count of 5 reached.') == ''


def test_limit():
    assert C.limit_s({'max_min': 45}) == 85 * 60
    assert C.limit_s({}) == 700 * 60
    assert C.limit_s({'max_min': 700}) == 715 * 60
