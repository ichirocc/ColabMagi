"""雑音を減らす前処理の、つなぎ目と、声が無いときの決まり（asr/denoise.py）。"""
import os
import sys

import pytest

np = pytest.importorskip('numpy')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import denoise as dn  # noqa: E402


class Late:
    """何も変えずに、4 コマ遅れて返すモデルのまね。"""
    def run(self, _, i):
        q = [*i['state_in'], i['spec']]
        return q[0], q[1:]


def test_same_sound_comes_back_when_nothing_is_removed():
    d = dn.Denoiser.__new__(dn.Denoiser)
    d.s, d.first = Late(), [np.zeros((1, 1, 161, 2), np.float32)] * 4
    for n in (3000, 16000, 16077):
        x = np.random.default_rng(n).normal(0, .1, n).astype(np.float32)
        assert np.abs(d(x) - x).max() < 1e-5


def test_no_voice():
    x = np.random.default_rng(0).normal(0, .1, 16000).astype(np.float32)
    assert dn.for_asr(x, x * .01) is None
    assert np.allclose(dn.for_asr(x, x * .5), x * .75)
