"""ASR（ネパール語）の CPU だけで確かめられる部分: 正規化・CER・重要語・音響シミュレーターの安全条件。"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import textnorm  # noqa: E402


def test_normalize():
    assert textnorm.normalize('म १२ बजे आउँछु।  ठीक छ?') == 'म १२ बजे आउँछु ठीक छ'
    assert textnorm.normalize('3 जना') == '३ जना'


def test_cer():
    assert textnorm.cer_counts('अब', 'अब') == (0, 2)
    assert textnorm.cer_counts('अब', '') == (2, 2)
    assert textnorm.cer_counts('', 'क') == (1, 0)


def test_term_hits_variants():
    hits = dict(textnorm.term_hits('ह्वीलचेयरमा बस्नुहोस्', 'ह्विलचेयरमा बस'))
    assert hits['ह्विलचेयर'] is True
    assert dict(textnorm.term_hits('बेडमा', 'खाटमा'))['बेड'] is False


def test_augment_safety():
    np = pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    from asr import augment
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        augment.change_speed(np.zeros(16000, np.float32), 12.0)  # 極端な倍速は禁止（§3.1）
    x = (np.sin(np.arange(16000 * 11) / 10) * 0.3).astype(np.float32)
    for _ in range(30):
        y = augment.simulate(x, rng)
        assert len(y) <= 12 * 16000 and np.max(np.abs(y)) <= 0.99 + 1e-6
    s = augment.silence_chunk(rng, 2.0)
    assert len(s) == 32000
