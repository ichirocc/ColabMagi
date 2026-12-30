"""asr/tdt_loss.py（PyTorch だけで書いた TDT の損失）を、すべての道を 1 本ずつ数え上げた答えと比べる。"""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr.tdt_loss import RNNTLossTorch, TDTLossTorch  # noqa: E402

V, STEPS, SIGMA = 4, [0, 1, 2, 3, 4], 0.05  # 文字 4 個、5 番目が blank


def by_hand(a, y, T, L, plain):
    """始まりから終わりまでの、すべての道の確率を足す（小さな例だけ）"""
    tok, dur = a[..., :V + 1].log_softmax(-1), a[..., V + 1:].log_softmax(-1)

    def go(t, u):
        for i, d in enumerate(STEPS):
            s = 0.0 if plain else dur[t, u, i] - SIGMA
            if d and t + d <= T and (d == 1 or not plain):
                w = tok[t, u, V] + s
                if t + d == T:
                    if u == L:
                        yield w
                else:
                    yield from (w + r for r in go(t + d, u))
            if u < L and t + d < T and (d == 0 or not plain):
                yield from (tok[t, u, y[u]] + s + r for r in go(t + d, u + 1))
    return -torch.logsumexp(torch.stack(list(go(0, 0))), 0)


def batch(seed=0, sizes=((4, 3), (1, 2), (3, 0), (2, 3), (4, 1))):
    g = torch.Generator().manual_seed(seed)
    T, L = torch.tensor([t for t, _ in sizes]), torch.tensor([k for _, k in sizes])
    a = torch.randn(len(sizes), int(T.max()), int(L.max()) + 1, V + 1 + len(STEPS), generator=g) * 2
    return a, torch.randint(0, V, (len(sizes), int(L.max())), generator=g), T, L


@pytest.mark.parametrize('omega', [0.0, 1.0])
def test_equals_sum_over_all_paths(omega):
    a, y, T, L = batch()
    x0, x1 = a.clone().requires_grad_(True), a.clone().requires_grad_(True)
    want = torch.stack([by_hand(x0[b], y[b], int(T[b]), int(L[b]), omega == 1.0) for b in range(len(T))])
    got = TDTLossTorch(V, STEPS, SIGMA, omega)(x1, y, T, L)
    w = torch.arange(1.0, len(T) + 1)  # 発話ごとに重みを変え、勾配が混ざっていないことも見る
    (want * w).sum().backward()
    (got * w).sum().backward()
    assert torch.allclose(got, want, atol=1e-5) and torch.allclose(x1.grad, x0.grad, atol=1e-5)


def test_plain_transducer_equals_sum_over_all_paths():
    a, y, T, L = batch(5)
    x0, x1 = a.clone().requires_grad_(True), a[..., :V + 1].clone().requires_grad_(True)  # 進む長さの出力が無い形
    want = torch.stack([by_hand(x0[b], y[b], int(T[b]), int(L[b]), True) for b in range(len(T))])
    got = RNNTLossTorch(V)(x1, y, T, L)
    w = torch.arange(1.0, len(T) + 1)
    (want * w).sum().backward()
    (got * w).sum().backward()
    assert torch.allclose(got, want, atol=1e-5) and torch.allclose(x1.grad, x0.grad[..., :V + 1], atol=1e-5)


def test_all_empty_labels():
    a, y, T, L = batch(3, ((4, 0), (1, 0)))  # 無音だけのバッチ（正解の表の幅が 0）
    x0, x1 = a.clone().requires_grad_(True), a.clone().requires_grad_(True)
    want = torch.stack([by_hand(x0[b], y[b], int(T[b]), 0, False) for b in range(2)])
    got = TDTLossTorch(V, STEPS, SIGMA)(x1, y, T, L)
    want.sum().backward()
    got.sum().backward()
    assert torch.allclose(got, want, atol=1e-5) and torch.allclose(x1.grad, x0.grad, atol=1e-5)


def test_huge_scores_stay_finite():
    a, y, T, L = batch(4, ((60, 40), (5, 40), (60, 1)))
    x = (a * 50).requires_grad_(True)
    v = TDTLossTorch(V, STEPS, SIGMA)(x, y, T, L)
    v.sum().backward()
    assert torch.isfinite(v).all() and torch.isfinite(x.grad).all() and (v > 0).all()


@pytest.mark.parametrize('told', ['mean_volume', 'mean_batch'])
def test_the_loss_is_averaged_as_the_model_says(told):
    """12-25: まとめ方を渡していなかったので、日本語の写しの学習で、TDT の損失が 1 文の合計のまま（約 10 倍）になっていた。"""
    pytest.importorskip('nemo.collections.asr')
    from types import SimpleNamespace
    from asr.asr_model import fix_tdt_loss
    joint = SimpleNamespace(num_classes_with_blank=5 + 1 + 5, num_extra_outputs=5, fuse_loss_wer=False)
    model = SimpleNamespace(joint=joint, cfg={'rnnt_reduction': told, 'loss': {}},
                            extract_rnnt_loss_cfg=lambda _: ('tdt', {'durations': [0, 1, 2, 3, 4], 'sigma': 0.02}))
    assert fix_tdt_loss(model) and model.loss.reduction == told
