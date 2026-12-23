"""重みの移動平均（asr_model.Ema）と、保存から使う重みの取り出し（ckpt_weights）。小さなモデルで確かめる。"""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
am = pytest.importorskip('asr.asr_model')


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.low = torch.nn.Linear(4, 4)
        self.top = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        self.head = torch.nn.Linear(4, 2)
        self.head_tied = self.head  # 同じ実体が 2 つの名前で見える場合


def train_step(m, opt):
    opt.zero_grad()
    m.head(m.top(m.low(torch.randn(8, 4)))).pow(2).mean().backward()
    opt.step()


def snap(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def test_average_matches_plain_formula_and_every():
    torch.manual_seed(0)
    m = Net()
    opt = torch.optim.SGD([p for n, p in m.named_parameters() if not n.startswith('low')], lr=0.1)
    e1 = am.Ema(m, ('top.', 'head.'), decay=0.9, every=1)
    want = {k: m.state_dict()[k].clone() for k in e1.keys}
    for n in range(1, 31):
        train_step(m, opt)
        e1.step()
        d = min(0.9, (1 + n) / (10 + n))
        for k in want:
            want[k] = d * want[k] + (1 - d) * m.state_dict()[k]
    for k, a in zip(e1.keys, e1.avg):
        assert torch.allclose(a, want[k], atol=1e-6), k
    assert not any(k.startswith('low') or k.endswith('num_batches_tracked') for k in e1.keys)
    assert any(k.endswith('running_var') for k in e1.keys)


def test_swap_is_exact_and_keeps_training_weights():
    torch.manual_seed(1)
    m = Net()
    opt = torch.optim.AdamW([p for n, p in m.named_parameters() if not n.startswith('low')], lr=0.05)
    e = am.Ema(m, ('top.', 'head.', 'head_tied.'), decay=0.99, every=2)
    for _ in range(20):
        train_step(m, opt)
        e.step()
    raw = snap(m)
    e.swap()
    changed = [k for k, v in m.state_dict().items() if not torch.equal(v, raw[k])]
    assert 'head.weight' in changed and 'top.0.weight' in changed and 'low.weight' not in changed
    with pytest.raises(AssertionError):
        e.step()
    with pytest.raises(AssertionError):
        e.state()
    e.swap()
    assert all(torch.equal(v, raw[k]) for k, v in m.state_dict().items())  # ビット単位で元どおり
    train_step(m, opt)  # オプティマイザはそのまま続けられる
    assert not torch.equal(m.state_dict()['head.weight'], raw['head.weight'])


def test_resume_and_ckpt_weights():
    torch.manual_seed(2)
    m = Net()
    opt = torch.optim.SGD([p for n, p in m.named_parameters() if not n.startswith('low')], lr=0.1)
    pre = ('top.', 'head.')
    e = am.Ema(m, pre, decay=0.99, every=1)
    for _ in range(15):
        train_step(m, opt)
        e.step()
    ck = {'state_dict': {k: v.clone() for k, v in m.state_dict().items() if k.startswith(pre)}, 'ema': e.state()}
    e2 = am.Ema(m, pre, decay=0.99, every=1)
    assert e2.load(ck['ema']) and e2.n == e.n
    assert all(torch.allclose(a, b, atol=2e-3) for a, b in zip(e.avg, e2.avg))
    assert not e2.load(None) and not e2.load({'avg': {}, 'n': 3})
    w = am.ckpt_weights(ck)
    assert torch.allclose(w['head.weight'], e.avg[e.keys.index('head.weight')], atol=2e-3) and w['head.weight'].dtype == torch.float32
    assert torch.equal(w['top.1.num_batches_tracked'], m.state_dict()['top.1.num_batches_tracked'])
    assert torch.equal(am.ckpt_weights({'state_dict': ck['state_dict']})['head.weight'], ck['state_dict']['head.weight'])
