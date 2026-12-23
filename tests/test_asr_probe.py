"""メモリの測定（asr/train_asr.py の probe_batch_sec）が、モデルを 1 ビットも変えないこと。GPU は使わない（測る関数だけ偽物にする）。"""
import os
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import train_asr as ta  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv, self.bn, self.head = torch.nn.Conv1d(1, 4, 9, stride=160), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 7)
        self.loss = SimpleNamespace(reduction='mean')
        self.joint = SimpleNamespace(loss=None)

    def forward(self, x):
        return self.head(self.bn(self.conv(x[:, None])).transpose(1, 2))


@pytest.mark.parametrize('scale', [1.0, float('inf')])  # inf = 半精度の桁あふれ（学習では GradScaler が受け止める）
def test_probe_leaves_the_model_untouched(monkeypatch, scale):
    peaks = iter([15 * 2 ** 30, 9 * 2 ** 30])  # 1 つ目の大きさは入らず、2 つ目で決まる
    cuda = SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(total_memory=16 * 2 ** 30), empty_cache=lambda: None,
                           reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: next(peaks),
                           is_available=lambda: False, OutOfMemoryError=torch.cuda.OutOfMemoryError)

    class Fake:
        def __getattr__(self, k):
            return {'device': lambda *_: torch.device('cpu'), 'cuda': cuda}.get(k) or getattr(torch, k)

    m = Net()
    steps = []
    monkeypatch.setattr(ta, 'torch', Fake())
    monkeypatch.setattr(ta.am, 'loss_fn', lambda net, b: (steps.append(1), net(b[0]).square().sum() * scale)[1])
    before = {k: v.clone() for k, v in m.state_dict().items()}
    enc, head = [*m.conv.parameters(), *m.bn.parameters()], [*m.head.parameters()]
    assert ta.probe_batch_sec(m, enc, head, 7, [240, 180, 60], 0.8) == 180.0 and len(steps) == 2
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
