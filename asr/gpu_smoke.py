"""GPU の上で、学習に要る 2 つが動くかを、小さな数で 1 回だけ試す（約 1 分）。学習の実行プログラム（asr/kaggle_asr.py）が、
部品を入れた直後に呼ぶ。動かなければ、部品を入れ直してから学習を始められる（夜の間に気づかず止まったままになるのを防ぐ）。

  ・TDT の損失: NeMo が numba で GPU 用に翻訳して動かす。torch や numba の版が変わると動かないことがある
  ・bitsandbytes の 8bit AdamW: torch の CUDA の版に合った中身が要る
"""
from __future__ import annotations

import math
import sys

import torch

CHARS, STEPS = 30, [0, 1, 2, 3, 4]  # 文字 30 個（31 番目が blank）、1 回に進むフレーム数


def tdt(dev: str, name: str, kw: dict) -> tuple[float, bool]:
    """(損失の値, 勾配がすべて有限か)"""
    from nemo.collections.asr.losses.rnnt import RNNTLoss
    g = torch.Generator().manual_seed(0)
    a = torch.randn(3, 20, 7, CHARS + 1 + len(STEPS), generator=g).to(dev).requires_grad_(True)
    y = torch.randint(0, CHARS, (3, 6), generator=g).to(dev)
    fn = RNNTLoss(num_classes=CHARS, loss_name=name, loss_kwargs={'durations': STEPS, 'sigma': 0.02, **kw})
    v = fn(log_probs=a, targets=y, input_lengths=torch.tensor([20, 15, 9], device=dev), target_lengths=torch.tensor([6, 4, 2], device=dev))
    v.backward()
    return float(v), bool(torch.isfinite(a.grad).all()) and float(a.grad.abs().sum()) > 0


def main() -> int:
    if not torch.cuda.is_available():
        print('ℹ️ GPU が無いので、GPU の試運転は省略します', flush=True)
        return 0
    v, ok = tdt('cuda', 'tdt', {'fastemit_lambda': 0.0, 'clamp': -1.0, 'omega': 0.0})
    if not ok or not math.isfinite(v):
        print(f'🛑 GPU の試運転: 損失か勾配が壊れています（損失 {v}）', flush=True)
        return 1
    import bitsandbytes as bnb
    p = torch.nn.Parameter(torch.randn(256, 64, device='cuda'))
    before = p.detach().clone()
    opt = bnb.optim.AdamW8bit([{'params': [p], 'lr': 1e-3}], betas=(0.9, 0.98), weight_decay=1e-3)
    p.pow(2).mean().backward()
    opt.step()
    if not torch.isfinite(p).all() or torch.equal(p.detach(), before):
        print('🛑 GPU の試運転: 8bit AdamW が重みを更新していません', flush=True)
        return 1
    ref = ''
    try:  # 同じ式を CPU で計算した値（NeMo の PyTorch 版は中で .cuda() を直書きしている → その場に置いたままにする）
        orig = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *_, **__: self
        try:
            r, _ = tdt('cpu', 'tdt_pytorch', {})
        finally:
            torch.Tensor.cuda = orig
        ref = f'・CPU で計算した値 {r:.3f}' + ('' if abs(r - v) < 0.01 * abs(r) else ' ⚠️ 値が違います')
    except Exception as e:  # noqa: BLE001  比べられなくても、GPU で動くことは分かっている
        ref = f'・CPU の値は出せませんでした（{type(e).__name__}）'
    print(f'✅ GPU の試運転: 損失 {v:.3f}{ref}・8bit AdamW も動きました（{torch.cuda.get_device_name(0)}）', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
