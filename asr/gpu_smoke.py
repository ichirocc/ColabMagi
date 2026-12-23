"""GPU の上で、学習に要る 2 つが動くかを、小さな数で 1 回だけ試す（数十秒）。学習の実行プログラム（asr/kaggle_asr.py）が、
部品を入れた直後に呼ぶ。動かなければ、部品を入れ直してから学習を始められる（夜の間に気づかず止まったままになるのを防ぐ）。

  ・TDT の損失（asr/tdt_loss.py）: 値と勾配を、CPU で NeMo の元の式（tdt_pytorch。遅い）で計算したものと比べる。かかる時間も測る
  ・bitsandbytes の 8bit AdamW: torch の CUDA の版に合った中身が要る
"""
from __future__ import annotations

import os
import sys
import time

import torch

CHARS, STEPS, SIGMA = 30, [0, 1, 2, 3, 4], 0.05  # 文字 30 個（31 番目が blank）、1 回に進むフレーム数


def tdt(dev: str, fn) -> tuple[torch.Tensor, torch.Tensor]:
    """作り物の 4 発話（うち 1 つは無音）の損失と、出力への勾配"""
    g = torch.Generator().manual_seed(0)
    a = torch.randn(4, 20, 7, CHARS + 1 + len(STEPS), generator=g).mul(3).to(dev).requires_grad_(True)
    y = torch.randint(0, CHARS, (4, 6), generator=g).to(dev)
    v = fn(acts=a, labels=y, act_lens=torch.tensor([20, 15, 9, 3], device=dev), label_lens=torch.tensor([6, 4, 0, 5], device=dev))
    v.sum().backward()
    return v.detach().cpu(), a.grad.cpu()


def reference() -> tuple[torch.Tensor, torch.Tensor]:
    from nemo.collections.asr.losses.rnnt_pytorch import TDTLossPytorch
    keep = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *_, **__: self  # この実装は中で .cuda() を直書きしている → その場に置いたままにする
    try:
        return tdt('cpu', TDTLossPytorch(blank=CHARS, durations=STEPS, reduction='none', sigma=SIGMA))
    finally:
        torch.Tensor.cuda = keep


def main() -> int:
    if not torch.cuda.is_available():
        print('ℹ️ GPU が無いので、GPU の試運転は省略します', flush=True)
        return 0
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from asr.tdt_loss import TDTLossTorch
    loss = TDTLossTorch(CHARS, STEPS, SIGMA)
    (v, g), (v0, g0) = tdt('cuda', loss), reference()
    gap = max(float((v - v0).abs().max() / v0.abs().max()), float((g - g0).abs().max()))
    if not gap < 1e-3:  # NaN もここで落ちる
        print(f'🛑 GPU の試運転: 損失か勾配が、元の式と違います（差 {gap}、損失 {v.tolist()} / {v0.tolist()}）', flush=True)
        return 1
    b, t, u = 64, 90, 45  # 学習の 1 回分くらいの大きさ
    lb, le, ld = (x.cuda() for x in (torch.randn(b, t, u + 1) - 3, torch.randn(b, t, u) - 3, torch.randn(b, t, u + 1, 5).log_softmax(-1)))
    n = [torch.full((b,), k, device='cuda') for k in (t, u)]
    for _ in range(2):  # 1 回目は準備の時間が入る
        t0 = time.time()
        float(loss.paths(lb, le, ld, *n).sum())
        ms = (time.time() - t0) * 1000
    import bitsandbytes as bnb
    p = torch.nn.Parameter(torch.randn(256, 64, device='cuda'))
    before = p.detach().clone()
    opt = bnb.optim.AdamW8bit([{'params': [p], 'lr': 1e-3}], betas=(0.9, 0.98), weight_decay=1e-3)
    p.pow(2).mean().backward()
    opt.step()
    if not torch.isfinite(p).all() or torch.equal(p.detach(), before):
        print('🛑 GPU の試運転: 8bit AdamW が重みを更新していません', flush=True)
        return 1
    print(f'✅ GPU の試運転: 損失は元の式と同じ（差 {gap:.0e}）・{b} 発話で {ms:.0f} ミリ秒・8bit AdamW も動きました（{torch.cuda.get_device_name(0)}）', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
