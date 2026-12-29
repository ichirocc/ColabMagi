"""ベトナム語モデル（VietASR、icefall の Zipformer）の encoder を、スマホの TPU で測るための .tflite（10 秒の固定長）に書き出す。

入力:  x f32[1, 1000, 80]（sherpa-onnx とアプリと同じ 80 帯の特徴。10 秒ぶん）。長さは固定なので x_lens は中で 1000 にする
出力:  f32[1, 248, 512]（いまの encoder.int8.onnx と同じ。joiner の encoder_proj まで掛けたもの）
書き出しは icefall の export-onnx.py と同じ手順（convert_scaled_to_non_scaled(is_onnx=True)）。--random で重みは乱数（速さとメモリを測るだけ）。

  python asr/vi_tflite.py --random --out encoder_vi_enc10_random.tflite
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import types

ICEFALL, ICEFALL_SHA = 'https://github.com/k2-fsa/icefall', 'bd32d395254517c309a018aab07fcef529167980'
FRAMES, MEL = 1000, 80


def recipe(work: str):
    """icefall の zipformer レシピを読めるようにする（k2 は学習でしか使わないので、無ければ空の物を置く）。"""
    d = f'{work}/icefall'
    if not os.path.isdir(d):
        subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', ICEFALL, d], check=True)
        subprocess.run(['git', '-C', d, 'sparse-checkout', 'set', 'icefall', 'egs/librispeech/ASR'], check=True)
        subprocess.run(['git', '-C', d, 'checkout', '-q', ICEFALL_SHA], check=True)
    sys.path[:0] = [d + '/egs/librispeech/ASR/zipformer']
    # encoder が icefall から使うのは torch_autocast だけ。icefall 全体と k2 は学習用なので、空の物を置く
    import contextlib
    sys.modules.setdefault('k2', types.ModuleType('k2'))
    pkg, utils = types.ModuleType('icefall'), types.ModuleType('icefall.utils')
    utils.torch_autocast = lambda **k: contextlib.nullcontext()   # 書き出しは CPU の fp32 だけ
    pkg.utils = utils
    sys.modules['icefall'], sys.modules['icefall.utils'] = pkg, utils


def encoder(work: str, weights: str | None):
    """train.py の既定の大きさ（vi_train.build と同じ）で encoder_embed・encoder・encoder_proj を組む。"""
    recipe(work)
    import torch
    from torch import nn
    from scaling import ScheduledFloat
    from scaling_converter import convert_scaled_to_non_scaled
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2
    ints = lambda s: tuple(map(int, s.split(',')))
    dims = ints('192,256,384,512,384,256')
    drop = ScheduledFloat((0.0, 0.3), (20000.0, 0.1))
    m = nn.Module()
    m.encoder_embed = Conv2dSubsampling(in_channels=MEL, out_channels=dims[0], dropout=drop)
    m.encoder = Zipformer2(output_downsampling_factor=2, downsampling_factor=ints('1,2,4,8,4,2'), num_encoder_layers=ints('2,2,3,4,3,2'),
                           encoder_dim=dims, encoder_unmasked_dim=ints('192,192,256,256,256,192'), query_head_dim=(32,), pos_head_dim=(4,),
                           value_head_dim=(12,), pos_dim=48, num_heads=ints('4,4,4,8,4,4'), feedforward_dim=ints('512,768,1024,1536,1024,768'),
                           cnn_module_kernel=ints('31,31,15,15,15,31'), dropout=drop, warmup_batches=4000.0, causal=False,
                           chunk_size=(-1,), left_context_frames=(-1,))
    m.joiner = nn.Module()
    m.joiner.encoder_proj = nn.Linear(max(dims), 512)
    if weights:
        w = torch.load(weights, map_location='cpu', weights_only=False)
        w = w.get('model', w)
        got = m.load_state_dict({k: v for k, v in w.items() if k.split('.')[0] in ('encoder_embed', 'encoder') or k.startswith('joiner.encoder_proj')})
        print('重み', got)
    m.eval()
    script, torch.jit.script = torch.jit.script, lambda x: x   # ONNX の trace 用に script にする所は、torch.export ではそのままでよい
    try:
        convert_scaled_to_non_scaled(m, inplace=True, is_onnx=True)
    finally:
        torch.jit.script = script

    class Enc10(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed, self.enc, self.proj = m.encoder_embed, m.encoder, m.joiner.encoder_proj

        def forward(self, x):
            b = self.embed   # Conv2dSubsampling.forward と同じ計算。長さの assert（値を読む）だけを除く
            x = b.convnext(b.conv(x.unsqueeze(1)))
            n, c, t, f = x.size()
            x = b.dropout(b.out_norm(b.out_whiten(b.out(x.transpose(1, 2).reshape(n, t, c * f)))))
            y, _ = self.enc(x.permute(1, 0, 2), torch.full((1,), t, dtype=torch.int64))
            return self.proj(y.permute(1, 0, 2))
    return Enc10().eval()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument('--random', action='store_true')
    a.add_argument('--weights')
    a.add_argument('--work', default='/tmp/vi_tflite')
    a.add_argument('--out', required=True)
    o = a.parse_args()
    assert o.random != bool(o.weights), '--random か --weights のどちらか'
    import numpy as np
    import torch
    torch.manual_seed(0)
    e = encoder(o.work, o.weights)
    if o.random:
        with torch.no_grad():
            for p in e.parameters():
                if p.dim() > 1:
                    p.normal_(0, p.shape[-1] ** -0.5)
    x = torch.randn(1, FRAMES, MEL)
    with torch.no_grad():
        want = e(x)
    print('torch', tuple(want.shape))
    import litert_torch
    litert_torch.convert(e, (torch.zeros(1, FRAMES, MEL),)).export(o.out)
    from ai_edge_litert.interpreter import Interpreter
    i = Interpreter(o.out, num_threads=os.cpu_count())
    sig = i.get_signature_list()
    print('signature', sig)
    (name, ins), = sig.items()
    (got,) = i.get_signature_runner(name)(**{ins['inputs'][0]: x.numpy()}).values()
    w = want.numpy()
    cos = float((got * w).sum() / np.linalg.norm(got) / np.linalg.norm(w))
    print('tflite', got.shape, got.dtype, f'cos {cos:.6f}', f'{os.path.getsize(o.out):,} B')
    assert got.shape == w.shape and got.dtype == np.float32 and cos > 0.999


if __name__ == '__main__':
    main()
