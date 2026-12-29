"""日本語モデル（Parakeet_ja）の encoder を、スマホの GPU で動く LiteRT（.tflite）の形に書き出す。学習はしない。重みは変えない。

GPU で動かすために、NeMo の encoder と同じ計算を、次の形で書き直してある（値は同じ）:
  長さは固定（10・20・30 秒ぶんの 3 つの signature。重みは共有）。短い声は 0 で埋め、mask（声のある所 1、埋めた所 0）を渡す。真偽の値は使わず、掛け算と足し算で消す
  位置の表は、層ごとに linear_pos まで掛けた定数にする。畳み込みのあとの BatchNorm は、畳み込みの重みに含める
  LayerNorm は、平均との差を先に小さくしてから 2 乗する。GPU は 16 ビットの小数で計算し、65,504 を超えると壊れるため（公開の Phonon-2 と同じ考え方）
文字を出すループ（decoder・joint・CTC）と、音からメルを作る所は、いまのアプリの CPU の形のまま使う。

signature: enc10・enc20・enc30
入力:  features f32[1, T, 80]（いまのアプリと同じメル。正規化のあと）、mask f32[1, T]     T = 100 × 秒
出力:  output_0 f32[1, T/8, 1024]（いまの encoder.int8.onnx の outputs を、時間を先に並べ替えたもの）
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

HEADS, DIM, MEL = 8, 1024, 80
MASKED = 1e4      # NeMo の INF_VAL と同じ。16 ビットの小数にも入る


class Norm(nn.Module):
    """LayerNorm と同じ値。down 分の 1 に縮めてから 2 乗する。"""

    def __init__(self, ln: nn.LayerNorm, down: float):
        super().__init__()
        self.w, self.b, self.eps, self.down = nn.Parameter(ln.weight.data), nn.Parameter(ln.bias.data), ln.eps, down

    def forward(self, x):
        d = (x - x.mean(-1, keepdim=True)) * (1 / self.down)
        return d * torch.rsqrt((d * d).mean(-1, keepdim=True) + self.eps / self.down ** 2) * self.w + self.b


class Attention(nn.Module):
    def __init__(self, a, pos: torch.Tensor):
        super().__init__()
        self.q, self.k, self.v, self.out = a.linear_q, a.linear_k, a.linear_v, a.linear_out
        self.u = nn.Parameter(a.pos_bias_u.data[None, :, None])      # [1, 頭, 1, 128]
        self.vb = nn.Parameter(a.pos_bias_v.data[None, :, None])
        p = a.linear_pos(pos).view(1, -1, HEADS, DIM // HEADS).permute(0, 2, 3, 1)
        self.pos = nn.Parameter(p.detach().contiguous())             # [1, 頭, 128, 2T-1]

    def forward(self, x, far):
        t = x.shape[1]
        q, k, v = (f(x).view(1, t, HEADS, DIM // HEADS).permute(0, 2, 1, 3) for f in (self.q, self.k, self.v))
        near = torch.matmul(q + self.u, k.transpose(2, 3))
        rel = F.pad(torch.matmul(q + self.vb, self.pos), (1, 0)).view(1, HEADS, 2 * t, t)[:, :, 1:].reshape(1, HEADS, t, 2 * t - 1)[:, :, :, :t]
        w = torch.softmax((near + rel) * (1 / math.sqrt(DIM // HEADS)) - far, -1)
        return self.out(torch.matmul(w, v).permute(0, 2, 1, 3).reshape(1, t, DIM))


class Conv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wide, self.mix = nn.Linear(DIM, 2 * DIM), nn.Linear(DIM, DIM)
        for new, old in ((self.wide, c.pointwise_conv1), (self.mix, c.pointwise_conv2)):
            new.weight.data, new.bias.data = old.weight.data[:, :, 0], old.bias.data
        d, bn = c.depthwise_conv, c.batch_norm
        s = bn.weight.data / torch.sqrt(bn.running_var + bn.eps)
        n = d.weight.shape[2]
        self.deep = nn.Conv2d(DIM, DIM, (1, n), padding=(0, n // 2), groups=DIM)
        self.deep.weight.data = (d.weight.data * s[:, None, None])[:, :, None]
        self.deep.bias.data = (d.bias.data - bn.running_mean) * s + bn.bias.data

    def forward(self, x, mask):
        a, b = self.wide(x).split(DIM, -1)
        x = (a * torch.sigmoid(b) * mask).transpose(1, 2)[:, :, None]
        return self.mix(F.silu(self.deep(x))[:, :, 0].transpose(1, 2))


class Layer(nn.Module):
    def __init__(self, y, pos, down):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4, self.n5 = (Norm(n, d) for n, d in zip((y.norm_feed_forward1, y.norm_self_att, y.norm_conv, y.norm_feed_forward2, y.norm_out), down))
        self.f1, self.f2 = (nn.ModuleList((f.linear1, f.linear2)) for f in (y.feed_forward1, y.feed_forward2))
        self.att, self.conv = Attention(y.self_attn, pos), Conv(y.conv)

    def forward(self, x, mask, far):
        x = x + self.f1[1](F.silu(self.f1[0](self.n1(x)))) * 0.5
        x = x + self.att(self.n2(x), far)
        x = x + self.conv(self.n3(x), mask)
        x = x + self.f2[1](F.silu(self.f2[0](self.n4(x)))) * 0.5
        return self.n5(x)


class Encoder(nn.Module):
    """enc: NeMo の ConformerEncoder（eval）。t: メルの長さ（8 の倍数）。down: LayerNorm ごとの縮め方（scan で決める）。"""

    def __init__(self, enc, t: int, down: list | None = None):
        super().__init__()
        assert t % 8 == 0 and enc.self_attention_model == 'rel_pos'
        n = t // 8
        enc.pos_enc.extend_pe(n, torch.device('cpu'), torch.float32)
        mid = enc.pos_enc.pe.shape[1] // 2
        pos = enc.pos_enc.pe[:, mid + 1 - n: mid + n]
        self.scale, self.sub, self.flat = enc.pos_enc.xscale or 1.0, nn.ModuleList(enc.pre_encode.conv), enc.pre_encode.out
        self.layers = nn.ModuleList(Layer(y, pos, (down or [[1.0] * 5] * len(enc.layers))[i]) for i, y in enumerate(enc.layers))

    def forward(self, features, mask):
        m, x = mask[:, None, :, None], features[:, None]
        for f in self.sub:
            x = f(x * m)
            if getattr(f, 'stride', (1, 1)) != (1, 1):
                m = m[:, :, ::2]
        x = self.flat((x * m).permute(0, 2, 1, 3).reshape(1, x.shape[2], -1)) * self.scale
        far = (1 - m.view(1, 1, 1, -1)) * MASKED
        m = m[:, 0]
        for y in self.layers:
            x = y(x, m, far)
        return x


@torch.no_grad()
def scan(enc: Encoder, clips) -> list:
    """本物の声（features, mask の並び）を通し、LayerNorm ごとに、差の 2 乗の合計が 2^12 に収まる縮め方（2 の累乗）を決める。"""
    top, hooks = {}, []
    for i, y in enumerate(enc.layers):
        for j, n in enumerate((y.n1, y.n2, y.n3, y.n4, y.n5)):
            def see(_, a, key=(i, j)):
                d = a[0] - a[0].mean(-1, keepdim=True)
                top[key] = max(top.get(key, 0.0), float((d * d).sum(-1).max()))
            hooks.append(n.register_forward_pre_hook(see))
    for c in clips:
        enc(*c)
    for h in hooks:
        h.remove()
    return [[2.0 ** max(0, math.ceil(math.log2(top[i, j] / 2 ** 12) / 2)) for j in range(5)] for i in range(len(enc.layers))]


def about(down: list, seconds: list) -> str:
    return f'{len(down)} 層、{"・".join(map(str, seconds))} 秒、縮め方 {min(map(min, down)):g}〜{max(map(max, down)):g}'


@torch.no_grad()
def write(enc, seconds: list, down: list, out: str) -> None:
    """長さごとの signature（enc10 など）を 1 つのファイルに入れ、重みを 16 ビットの小数にして out に書く。"""
    import os

    import litert_torch
    from litert_quantizer import qtyping, quantizer
    e = None
    for s in seconds:
        e = (e or litert_torch).signature(f'enc{s}', Encoder(enc, s * 100, down).eval(), sample_kwargs={
            'features': torch.zeros(1, s * 100, MEL), 'mask': torch.ones(1, s * 100)})
    e.convert().export(out + '.f32')
    q = quantizer.Quantizer(out + '.f32')
    half = qtyping.TensorQuantizationConfig(num_bits=16, dtype=qtyping.TensorDataType.FLOAT)
    q.update_quantization_recipe('.*', qtyping.TFLOperationName.ALL_SUPPORTED, qtyping.OpQuantizationConfig(
        weight_tensor_config=half, compute_precision=qtyping.ComputePrecision.FLOAT), 'float_casting')
    q.quantize().export_model(out, overwrite=True)
    os.remove(out + '.f32')
    print(f'書き出しました: {out} {os.path.getsize(out):,} バイト（{about(down, seconds)}）', flush=True)


def main() -> None:
    """速さ・開く時間・メモリをスマホで測るための、重みが乱数のファイルを書き出す。文字は出ない。本物の重みは使わない。"""
    import argparse

    from nemo.collections.asr.modules import ConformerEncoder
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument('--random', action='store_true', required=True, help='重みを乱数にする（いまは、これだけ）')
    ap.add_argument('--seconds', type=int, nargs='+', default=[10, 20, 30])
    ap.add_argument('--layers', type=int, default=24)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    enc = ConformerEncoder(feat_in=MEL, n_layers=a.layers, d_model=DIM, subsampling='dw_striding', subsampling_factor=8, subsampling_conv_channels=256,
                           self_attention_model='rel_pos', n_heads=HEADS, conv_kernel_size=9, pos_emb_max_len=max(a.seconds) * 13).eval()
    write(enc, a.seconds, [[32.0] * 5] * a.layers, a.out)


if __name__ == '__main__':
    main()
