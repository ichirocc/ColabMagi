"""TDT の損失を、PyTorch だけで GPU の上で計算する（NeMo の TDTLossNumba と同じ式・同じ使い方）。

なぜ要るか: NeMo の GPU 用の TDT 損失は、numba がその場で GPU 用に翻訳して動かす。12-23 に Kaggle の T4 で試したところ、
Colab と同じ版（torch 2.14.1+cu130）でも、torch 2.11 に戻しても、翻訳の最後の段（nvJitLink）で落ちて 1 歩も学習できなかった。

考え方（https://arxiv.org/abs/2304.06795 の式 7）:
  状態 (t, u) = t フレームまで聞いて u 文字まで書いた。矢印は 2 種類
    空白     (t, u) → (t+d, u)      d = 1〜4
    次の文字 (t, u) → (t+d, u+1)    d = 0〜4（最後のフレームの先 T へは、文字では入れない）
  損失 = −log（(0, 0) から (T, U) までの、すべての道の確率の合計）
計算の順: 時間の 1 フレームごとに、全発話・全文字位置をまとめて進める。同じフレームの中で続けて書く文字（d = 0）は、
累積和と logcumsumexp で一度に解く。終わりから逆にたどる計算も、時間と文字を裏返せば同じ形なので、1 回のループで両方済ませる。
どの矢印をどれだけ通るか（＝勾配）は、この 2 つから直接出る。倍精度を使うのは、小さな表（発話 × 時間 × 文字数）だけ。
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

NEG = -1e6  # 「通れない」。−inf だと引き算で NaN になるので、十分小さい数を使う（exp すると 0）


class _Small(torch.autograd.Function):
    """大きな出力 acts[B,T,U,V+1+D] → 小さな表 3 つ: 空白の対数確率 [B,T,U]、次の正解の文字の対数確率 [B,T,U−1]、
    進む長さの対数確率 [B,T,U,D]。普通に log_softmax と gather で書くと、勾配を作るときに acts の何倍もの VRAM を使う。
    ここでは勾配そのもの（acts と同じ大きさ 1 つ）だけで済ませる。n = 進む長さの出力の数（0 = 進む長さの出力が無い、ふつうの RNN-T）"""

    @staticmethod
    def forward(ctx, acts, labels, blank, n):
        tok = acts[..., :-n] if n else acts
        den = torch.logsumexp(tok, -1)
        idx = labels[:, None, :, None].expand(-1, acts.shape[1], -1, 1)
        ld = torch.log_softmax(acts[..., -n:], -1) if n else acts.new_zeros(*acts.shape[:-1], 2)
        ctx.blank, ctx.n = blank, n
        ctx.save_for_backward(acts, den, idx, ld)
        return tok[..., blank] - den, tok[:, :, :-1].gather(-1, idx).squeeze(-1) - den[:, :, :-1], ld

    @staticmethod
    def backward(ctx, g_blank, g_label, g_dur):
        acts, den, idx, ld = ctx.saved_tensors
        n = ctx.n
        total = g_blank.clone()
        total[:, :, :-1] += g_label
        g = torch.empty_like(acts)
        tok = g[..., :-n] if n else g
        torch.sub(acts[..., :-n] if n else acts, den.unsqueeze(-1), out=tok)
        tok.exp_().mul_(total.neg_().unsqueeze(-1))
        tok[..., ctx.blank] += g_blank
        tok[:, :, :-1].scatter_add_(-1, idx, g_label.unsqueeze(-1))
        if n:
            g[..., -n:] = g_dur - ld.exp() * g_dur.sum(-1, keepdim=True)
        return g, None, None, None


def _scan(arrive: torch.Tensor, chain: torch.Tensor) -> torch.Tensor:
    """(0, 0) から各状態までの、道の確率の合計（対数）[B, T, U] を返す。
    arrive[B, T, 2, K, U]: 状態 (t, u) へ、K−k フレーム前から入る矢印の重み。[:, :, 0] は文字（u−1 から）、[:, :, 1] は空白（u から）
    chain[B, T, U]: 同じフレームの中で続けて書くときの、u 文字ぶんの重みの累積（先頭は 0）"""
    B, T, _, K, U = arrive.shape
    a = arrive.new_full((B, T + K, U + 1), NEG)  # 先頭に K フレームと 1 文字ぶんの「通れない」を足した表
    sb, st, su = a.stride()
    base = arrive.new_full((B, U), NEG)
    base[:, 0] = 0.0
    for t in range(T):
        if t:  # 前の K フレームを、文字（u−1）と空白（u）の 2 通りにずらして重ねて読む（写しは作らない）
            before = a.as_strided((B, 2, K, U), (sb, su, st, su), t * st)
            base = torch.logsumexp(before + arrive[:, t], dim=(1, 2))
        c = chain[:, t]
        a[:, t + K, 1:] = torch.logcumsumexp(base - c, -1).add_(c)
    return a[:, K:, 1:]


def _later(x: torch.Tensor, d: int) -> torch.Tensor:
    """時間（1 番目の軸）を d フレームうしろへずらす（out[t] = x[t−d]）。空いた所は「通れない」"""
    out = torch.full_like(x, NEG)
    if d < x.shape[1]:
        out[:, d:] = x[:, :x.shape[1] - d]
    return out


def _sooner(x: torch.Tensor, d: int) -> torch.Tensor:
    """out[t] = x[t+d]"""
    out = torch.full_like(x, NEG)
    if d < x.shape[1]:
        out[:, :x.shape[1] - d] = x[:, d:]
    return out


def lattice(wb: torch.Tensor, we: torch.Tensor, T: torch.Tensor, U: torch.Tensor, durations: list[int]):
    """wb・we [B, Tm, Um, D] = 空白・次の文字を出して durations[i] 進む矢印の重み（対数・倍精度）。
    T[B] = 発話のフレーム数（1 以上）、U[B] = 文字数＋1。
    戻り値: (対数尤度 [B], 空白の矢印を通る確率, 文字の矢印を通る確率)。確率は wb・we と同じ形"""
    B, Tm, Um, D = wb.shape
    dev, K = wb.device, max(1, max(durations))
    t, u = torch.arange(Tm + 1, device=dev), torch.arange(Um, device=dev)
    alive = (t < T[:, None])[:, :, None] & (u < U[:, None])[:, None, :]          # 使ってよい状態 (t < T, u < U)
    can = alive & (u < (U - 1)[:, None])[:, None, :]                             # 次の文字がある状態
    ends = (t[:, None] + torch.tensor(durations, device=dev)) < T[:, None, None]  # 文字の矢印は T の手前まで [B, Tm+1, D]
    wb = F.pad(wb, (0, 0, 0, 0, 0, 1)).masked_fill(~alive[..., None], NEG)       # 時間の軸に T 番目（終わり）を足す
    we = F.pad(we, (0, 0, 0, 0, 0, 1)).masked_fill(~(can[..., None] & ends[:, :, None, :]), NEG)
    # 裏返した表（終わりから始めへ）: s = T − t、v = U − 1 − u。矢印の重みは元の (t, u) にあるので、裏返すと「行き先」にある
    rt, ru = T[:, None] - t, (U[:, None] - 1) - u
    ok = (rt >= 0)[:, :, None] & (ru >= 0)[:, None, :]
    bi, ti, ui = torch.arange(B, device=dev)[:, None, None], rt.clamp(min=0)[:, :, None], ru.clamp(min=0)[:, None, :]

    def flip(x):  # [B, Tm+1, Um, ...] を裏返す（2 回で元に戻る）
        return x[bi, ti, ui].masked_fill(~(ok if x.dim() == 3 else ok[..., None]), NEG)
    fb, fe = flip(wb), flip(we)
    arrive = wb.new_full((2 * B, Tm + 1, 2, K, Um), NEG)
    chain = wb.new_zeros((2 * B, Tm + 1, Um))
    chain[:, :, 1:] = NEG * u[1:]
    for i, d in enumerate(durations):
        if d == 0:  # 同じフレームの中で続けて書く
            chain[:B, :, 1:], chain[B:, :, 1:] = we[..., :-1, i].cumsum(-1), fe[..., 1:, i].cumsum(-1)
        else:
            k = K - d
            arrive[:B, :, 1, k], arrive[:B, :, 0, k, 1:] = _later(wb[..., i], d), _later(we[..., :-1, i], d)
            arrive[B:, :, 1, k], arrive[B:, :, 0, k, 1:] = fb[..., i], fe[..., 1:, i]
    a = _scan(arrive, chain)
    alpha, back = a[:B], a[B:]                       # (0,0) から (t,u) まで / 終わりから (T−s, U−1−v) まで
    ll = back[torch.arange(B, device=dev), T, U - 1]  # 裏返した側で始点 (0, 0) に着いた値 = 全部の道の合計
    beta, z = flip(back), ll[:, None, None]
    occ_b, occ_e = torch.zeros_like(wb), torch.zeros_like(we)
    for i, d in enumerate(durations):
        nxt = _sooner(beta, d)
        if d:
            occ_b[..., i] = (alpha + wb[..., i] + nxt - z).exp()
        occ_e[..., :-1, i] = (alpha[..., :-1] + we[..., :-1, i] + nxt[..., 1:] - z).exp()
    return ll, occ_b[:, :Tm], occ_e[:, :Tm]


class _Paths(torch.autograd.Function):
    """小さな表 3 つ → 1 発話ずつの損失。plain[B] が True の発話は、普通の RNN-T（空白で 1 フレーム進み、文字は同じフレームに
    書く。進む長さの確率と sigma は使わない）で計算する。"""

    @staticmethod
    def forward(ctx, lb, le, ld, T, U, durations, sigma, plain):
        b, e = lb.double().unsqueeze(-1), F.pad(le.double(), (0, 1), value=NEG).unsqueeze(-1)
        d = ld.double() - sigma
        wb, we = b + d, e + d
        some = bool(plain.any())
        if some:
            step = torch.tensor(durations, device=lb.device)
            m = plain[:, None, None, None]
            wb = torch.where(m, b.masked_fill(step != 1, NEG), wb)
            we = torch.where(m, e.masked_fill(step != 0, NEG), we)
        ll, ob, oe = lattice(wb, we, T, U, durations)
        gd = -(ob + oe).to(ld.dtype)
        if some:
            gd = gd.masked_fill(m, 0.0)
        ctx.save_for_backward(-ob.sum(-1).to(lb.dtype), -oe.sum(-1)[..., :-1].to(le.dtype), gd)
        return -ll.to(lb.dtype)

    @staticmethod
    def backward(ctx, g):
        gb, ge, gd = ctx.saved_tensors
        g = g.to(gb.dtype)[:, None, None]
        return gb * g, ge * g, gd * g.unsqueeze(-1), None, None, None, None, None


class TDTLossTorch(torch.nn.Module):
    """NeMo の TDTLossNumba の代わり。1 発話ずつの損失を返す（まとめるのは呼び出し側の RNNTLoss）。
    omega: この割合の発話は普通の RNN-T で学ぶ（NeMo は呼び出しごとに、全発話で 1 回くじを引く。ここでは 1 発話ごと）。"""

    def __init__(self, blank: int, durations, sigma: float = 0.0, omega: float = 0.0):
        super().__init__()
        self.blank, self.durations = int(blank), [int(d) for d in durations]
        self.extra = len(self.durations)  # 出力のうち、進む長さの分
        self.sigma, self.omega, self.reduction = float(sigma), float(omega), None
        assert 0 in self.durations and 1 in self.durations, '進む長さには 0 と 1 が要ります'

    def forward(self, acts, labels, act_lens, label_lens):
        small = _Small.apply(acts.float(), labels[:, :acts.shape[2] - 1], self.blank, self.extra)
        return self.paths(*small, act_lens, label_lens)

    def paths(self, lb, le, ld, act_lens, label_lens):
        plain = torch.tensor([random.random() < self.omega for _ in range(lb.shape[0])], device=lb.device)
        return _Paths.apply(lb, le, ld, act_lens, label_lens + 1, self.durations, self.sigma, plain)


class RNNTLossTorch(TDTLossTorch):
    """進む長さの出力を持たない、ふつうの RNN-T の損失（空白で 1 フレーム進み、文字は同じフレームに書く）。IndicConformer 用。"""

    def __init__(self, blank: int):
        super().__init__(blank, [0, 1], omega=1.0)
        self.extra = 0
