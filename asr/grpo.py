"""Stage 3b: 報酬つきの学習（仕様書 §4.3 の GRPO。群の中での相対評価）。

1 発話につき候補を K 個そろえる:
  ・いまのモデルが、音を変えた複数の聞こえ方（現場音シミュレーター・SpecAugment）で書いた文字起こし
  ・正解の文（SFT アンカー。正解が空なら「何も書かない」）
報酬（§4.3）:
  正解が空でない発話: 1.0 − CER（下限 0）＋ 正解に介護の重要語があり、候補にも全部出ていれば +0.5
  正解が空の発話    : 候補が空なら 1.0、何か書いたら −2.0
損失:
  群の中で報酬を標準化した値 A_k（平均 0）で、候補の対数尤度を重み付けする:  −Σ_k A_k · log p(候補_k | 音) ÷ K
  ＋ anchor × 正解の負の対数尤度（SFT）
  全候補が同じ報酬（例: 無音で全員が幻覚を書いた / 全員が正解）だと A_k は全部 0 になり、報酬の項は消える。
  その場合もアンカーの項で更新が入る（§4.3「空出力（即 EOS）の SFT アンカーを併用」）。

対数尤度は TDT 側（アプリが使う側）の損失から取る。エンコーダは 1 回だけ流し、候補の数だけ出力を複製する。
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import textnorm  # noqa: E402

R_EMPTY_OK, R_EMPTY_BAD, TERM_BONUS = 1.0, -2.0, 0.5


def reward(ref: str, hyp: str, terms: dict | None = None) -> float:
    ref_n, hyp_n = textnorm.normalize(ref), textnorm.normalize(hyp)
    if not ref_n:
        return R_EMPTY_OK if not hyp_n else R_EMPTY_BAD
    err, n = textnorm.cer_counts(ref_n, hyp_n)
    r = max(0.0, 1.0 - err / max(1, n))
    hits = textnorm.term_hits_v2(ref_n, hyp_n, terms)
    if hits and all(ok for _, ok in hits):
        r += TERM_BONUS
    return r


def advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """rewards: (B, K)。群（行）ごとに平均 0・標準偏差 1 にする。全部同じ報酬の群は 0。"""
    mu = rewards.mean(dim=1, keepdim=True)
    sd = rewards.std(dim=1, keepdim=True, unbiased=False)
    adv = (rewards - mu) / (sd + eps)
    return torch.where(sd > 1e-4, adv, torch.zeros_like(adv))


def nll_per_sample(model, enc, enc_len, Y, yl):
    """TDT の負の対数尤度を 1 件ずつ返す（形 (N,)）。enc は (N, D, T)。"""
    model._asr_per_sample = True
    try:
        dec, tlen, _ = model.decoder(targets=Y, target_length=yl)
        if not model.joint.fuse_loss_wer:
            joint = model.joint(encoder_outputs=enc, decoder_outputs=dec)
            out = model.loss(log_probs=joint, targets=Y, input_lengths=enc_len, target_lengths=tlen)
        else:
            out, *_ = model.joint(encoder_outputs=enc, decoder_outputs=dec, encoder_lengths=enc_len,
                                  transcripts=Y, transcript_lengths=yl, compute_wer=False)
    finally:
        model._asr_per_sample = False
        red = getattr(model, '_asr_loss_reduction', None)
        for obj in (model.loss, getattr(model.joint, 'loss', None)):  # 途中で例外が出ても reduction を戻す
            if obj is not None and red is not None:
                obj.reduction = red
    return out


def make_candidates(model, tok, views: list[list], refs: list[str], transcribe) -> list[list[str]]:
    """views[v][b] = 発話 b の v 番目の聞こえ方（numpy）。戻り値 cands[b] = [聞こえ方ごとの文字起こし…, 正解]。
    同じ文は 1 つにまとめない（K を全発話でそろえるため。同じ候補は同じ報酬になるだけ）。"""
    was = model.training
    hyps = [transcribe(model, v) for v in views]
    if was:
        model.train()
    return [[h[b] for h in hyps] + [refs[b]] for b in range(len(refs))]


def grpo_loss(model, batch, cands: list[list[str]], refs: list[str], tok, terms: dict | None = None,
              anchor: float = 1.0, clip: float = 2.0):
    """batch = (X, xl)（加工していない音）。cands[b] の最後は正解。戻り値 (損失, 記録用の数字)。"""
    X, xl = batch
    B, K = len(cands), len(cands[0])
    dev = X.device
    enc, enc_len = model.forward(input_signal=X, input_signal_length=xl)
    ids = [[tok.text_to_ids(c) if c else [] for c in row] for row in cands]
    # 暴走した長い候補（無音や日本語に延々と書く等）は、結合ネットワークの計算（発話 × 候補 × 時間 × 文字数）を膨らませて
    # VRAM を食い潰す。尤度を計算する長さは「正解の 1.5 倍＋10 トークン」までに切る（報酬は切る前の全文で付ける）
    for row in ids:
        cap = int(len(row[-1]) * 1.5) + 10
        for k in range(len(row) - 1):
            del row[k][cap:]
    L = max(1, max(len(i) for row in ids for i in row))
    Y = torch.zeros(B * K, L, dtype=torch.long, device=dev)
    yl = torch.zeros(B * K, dtype=torch.long, device=dev)
    for b, row in enumerate(ids):
        for k, i in enumerate(row):
            Y[b * K + k, :len(i)] = torch.tensor(i, dtype=torch.long, device=dev)
            yl[b * K + k] = len(i)
    nll = nll_per_sample(model, enc.repeat_interleave(K, dim=0), enc_len.repeat_interleave(K, dim=0), Y, yl).view(B, K)
    # 長い文ほど損失が大きいので、文字数（トークン数）＋1 で割って 1 トークンあたりにそろえる
    nll_tok = nll / (yl.view(B, K).float() + 1.0)
    R = torch.tensor([[reward(refs[b], c, terms) for c in cands[b]] for b in range(B)], device=dev, dtype=nll.dtype)
    A = advantages(R).clamp(-clip, clip)
    pg = (A * nll_tok).sum(dim=1).mean() / K          # −A·log p ＝ A·nll。良い候補は尤度を上げ、悪い候補は下げる
    sft = nll_tok[:, -1].mean()                        # 正解（最後の候補）のアンカー
    loss = pg + anchor * sft
    model_r = R[:, :-1]
    stats = {'reward_model': float(model_r.mean()), 'reward_best': float(model_r.max(dim=1).values.mean()),
             'groups_flat': float((A.abs().sum(dim=1) == 0).float().mean()),
             'halluc': float(((model_r == R_EMPTY_BAD).float().mean())), 'pg': float(pg.detach()), 'sft': float(sft.detach())}
    stats['_enc'] = (enc, enc_len)
    return loss, stats


def make_training_step(model, tok, terms: dict | None = None, anchor: float = 1.0, log_fn=print, log_every: int = 50):
    """Lightning の training_step の差し替え（Stage 3b）。バッチは通常の学習と同じ (音, 長さ, 正解, 長さ)。
    候補は同じ音を 2 通りに聞かせて作る（そのまま／SpecAugment と Dropout を掛けた状態）＋正解。CPU の追加の音響加工は無い。
    CTC 側は通常どおり正解で学習し続ける（アプリは CTC 側も照合に使うので、置き去りにしない）。"""
    state = {'n': 0, 'acc': {}}

    def decode(X, xl, noisy: bool) -> list[str]:
        was = model.training
        model.train(noisy)
        try:
            with torch.no_grad():
                enc, enc_len = model.forward(input_signal=X, input_signal_length=xl)
                hyps = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc.float(), encoded_lengths=enc_len,
                                                                       return_hypotheses=False)
        finally:
            model.train(was)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        return [h.text if hasattr(h, 'text') else str(h) for h in hyps]

    def training_step(batch, batch_idx):
        X, xl, Y, yl = batch
        refs = [tok.ids_to_text(Y[b, :int(yl[b])].tolist()) if int(yl[b]) else '' for b in range(X.shape[0])]
        h0, h1 = decode(X, xl, False), decode(X, xl, True)
        cands = [[h0[b], h1[b], refs[b]] for b in range(len(refs))]
        loss, st = grpo_loss(model, (X, xl), cands, refs, tok, terms, anchor=anchor)
        enc, enc_len = st.pop('_enc')  # エンコーダは 1 回だけ流す
        if model.ctc_loss_weight > 0:
            lp = model.ctc_decoder(encoder_output=enc)
            ctc = model.ctc_loss(log_probs=lp, targets=Y, input_lengths=enc_len, target_lengths=yl)
            loss = (1 - model.ctc_loss_weight) * loss + model.ctc_loss_weight * ctc
        state['n'] += 1
        for k, v in st.items():
            state['acc'][k] = state['acc'].get(k, 0.0) + v
        if state['n'] % log_every == 0:
            avg = {k: round(v / log_every, 3) for k, v in state['acc'].items()}
            state['acc'] = {}
            log_fn(f'🎯 報酬つき学習 step {state["n"]}: 報酬（いまの出力）{avg["reward_model"]} / 群が同点の割合 {avg["groups_flat"]} '
                   f'/ 無音で何か書いた割合 {avg["halluc"]} / pg {avg["pg"]} / 正解の手本 {avg["sft"]}')
        return {'loss': loss}

    return training_step
