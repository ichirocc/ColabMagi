"""訳の良さの採点モデル MetricX-24（Google の公開モデル・Apache-2.0・hybrid-large）を JAX で動かす。TPU で何万文も採点するため。

点は「誤りの大きさ」（0 = 誤りなし 〜 25）。原文・訳・人の訳を並べて読ませ、デコーダーの 1 語目の、決まった語（250089）の値が点になる。
訳を作る力はない（採点だけ）。自分の訳の中から、人の訳に意味の近いものを選ぶのに使う（tpu_train.py の rank）。
計算は mT5（large）そのもの: 前置き RMSNorm・相対位置・gated-gelu。PyTorch 版と同じ点になることを tests/test_jax_metricx.py で確かめる。
"""
from __future__ import annotations

import math
import os

import jax
import jax.numpy as jnp
import numpy as np

REPO, REV = 'google/metricx-24-hybrid-large-v2p6-bfloat16', 'febb720e29a059df2e8af3ffd71dcdc9e0a24910'
SPM = 'https://huggingface.co/google/mt5-xl/resolve/main/spiece.model'
SCORE_ID = 250089  # <extra_id_10>
BUCKETS = (64, 128, 256, 512)
HEADS, REL_N, REL_MAX, EPS = 16, 32, 128, 1e-6


def text(src: str, hyp: str, ref: str) -> str:
    return f'source: {src} candidate: {hyp} reference: {ref}'


def text_qe(src: str, hyp: str) -> str:
    """正解の訳がないとき（hybrid のモデルは両方の形で学んでいる）。"""
    return f'source: {src} candidate: {hyp}'


def load(path: str, dtype=jnp.bfloat16) -> dict:
    """pytorch_model.bin → 層を重ねた配列の辞書（numpy）。使わないもの（出力の表のうち点の語以外）は捨てる。"""
    import torch
    sd = torch.load(path, map_location='cpu', weights_only=True, mmap=True)

    def get(k: str):
        t = sd[k]
        if dtype == jnp.bfloat16:
            return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.dtype(jnp.bfloat16))
        return t.to(torch.float32).numpy()
    n = 1 + max(int(k.split('.')[2]) for k in sd if k.startswith('encoder.block.'))
    stack = lambda f: np.stack([get(f.format(i)) for i in range(n)])
    ATT = ('q', 'k', 'v', 'o')

    def side(name: str, ff: int) -> dict:
        b = name + '.block.{}.layer.'
        out = {x: stack(b + f'0.SelfAttention.{x}.weight') for x in ATT}
        out['ln'] = stack(b + '0.layer_norm.weight')
        out.update({y: stack(b + f'{ff}.DenseReluDense.{x}.weight') for x, y in (('wi_0', 'up'), ('wi_1', 'gate'), ('wo', 'down'))}, fln=stack(b + f'{ff}.layer_norm.weight'))
        if ff == 2:
            out.update({'c' + x: stack(b + f'1.EncDecAttention.{x}.weight') for x in ATT}, cln=stack(b + '1.layer_norm.weight'))
        return out
    return {'embed': get('shared.weight' if 'shared.weight' in sd else 'encoder.embed_tokens.weight'), 'enc': side('encoder', 1), 'dec': side('decoder', 2),
            'rel': get('encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight'),
            'enc_ln': get('encoder.final_layer_norm.weight'), 'dec_ln': get('decoder.final_layer_norm.weight'), 'head': np.array(get('lm_head.weight')[SCORE_ID])}


def _rms(x, w):
    f = x.astype(jnp.float32)
    return (f * jax.lax.rsqrt((f * f).mean(-1, keepdims=True) + EPS) * w.astype(jnp.float32)).astype(x.dtype)


def _attend(q, k, v, o, x, mem, bias):
    """x [B, Q, D] から mem [B, K, D] を見る。bias は足し込む値（相対位置と、見えない所の −∞）。mT5 は大きさで割らない。"""
    B, Q, D = x.shape
    cut = lambda y: y.reshape(B, y.shape[1], HEADS, D // HEADS).transpose(0, 2, 1, 3)
    s = (cut(x @ q.T) @ cut(mem @ k.T).swapaxes(2, 3)).astype(jnp.float32) + bias
    y = jax.nn.softmax(s, -1).astype(x.dtype) @ cut(mem @ v.T)
    return y.transpose(0, 2, 1, 3).reshape(B, Q, D) @ o.T


def _ff(w, x):
    h = _rms(x, w['fln'])
    return x + (jax.nn.gelu(h @ w['up'].T, approximate=True) * (h @ w['gate'].T)) @ w['down'].T


def _rel(T: int):
    """相対位置の区分 [T, T]（mT5 の双方向の決まり）。"""
    d = np.arange(T)[None] - np.arange(T)[:, None]
    half, exact, a = REL_N // 2, REL_N // 4, np.abs(d)
    far = exact + (np.log(np.maximum(a, 1) / exact) / math.log(REL_MAX / exact) * (half - exact)).astype(np.int64)
    return (d > 0) * half + np.where(a < exact, a, np.minimum(far, half - 1))


def score(p: dict, ids, n):
    """ids [B, T]（右詰め物は 0）、n = 実際の長さ [B]。戻り値 = 点 [B]（0 〜 25、小さいほど良い）。"""
    T = ids.shape[1]
    hide = jnp.where(jnp.arange(T)[None] < n[:, None], 0.0, -1e9)[:, None, None]  # [B, 1, 1, T]
    near = p['rel'].astype(jnp.float32)[_rel(T)].transpose(2, 0, 1)[None] + hide
    x = p['embed'][ids]

    def enc(x, w):
        h = _rms(x, w['ln'])
        return _ff(w, x + _attend(w['q'], w['k'], w['v'], w['o'], h, h, near)), None
    x, _ = jax.lax.scan(enc, x, p['enc'])
    mem = _rms(x, p['enc_ln'])

    def dec(y, w):
        y = y + _rms(y, w['ln']) @ w['v'].T @ w['o'].T  # 1 語だけなので、自分への注意は自分の値そのもの
        y = y + _attend(w['cq'], w['ck'], w['cv'], w['co'], _rms(y, w['cln']), mem, hide)
        return _ff(w, y), None
    y, _ = jax.lax.scan(dec, jnp.broadcast_to(p['embed'][0], (ids.shape[0], 1, x.shape[2])), p['dec'])
    return jnp.clip((_rms(y, p['dec_ln'])[:, 0].astype(jnp.float32) * p['head'].astype(jnp.float32)).sum(-1), 0, 25)


class Tokens:
    def __init__(self, path: str):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=path)

    def __call__(self, src: str, hyp: str, ref: str) -> list:
        return self.sp.encode(text(src, hyp, ref))[:BUCKETS[-1]]


def batches(rows: list, size: int = 64) -> list:
    """語の番号の列 → [(元の位置, ids, n)]。長さの近いものどうしでまとめる。"""
    out, by = [], {}
    for i, r in enumerate(rows):
        by.setdefault(next(b for b in BUCKETS if b >= len(r)), []).append(i)
    for b, ix in sorted(by.items()):
        m = max(8, size * 128 // max(b, 128))
        for k in range(0, len(ix), m):
            part = ix[k:k + m]
            ids = np.zeros((m, b), np.int32)
            for j, i in enumerate(part):
                ids[j, :len(rows[i])] = rows[i]
            out.append((part, ids, np.array([len(rows[i]) for i in part] + [1] * (m - len(part)), np.int32)))
    return out


def fetch(folder: str, download) -> tuple:
    """重みと語の表を取ってくる（download(url, 置き場所) は tpu_train.py のもの）。"""
    return (download(f'https://huggingface.co/{REPO}/resolve/{REV}/pytorch_model.bin', os.path.join(folder, 'pytorch_model.bin')),
            download(SPM, os.path.join(folder, 'spiece.model')))
