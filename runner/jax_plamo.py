"""PLaMo 3 Translate 0.8B の LoRA 学習と翻訳を JAX だけで行う部品（Kaggle の TPU 用。CPU・GPU でも同じ式で動く）。

なぜ PyTorch/XLA ではなく JAX か（2026-12-22）: TPU は順番待ちが 1 日以上あり、動いてから部品の相性で止まると取り返しがつかない。
JAX は TPU の標準の道具で、同じ式を手元の CPU で最後まで確かめられる。モデルは公開の modeling_plamo.py（81cf269）と同じ計算で、
tests/test_jax_plamo.py が本家（transformers）と訳・損失が一致することを確かめる。

形の決まり:
  base  … 固定の重み。層の重みは 16 層ぶんを先頭の軸に積む（lax.scan で回し、コンパイルを速くする）
  lora  … {'qkv': (A, B), 'o': (A, B), 'up': (A, B), 'down': (A, B)}。A = [層, r, 入力]、B = [層, 出力, r]（PEFT と同じ向き）
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

EPS, PATTERN = 1e-6, 8
THETA, THETA_LOCAL, ROPE_FACTOR, ROPE_ORIG = 1000000.0, 10000.0, 256.0, 4096


def configure(layers=16, d=1536, heads=16, hd=128, ff=6144, vocab=107520) -> None:
    """モデルの大きさ。既定は PLaMo 3 Translate 0.8B（試験のときだけ小さくする）。"""
    global N_LAYERS, D, HEADS, HD, FF, VOCAB, MODS, FULL
    N_LAYERS, D, HEADS, HD, FF, VOCAB = layers, d, heads, hd, ff, vocab
    MODS = {  # 名前: (PEFT の名前, 入力の次元, 出力の次元)
        'qkv': ('mixer.qkv_proj', D, HEADS * HD + 2 * HD), 'o': ('mixer.o_proj', HEADS * HD, D),
        'up': ('mlp.gate_up_proj', D, 2 * FF), 'down': ('mlp.down_proj', FF, D)}
    FULL = np.array([(i + 1) % PATTERN == 0 for i in range(N_LAYERS)], np.int32)  # 1 = 全体を見る層


configure()
NORMS = {'q_norm': 'mixer.q_norm', 'k_norm': 'mixer.k_norm', 'n1': 'pre_mixer_norm', 'n2': 'post_mixer_norm',
         'n3': 'pre_mlp_norm', 'n4': 'post_mlp_norm'}
OFFSET = {'q_norm': 1.0, 'k_norm': 1.0, 'n1': 1.0, 'n2': 1.0 / 5, 'n3': 1.0, 'n4': 1.0 / (5 ** 1.5)}


# ---------------------------------------------------------------- 重みの読み書き

def _read_safetensors(path: str) -> dict:
    """bfloat16 も読める最小の読み手（numpy だけ。値は bf16 のまま ml_dtypes で持つ）。"""
    import json
    import ml_dtypes
    kinds = {'BF16': ml_dtypes.bfloat16, 'F16': np.float16, 'F32': np.float32}
    with open(path, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        head = json.loads(f.read(n))
    data = np.memmap(path, mode='r', offset=8 + n)
    out = {}
    for k, v in head.items():
        if k == '__metadata__':
            continue
        a, b = v['data_offsets']
        out[k] = np.frombuffer(data[a:b], dtype=kinds[v['dtype']]).reshape(v['shape'])
    return out


def load_base(path: str, dtype=jnp.bfloat16) -> dict:
    t = _read_safetensors(path)
    cast = lambda a: np.asarray(a).astype(dtype)
    base = {'embed': cast(t['model.embed_tokens.weight']), 'head': cast(t['lm_head.weight']), 'norm': cast(t['model.norm.weight'])}
    for m, (name, n_in, n_out) in MODS.items():
        w = np.stack([cast(t[f'model.layers.layers.{i}.{name}.weight']) for i in range(N_LAYERS)])
        assert w.shape == (N_LAYERS, n_out, n_in), (m, w.shape)
        base[m] = w
    for m, name in NORMS.items():
        base[m] = np.stack([cast(t[f'model.layers.layers.{i}.{name}.weight']) for i in range(N_LAYERS)])
    return base


GGUF = {'qkv': 'attn_qkv.weight', 'o': 'attn_output.weight', 'up': 'ffn_up.weight', 'down': 'ffn_down.weight', 'q_norm': 'attn_q_norm.weight',
        'k_norm': 'attn_k_norm.weight', 'n1': 'attn_norm.weight', 'n2': 'post_attention_norm', 'n3': 'ffn_norm.weight', 'n4': 'post_ffw_norm'}


def load_base_gguf(path: str, dtype=jnp.bfloat16) -> dict:
    """スマホのアプリが使う GGUF（Q4_K_M など）を、圧縮を解いた重みとして読む。llama.cpp の変換は正規化の重みに 1 などを足して書くので引いて戻す。"""
    import gguf
    t = {x.name: x for x in gguf.GGUFReader(path).tensors}
    get = lambda n, off=0.0: (gguf.quants.dequantize(t[n].data, t[n].tensor_type).astype(np.float32) - off).astype(dtype)
    out = {'embed': get('token_embd.weight'), 'head': get('output.weight'), 'norm': get('output_norm.weight', 1.0)}
    for m, name in GGUF.items():
        out[m] = np.stack([get(f'blk.{i}.{name}', OFFSET.get(m, 0.0)) for i in range(N_LAYERS)])
    return out


def lora_init(seed: int, r: int = 32) -> dict:
    """PEFT の初期値と同じ: A = kaiming_uniform(a=√5) = U(-1/√入力, 1/√入力)、B = 0。"""
    rng = np.random.default_rng(seed)
    return {m: (rng.uniform(-1 / math.sqrt(n_in), 1 / math.sqrt(n_in), (N_LAYERS, r, n_in)).astype(np.float32),
                np.zeros((N_LAYERS, n_out, r), np.float32)) for m, (_, n_in, n_out) in MODS.items()}


def lora_keys():
    for m, (name, _, _) in MODS.items():
        for i in range(N_LAYERS):
            for j, ab in enumerate('AB'):
                yield m, i, j, f'base_model.model.model.layers.layers.{i}.{name}.lora_{ab}.weight'


def lora_load(path: str) -> dict:
    t = _read_safetensors(path)
    out = {m: [[None] * N_LAYERS, [None] * N_LAYERS] for m in MODS}
    n = 0
    for m, i, j, k in lora_keys():
        out[m][j][i] = np.asarray(t[k]).astype(np.float32)
        n += 1
    assert n == len(t), f'知らない重みがあります: {sorted(set(t) - {k for *_, k in lora_keys()})[:3]}'
    return {m: (np.stack(a), np.stack(b)) for m, (a, b) in out.items()}


def lora_save(lora: dict, out_dir: str, cfg_from: str | None = None, r: int = 32, alpha: int = 64) -> None:
    """PEFT のアダプターと同じ形で書く（adapter_model.safetensors と adapter_config.json）。"""
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    head, blobs, pos = {'__metadata__': {'format': 'pt'}}, [], 0
    for m, i, j, k in sorted(lora_keys(), key=lambda x: x[3]):
        a = np.ascontiguousarray(np.asarray(lora[m][j][i], dtype=np.float32))
        head[k] = {'dtype': 'F32', 'shape': list(a.shape), 'data_offsets': [pos, pos + a.nbytes]}
        blobs.append(a.tobytes())
        pos += a.nbytes
    h = json.dumps(head).encode()
    h += b' ' * (-len(h) % 8)
    with open(os.path.join(out_dir, 'adapter_model.safetensors'), 'wb') as f:
        f.write(len(h).to_bytes(8, 'little') + h + b''.join(blobs))
    cfg = json.load(open(cfg_from, encoding='utf-8')) if cfg_from else {
        'base_model_name_or_path': 'pfnet/plamo-3-translate-0.8b', 'bias': 'none', 'fan_in_fan_out': False, 'inference_mode': True,
        'init_lora_weights': True, 'lora_dropout': 0.05, 'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
        'target_modules': [v[0].split('.')[1] for v in MODS.values()], 'use_dora': False, 'use_rslora': False}
    cfg.update(r=r, lora_alpha=alpha)
    with open(os.path.join(out_dir, 'adapter_config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- 計算

def rope_tables(length: int) -> np.ndarray:
    """[2, 長さ, 2(cos/sin), HD]。0 = 近くだけ見る層（普通の RoPE）、1 = 全体を見る層（YaRN。倍率こみ）。"""
    def one(theta, yarn):
        freq = theta ** (np.arange(0, HD, 2, dtype=np.float32) / HD)
        inv, conc = 1.0 / freq, 1.0
        if yarn:
            d_h = HD // 2
            low = d_h * math.log(ROPE_ORIG / (32.0 * 2 * math.pi)) / math.log(theta)
            high = d_h * math.log(ROPE_ORIG / (1.0 * 2 * math.pi)) / math.log(theta)
            mask = 1 - np.clip((np.arange(d_h, dtype=np.float32) - low) / (high - low), 0, 1)
            inv = (1.0 / (ROPE_FACTOR * freq)) * (1.0 - mask) + (1.0 / freq) * mask
            conc = 0.1 * math.log(ROPE_FACTOR) + 1.0
        emb = np.outer(np.arange(length, dtype=np.float32), inv.astype(np.float32))
        emb = np.concatenate([emb, emb], -1)
        return np.stack([np.cos(emb) * conc, np.sin(emb) * conc], 1)
    return np.stack([one(THETA_LOCAL, False), one(THETA, True)]).astype(np.float32)


def _rms(x, w, offset):
    y = x.astype(jnp.float32)
    y = (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + EPS)).astype(x.dtype)
    return (offset + w).astype(x.dtype) * y


def _rot(x, cs):
    """x [B, T, H, HD]、cs [B, T, 2, HD]（位置ごとの cos/sin）。"""
    c, s = cs[:, :, None, 0].astype(x.dtype), cs[:, :, None, 1].astype(x.dtype)
    a, b = jnp.split(x, 2, -1)
    return x * c + jnp.concatenate([-b, a], -1) * s


def _lin(x, w, ab, scale, key, p):
    """W x + scale·B(A(dropout(x)))。key が None なら dropout なし。"""
    y = x @ w.T
    if ab is None:
        return y
    a, b = ab
    if key is not None:
        x = jnp.where(jax.random.bernoulli(key, 1 - p, x.shape), x / (1 - p), 0).astype(x.dtype)
    return y + scale.astype(x.dtype) * ((x @ a.T.astype(x.dtype)) @ b.T.astype(x.dtype))


def _block(h, w, ab, scale, cs, mask, key, p, kv=None, at=None):
    """1 層。kv = (k, v) の控え [B, 全長, HD] を渡すと、at の位置へ書き込みながら計算する。"""
    ks = jax.random.split(key, 4) if key is not None else [None] * 4
    B, T, _ = h.shape
    x = _rms(h, w['n1'], OFFSET['n1'])
    qkv = _lin(x, w['qkv'], ab and ab['qkv'], scale, ks[0], p)
    q = _rot(_rms(qkv[..., :HEADS * HD].reshape(B, T, HEADS, HD), w['q_norm'], 1.0), cs)
    k = _rot(_rms(qkv[..., None, HEADS * HD:-HD], w['k_norm'], 1.0), cs)[:, :, 0]
    v = qkv[..., -HD:]
    if kv is not None:
        k = jax.lax.dynamic_update_slice(kv[0], k, (0, at, 0))
        v = jax.lax.dynamic_update_slice(kv[1], v, (0, at, 0))
        kv = (k, v)
    s = jnp.einsum('bthd,bmd->bhtm', q, k).astype(jnp.float32) / math.sqrt(HD)
    s = jax.nn.softmax(jnp.where(mask[:, None], s, -1e30), -1).astype(h.dtype)
    a = jnp.einsum('bhtm,bmd->bthd', s, v).reshape(B, T, HEADS * HD)
    h = h + _rms(_lin(a, w['o'], ab and ab['o'], scale, ks[1], p), w['n2'], OFFSET['n2'])
    x = _rms(h, w['n3'], OFFSET['n3'])
    g, u = jnp.split(_lin(x, w['up'], ab and ab['up'], scale, ks[2], p), 2, -1)
    h = h + _rms(_lin(jax.nn.silu(g) * u, w['down'], ab and ab['down'], scale, ks[3], p), w['n4'], OFFSET['n4'])
    return h, kv


LAYER_KEYS = ['qkv', 'o', 'up', 'down', *NORMS]


def hidden(base, lora, scale, ids, cs, mask, key=None, p=0.0, noise=None, remat=''):
    """最後の正規化までの隠れ状態。ids [B, T]、cs [2, B, T, 2, HD]、mask [B, T, T]（見てよい所が真）。
    remat = 学習で途中の値をどこまで残すか。'' = 全部残す（速い・メモリを使う）、'dots' = 掛け算の結果だけ、'full' = 残さず計算し直す。"""
    h = base['embed'][ids]
    if noise is not None:
        h = h + noise.astype(h.dtype)
    keys = jax.random.split(key, N_LAYERS) if key is not None else None

    def body(h, xs):
        w, ab, full, k = xs
        return _block(h, w, ab, scale, cs[full], mask, k, p)[0], None
    xs = ({k: base[k] for k in LAYER_KEYS}, lora, jnp.asarray(FULL), keys)
    pol = {'dots': jax.checkpoint_policies.dots_with_no_batch_dims_saveable, 'full': None}
    h, _ = jax.lax.scan(jax.checkpoint(body, policy=pol[remat]) if remat else body, h, xs)
    return _rms(h, base['norm'], 1.0)


def logits(base, h):
    """語ごとの点。重みが 16 ビットでも、足し算の結果は 32 ビットで持つ（16 ビットのままだと点の刻みが 0.1 ほどになり、近い語どうしの順番が変わる）。"""
    return jnp.matmul(h, base['head'].T, preferred_element_type=jnp.float32)


def token_nll(base, h, targets, chunk: int = 0):
    """各位置の次の語の負の対数確率 [B, T]。語彙が大きいので、必要なら区切って計算する。"""
    def f(args):
        x, t = args
        lg = logits(base, x)
        return jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, t[..., None], -1)[..., 0]
    if not chunk:
        return f((h, targets))
    B, T, d = h.shape
    n = T // chunk
    out = jax.lax.map(jax.checkpoint(f), (h.reshape(B, n, chunk, d).swapaxes(0, 1), targets.reshape(B, n, chunk).swapaxes(0, 1)))
    return out.swapaxes(0, 1).reshape(B, T)


# ---------------------------------------------------------------- 詰め合わせ（長さの違う文を 1 本の決まった長さに詰める）

def pack(rows: list, length: int, per_batch: int, rng, group: int = 1, max_groups: int = 0) -> list:
    """rows = [(ids, n_prompt), ...] を、長さ length の列 per_batch 本ずつの束にする。
    戻り値: 束のリスト。1 束 = {'ids', 'tgt', 'w', 'seg', 'pos', 'slen', 'row'}（どれも [per_batch, length]）。
    w = 訳の語だけ 1（学習で数える所）。seg = 何番目の文か（0 = 詰め物）。文どうしは互いに見えない。row = 束の中での通し番号 + 1
    （rows の番号は束の外の一覧 b['rows'] で引く）。group = 2 なら rows を 2 つ組（正しい訳・誤った訳）とみなし、同じ束に入れて並び順も保つ。
    max_groups = 1 束に入れる組の上限。rng があれば組の順番を混ぜる。文は切らない（length より長い文は呼び出し側で除く）。"""
    order = list(range(len(rows) // group))
    if rng is not None:
        rng.shuffle(order)
    batches = []
    cur, items = [0] * per_batch, []  # 列ごとの埋まった長さ、(列, 始まり, rows の番号)

    def flush():
        z = {k: np.zeros((per_batch, length), np.int32) for k in ('ids', 'tgt', 'seg', 'pos', 'slen', 'row')}
        z['w'] = np.zeros((per_batch, length), np.float32)
        for s, (b, at, i) in enumerate(items, 1):
            ids, np_ = rows[i]
            n = len(ids)
            z['ids'][b, at:at + n] = ids
            z['tgt'][b, at:at + n - 1] = ids[1:]
            z['w'][b, at + np_ - 1:at + n - 1] = 1.0
            z['seg'][b, at:at + n] = z['row'][b, at:at + n] = s
            z['pos'][b, at:at + n] = np.arange(n)
            z['slen'][b, at:at + n] = n
        z['rows'] = [i for _, _, i in items]
        batches.append(z)

    def place(g):
        c, out = list(cur), []
        for i in range(g * group, g * group + group):
            n = len(rows[i][0])
            assert n <= length, (n, length)
            room = [b for b in range(per_batch) if c[b] + n <= length]
            if not room:
                return None
            b = max(room, key=lambda b: c[b])  # いちばん埋まっている列へ入れる（すき間を減らす）
            out.append((b, c[b], i))
            c[b] += n
        return c, out

    for g in order:
        p = None if max_groups and len(items) >= max_groups * group else place(g)
        if p is None:
            flush()
            cur, items = [0] * per_batch, []
            p = place(g)
            assert p, '1 つの束に入りません'
        cur = p[0]
        items += p[1]
    if items:
        flush()
    return batches


def pack_ctx(b, ropes):
    """束から、位置ごとの cos/sin と「見てよい所」を作る。"""
    cs = ropes[:, b['pos']]  # [2, B, T, 2, HD]
    seg = b['seg']
    T = seg.shape[1]
    mask = (seg[:, :, None] == seg[:, None, :]) & (seg[:, :, None] > 0) & jnp.tril(jnp.ones((T, T), bool))[None]
    # 詰め物の行は自分だけを見る（softmax が 0 で割れないように）
    return cs, mask | jnp.eye(T, dtype=bool)[None]


def pack_nll(base, lora, scale, ropes, b, key=None, p=0.0, neft=0.0, remat='', chunk=0):
    """束の各位置の負の対数確率 [B, T] （数えるのは b['w'] が 1 の所）。neft = NEFTune の強さ（文の長さごとに HF と同じ大きさ）。"""
    cs, mask = pack_ctx(b, ropes)
    noise = None
    if key is not None:
        key, k2 = jax.random.split(key)
        mag = neft / jnp.sqrt(jnp.maximum(b['slen'], 1).astype(jnp.float32) * D)
        noise = jax.random.uniform(k2, (*b['ids'].shape, D), jnp.float32, -1, 1) * mag[..., None]
    h = hidden(base, lora, scale, b['ids'], cs, mask, key, p, noise, remat)
    return token_nll(base, h, b['tgt'], chunk)


def pack_kl(base, lora, ref, scale, ropes, b, remat='', chunk: int = 128):
    """束の各位置での、重み ref の確率からの離れ方 KL(ref ‖ lora) [B, T]。「変えたくない文」を、もとの訳し方のまま保つための損失に使う。"""
    cs, mask = pack_ctx(b, ropes)
    new = hidden(base, lora, scale, b['ids'], cs, mask, remat=remat)
    old = jax.lax.stop_gradient(hidden(base, ref, scale, b['ids'], cs, mask))

    def f(hs):
        q, p = (jax.nn.log_softmax(logits(base, h), -1) for h in hs)
        return (jnp.exp(p) * (p - q)).sum(-1)
    B, T, d = new.shape
    cut = lambda h: h.reshape(B, T // chunk, chunk, d).swapaxes(0, 1)  # 語彙が大きいので区切って計算する
    return jax.lax.map(jax.checkpoint(f), (cut(new), cut(old))).swapaxes(0, 1).reshape(B, T)


def row_logp(nll, b, n: int):
    """束の中の文ごとの、訳の語の平均の対数確率 [n] と、文があるか [n]。n = 束に入る文の数の上限。"""
    ix = jnp.where(b['w'] > 0, b['row'], 0).ravel()
    tot = jax.ops.segment_sum((nll * b['w']).ravel(), ix, n + 1)[1:]
    cnt = jax.ops.segment_sum(b['w'].ravel(), ix, n + 1)[1:]
    return -tot / jnp.maximum(cnt, 1), cnt > 0


def cpo_loss(nll, b, n_pairs: int, beta, nll_w):
    """対照選好最適化（CPO）: −log σ(β·(正しい訳の平均対数確率 − 誤った訳の平均対数確率)) ＋ nll_w × 正しい訳の損失。パイプラインの Phase 3 と同じ式。
    束は pack(group=2) のもの（文の並びは 正・誤・正・誤…）。戻り値 (損失, (正しい訳を選んだ組の数, 組の数))。"""
    lp, has = row_logp(nll, b, 2 * n_pairs)
    c, r, on = lp[0::2], lp[1::2], has[0::2]
    n = jnp.maximum(on.sum(), 1)
    loss = ((-jax.nn.log_sigmoid(beta * (c - r)) - nll_w * c) * on).sum() / n
    return loss, (((c > r) & on).sum(), on.sum())


def lora_mix(parts: list, r: int = 32) -> tuple:
    """parts = [(重み, 割合), ...]。それぞれの追加学習が足す行列を割合どおりに足し、大きさ r の LoRA に戻す（特異値分解）。
    戻り値 (重み, 残った割合)。割合の合計が 1 でなくてもよい（1 未満 = 全体を弱める）。"""
    if len(parts) == 1:
        l, w = parts[0]
        return {m: (a, b * np.float32(w)) for m, (a, b) in l.items()}, 1.0
    out, kept, full = {}, 0.0, 0.0
    for m in parts[0][0]:
        A, B = [], []
        for i in range(N_LAYERS):
            a = np.concatenate([np.asarray(l[m][0][i], np.float32) for l, _ in parts])
            b = np.concatenate([np.asarray(l[m][1][i], np.float32) * np.float32(w) for l, w in parts], 1)
            qa, ra = np.linalg.qr(a.T)
            qb, rb = np.linalg.qr(b)
            u, s, vt = np.linalg.svd(rb @ ra.T)
            kept, full = kept + float((s[:r] ** 2).sum()), full + float((s ** 2).sum())
            q = np.sqrt(s[:r])
            A.append((q[:, None] * vt[:r]) @ qa.T)
            B.append(qb @ (u[:, :r] * q))
        out[m] = (np.stack(A).astype(np.float32), np.stack(B).astype(np.float32))
    return out, kept / max(full, 1e-30)


# ---------------------------------------------------------------- 翻訳（貪欲・控えつき）

def left_pad(prompts: list, length: int, pad: int = 3) -> tuple:
    ids = np.full((len(prompts), length), pad, np.int32)
    n = np.array([len(p) for p in prompts], np.int32)
    for i, p in enumerate(prompts):
        ids[i, length - len(p):] = p
    return ids, n


def generate(base, lora, scale, ropes, ids, n, stops, max_new: int, key=None, temp=0.0, top_p=1.0):
    """左詰めの入力 ids [B, P]（実際の長さ n）から max_new 語まで訳す。戻り値 [B, max_new]（止めた後は -1）。
    key と temp を渡すと抽選（top_p つき）、なければ一番確率の高い語。"""
    B, P = ids.shape
    total = P + max_new
    dt = base['embed'].dtype
    first = P - n  # 詰め物の数
    pos = jnp.maximum(jnp.arange(P)[None] - first[:, None], 0)
    real = jnp.arange(total)[None] >= first[:, None]  # 詰め物は誰からも見えない
    mask = (jnp.arange(total)[None, None] <= jnp.arange(P)[None, :, None]) & real[:, None]
    mask = mask | (jnp.arange(total)[None, None] == jnp.arange(P)[None, :, None])
    empty = (jnp.zeros((N_LAYERS, B, total, HD), dt), jnp.zeros((N_LAYERS, B, total, HD), dt))
    w = {k: base[k] for k in LAYER_KEYS}

    def run(h, cs, mask, kv, at):
        def body(h, xs):
            wl, ab, full, k, v = xs
            h, kv2 = _block(h, wl, ab, scale, cs[full], mask, None, 0.0, (k, v), at)
            return h, kv2
        h, kv = jax.lax.scan(body, h, (w, lora, jnp.asarray(FULL), kv[0], kv[1]))
        return logits(base, _rms(h[:, -1], base['norm'], 1.0)), kv

    def choose(lg, t):
        if key is None or temp <= 0:
            return jnp.argmax(lg, -1).astype(jnp.int32)
        lg = lg / temp
        top, ix = jax.lax.top_k(lg, 64)
        pr = jax.nn.softmax(top, -1)
        top = jnp.where(jnp.cumsum(pr, -1) - pr < top_p, top, -1e30)
        c = jax.random.categorical(jax.random.fold_in(key, t), top, -1)
        return jnp.take_along_axis(ix, c[:, None], -1)[:, 0].astype(jnp.int32)

    lg, kv = run(base['embed'][ids], ropes[:, pos], mask, empty, 0)
    tok = choose(lg, 0)
    is_stop = lambda t: jnp.any(t[:, None] == stops[None], -1)
    out = jnp.full((B, max_new), -1, jnp.int32)
    done = is_stop(tok)
    out = out.at[:, 0].set(jnp.where(done, -1, tok))

    def cond(s):
        t, _, done, _, _ = s
        return (t < max_new) & ~jnp.all(done)

    def step(s):
        t, tok, done, out, kv = s
        at = P + t - 1
        m = (jnp.arange(total)[None, None] <= at) & real[:, None]
        lg, kv = run(base['embed'][tok][:, None], ropes[:, (n + t - 1)[:, None]], m, kv, at)
        nx = choose(lg, t)
        done2 = done | is_stop(nx)
        out = out.at[:, t].set(jnp.where(done2, -1, nx))
        return t + 1, jnp.where(done2, stops[0], nx), done2, out, kv
    return jax.lax.while_loop(cond, step, (1, tok, done, out, kv))[3]


# ---------------------------------------------------------------- 学習

def lr_at(step, total, warm, min_rate=0.1):
    """学習率の倍率: warm まで直線で上げ、その後は余弦で min_rate まで下げる（HF の cosine_with_min_lr と同じ）。step は 0 から。"""
    s = step.astype(jnp.float32)
    prog = jnp.clip((s - warm) / jnp.maximum(1.0, total - warm), 0, 1)
    cos = min_rate + (1 - min_rate) * 0.5 * (1 + jnp.cos(math.pi * prog))
    return jnp.where(s < warm, (s + 1) / jnp.maximum(1.0, warm), cos)


def adamw_init(lora):
    z = jax.tree.map(lambda a: jnp.zeros_like(a), lora)
    return {'m': z, 'v': jax.tree.map(lambda a: jnp.zeros_like(a), lora), 'n': jnp.zeros((), jnp.int32)}


def adamw(lora, grads, opt, lr_a, lr_b, wd, clip, b1=0.9, b2=0.999, eps=1e-8, on=1.0):
    """AdamW。A と B で学習率を分ける（LoRA+）。on = 0 のときは何も変えない（束が尽きた条件を待たせるため）。"""
    gn = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads)))
    c = jnp.minimum(1.0, clip / (gn + 1e-6))
    n = opt['n'] + (on > 0).astype(jnp.int32)
    t = jnp.maximum(n, 1).astype(jnp.float32)
    new_l, new_m, new_v = {}, {}, {}
    for k in lora:
        for j, lr in ((0, lr_a), (1, lr_b)):
            g = grads[k][j].astype(jnp.float32) * c
            m = b1 * opt['m'][k][j] + (1 - b1) * g
            v = b2 * opt['v'][k][j] + (1 - b2) * g * g
            w = lora[k][j]
            w2 = w * (1 - lr * wd) - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
            keep = lambda new, old: jnp.where(on > 0, new, old)
            new_l.setdefault(k, []).append(keep(w2, w))
            new_m.setdefault(k, []).append(keep(m, opt['m'][k][j]))
            new_v.setdefault(k, []).append(keep(v, opt['v'][k][j]))
    tup = lambda d: {k: tuple(v) for k, v in d.items()}
    return tup(new_l), {'m': tup(new_m), 'v': tup(new_v), 'n': n}, gn
