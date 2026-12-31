"""PLaMo 3 translate 0.8B (+ LoRA in llama.cpp GGUF) -> Gemma 3 text checkpoint with the same math (for the LiteRT / Google Tensor export)."""
import sys, json, math, os
import numpy as np, torch
from safetensors.torch import load_file, save_file
src, lora, out = sys.argv[1], sys.argv[2], sys.argv[3]
keep = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None   # e.g. 0,7 = a 2-layer model (one local, one global) for a quick compile check
os.makedirs(out, exist_ok=True)
t = {k: v.float() for k, v in load_file(src + '/model.safetensors').items()}
cfg = json.load(open(src + '/config.json'))
L, D, H, HD, FF = cfg['num_hidden_layers'], cfg['hidden_size'], cfg['num_attention_heads'], cfg['head_dim'], cfg['intermediate_size']
delta = {}
if lora != 'none':
    import gguf
    r = gguf.GGUFReader(lora)
    alpha = float(r.fields['adapter.lora.alpha'].parts[-1][0])
    ts = {x.name: torch.from_numpy(np.array(x.data, dtype=np.float32)) for x in r.tensors}
    names = {'attn_qkv': 'mixer.qkv_proj', 'attn_output': 'mixer.o_proj', 'ffn_up': 'mlp.gate_up_proj', 'ffn_down': 'mlp.down_proj'}
    for k in ts:
        if not k.endswith('.lora_a'):
            continue
        a, b = ts[k], ts[k[:-1] + 'b']            # a [r, in], b [out, r]
        rank = a.shape[0]
        blk, mod = k.split('.')[1], k.split('.')[2]
        delta[f'model.layers.layers.{blk}.{names[mod]}.weight'] = (b @ a) * (alpha / rank)
for k, d in delta.items():
    assert t[k].shape == d.shape, (k, t[k].shape, d.shape)
    t[k] = t[k] + d
OFF = {'pre_mixer_norm': ('input_layernorm', 1.0), 'post_mixer_norm': ('post_attention_layernorm', 1 / 5),
       'pre_mlp_norm': ('pre_feedforward_layernorm', 1.0), 'post_mlp_norm': ('post_feedforward_layernorm', 1 / 5 ** 1.5)}
g = {'model.embed_tokens.weight': t['model.embed_tokens.weight'] / math.sqrt(D),   # Gemma multiplies by sqrt(D)
     'model.norm.weight': t['model.norm.weight'], 'lm_head.weight': t['lm_head.weight']}
for i in range(L):
    p, q = f'model.layers.layers.{i}.', f'model.layers.{i}.'
    qkv = t[p + 'mixer.qkv_proj.weight']
    g[q + 'self_attn.q_proj.weight'] = qkv[:H * HD]
    g[q + 'self_attn.k_proj.weight'] = qkv[H * HD:H * HD + HD]
    g[q + 'self_attn.v_proj.weight'] = qkv[H * HD + HD:]
    g[q + 'self_attn.o_proj.weight'] = t[p + 'mixer.o_proj.weight']
    g[q + 'self_attn.q_norm.weight'] = t[p + 'mixer.q_norm.weight']
    g[q + 'self_attn.k_norm.weight'] = t[p + 'mixer.k_norm.weight']
    gu = t[p + 'mlp.gate_up_proj.weight']
    g[q + 'mlp.gate_proj.weight'], g[q + 'mlp.up_proj.weight'] = gu[:FF], gu[FF:]
    g[q + 'mlp.down_proj.weight'] = t[p + 'mlp.down_proj.weight']
    for a, (b, off) in OFF.items():
        g[q + b + '.weight'] = t[p + a + '.weight'] + (off - 1.0)   # PLaMo (off + w) == Gemma (1 + w')
left = [k for k in t if not any(s in k for s in ('qkv_proj', 'o_proj', 'q_norm', 'k_norm', 'gate_up', 'down_proj', '_norm.weight', 'embed', 'lm_head', 'model.norm'))]
assert not left, left
P = 8
types = ['full_attention' if (i + 1) % P == 0 else 'sliding_attention' for i in range(L)]
gc = {'architectures': ['Gemma3ForCausalLM'], 'model_type': 'gemma3_text', 'vocab_size': cfg['vocab_size'], 'hidden_size': D,
      'intermediate_size': FF, 'num_hidden_layers': L, 'num_attention_heads': H, 'num_key_value_heads': cfg['num_key_value_heads'],
      'head_dim': HD, 'hidden_activation': 'silu', 'max_position_embeddings': 32768, 'rms_norm_eps': cfg['rms_norm_eps'],
      'bos_token_id': 1, 'eos_token_id': 1, 'pad_token_id': 3, 'tie_word_embeddings': False, 'attention_bias': False,
      'attention_dropout': 0.0, 'query_pre_attn_scalar': HD, 'sliding_window': cfg['window_size'], 'layer_types': types,
      'final_logit_softcapping': None, 'attn_logit_softcapping': None, 'use_bidirectional_attention': False,
      'rope_parameters': {**cfg['rope_parameters'], 'truncate': False}, 'torch_dtype': 'float32'}
# truncate at the top: transformers 5 YaRN reads config.rope_parameters.get('truncate', True) and misses the per-layer-type value
# (global layers then drift: logit diff 0.52 instead of 0.00014)
if keep:
    g = {k: v for k, v in g.items() if not k.startswith('model.layers.')} | {
        k.replace(f'model.layers.{o}.', f'model.layers.{n}.'): v for n, o in enumerate(keep) for k, v in g.items() if k.startswith(f'model.layers.{o}.')}
    gc['num_hidden_layers'], gc['layer_types'] = len(keep), [types[o] for o in keep]
json.dump(gc, open(out + '/config.json', 'w'), indent=1)
save_file({k: v.contiguous() for k, v in g.items()}, out + '/model.safetensors')
print('ok', len(g), 'lora deltas', len(delta))
