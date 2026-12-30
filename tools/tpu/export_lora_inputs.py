"""export_hf --target=npu with the LoRA matrices as run-time inputs of prefill and decode.
usage: python export_lora_inputs.py <rank> <export_hf args...>
Inputs per layer i: lora_a_{i}_{m} [rank, in], lora_b_{i}_{m} [out, rank] (B already times alpha/rank),
m in qkv (rows q,k,v), o, gu (rows gate,up), down. All-zero inputs give the base model.
LORA_BMM=1: the same inputs and results, the products written as batch matmuls (a second form to try on the TPU)."""
import os, sys, re, runpy, torch
BMM = os.environ.get('LORA_BMM') == '1'   # the two products as batch matmuls of two run-time tensors (as attention has them), not as fully connected layers whose weights are run-time inputs
def mm(x, w):   # x [..., in] times w [in, out]
    if not BMM: return torch.matmul(x, w)
    if x.dim() == 2: return torch.matmul(x.unsqueeze(0), w.unsqueeze(0)).squeeze(0)
    return torch.matmul(x, w.reshape((1,) * (x.dim() - 2) + tuple(w.shape)))
RANK = int(sys.argv[1]); sys.argv = [sys.argv[0]] + sys.argv[2:]
from litert_torch.generative.export_hf.core.split_cache import exportable_module as em
HOLD, XA = {}, {}
GROUP = {'q_proj': 'qkv', 'k_proj': 'qkv', 'v_proj': 'qkv', 'o_proj': 'o', 'gate_proj': 'gu', 'up_proj': 'gu', 'down_proj': 'down'}
_orig_linear = torch.nn.Linear.forward
def linear_forward(self, x):
    y = _orig_linear(self, x)
    t = getattr(self, '_lora', None)
    if t is not None and HOLD:
        key, r0, r1 = t
        c = XA.get(key)
        if c is None or c[0] is not x:
            c = (x, mm(x, HOLD['a_' + key].transpose(0, 1))); XA[key] = c
        y = y + mm(c[1], HOLD['b_' + key][r0:r1].transpose(0, 1))
    return y
torch.nn.Linear.forward = linear_forward
def tag(model):
    shapes = {}
    for n, m in model.named_modules():
        g = re.search(r'layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)$', n)
        if g is None or not isinstance(m, torch.nn.Linear) or g.group(2) not in GROUP: continue
        key = f'{g.group(1)}_{GROUP[g.group(2)]}'; o, i = m.weight.shape
        r0 = shapes.get(key, (0, i))[0]; m._lora = (key, r0, r0 + o); shapes[key] = (r0 + o, i)
    return shapes
def patch(cls, with_logits):
    orig_samples = cls.get_sample_inputs
    def forward(self, embeddings, pos_emb, mask, kv_cache, lora):
        HOLD.clear(); XA.clear(); HOLD.update(lora)
        try:
            inputs = self.adapt_inputs(embeddings, pos_emb, mask, kv_cache); inputs |= self.attention_kwargs()
            output = self.model(**inputs)
        finally:
            HOLD.clear(); XA.clear()
        ret = self.post_process_kv_cache(output.past_key_values)
        if with_logits: ret['logits'] = output.logits.to(torch.float32)
        return ret
    def get_sample_inputs(self, model_config, **kw):
        out = orig_samples(self, model_config, **kw); lo = {}
        for k, (o, i) in sorted(tag(self.model).items()):
            lo['a_' + k] = torch.zeros((RANK, i)); lo['b_' + k] = torch.zeros((o, RANK))
        print('LORA INPUTS', len(lo), flush=True)
        return {k: ({**inp, 'lora': dict(lo)}, dyn) for k, (inp, dyn) in out.items()}
    cls.forward, cls.get_sample_inputs = forward, get_sample_inputs
patch(em.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill, False)
patch(em.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate, True)
runpy.run_module('litert_torch.generative.export_hf', run_name='__main__')
