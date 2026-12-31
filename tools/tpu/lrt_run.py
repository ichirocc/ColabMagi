"""Run the exported split-cache .tflite set on CPU (LiteRT) and translate the comparison sentences greedily.
LRT_SENTENCES = path of the tab-separated sentence list (direction, sentence)."""
import sys, time, numpy as np
sys.path.insert(0, '/tmp/cm/pipeline'); sys.path.insert(0, '/tmp/cm/tools')
from ai_edge_litert import interpreter as I
d, out = sys.argv[1].rstrip('/') + '/', sys.argv[2]
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
T = 128
def runners(f, threads=4):
    it = I.Interpreter(d + f, num_threads=threads)
    return {s: it.get_signature_runner(s) for s in it.get_signature_list()}
import glob, os
mf = os.path.basename(glob.glob(d + 'model*.tflite')[0]); ef = os.path.basename(glob.glob(d + 'embedder*.tflite')[0])
aux, emb, mdl = runners('auxiliary.tflite'), runners(ef), runners(mf)
NL = 16
class LM:
    def __init__(s):
        s.k = {f'kv_cache_k_{i}': np.zeros((1, 1, 1024, 128), np.float32) for i in range(NL)}
        s.v = {f'kv_cache_v_{i}': np.zeros((1, 1, 128, 1024), np.float32) for i in range(NL)}
    def step(s, ids, p, kind):
        n = len(ids); L = T if kind == 'prefill' else 1
        tok = np.zeros((1, L), np.int32); tok[0, :n] = ids
        pos = (p + np.arange(L)).astype(np.int32)
        valid = (np.arange(L) < n)[None]
        sfx = f'_{T}' if kind == 'prefill' else ''
        rope = aux[f'{kind}_rope{sfx}'](input_pos=pos)
        mask = aux[f'{kind}_mask{sfx}'](input_tokens=tok, time_step=np.array(p, np.int32), valid_mask=valid)
        e = emb[f'{kind}_embedder{sfx}'](token_ids=tok)['embeddings']
        o = mdl[f'{kind}{sfx}' if kind == 'prefill' else 'decode'](embeddings=e, **s.k, **s.v, **mask, **rope)
        sl = {k: v for k, v in o.items() if k.startswith('kv_slice')}
        upd = aux[f'{kind}_cache_update{sfx}'](input_pos=pos, valid_mask=valid, **s.k, **s.v, **sl)
        for k, v in upd.items():
            (s.k if '_k_' in k else s.v)[k] = v
        return o.get('logits')
def translate(ids, stops, max_new=128):
    lm = LM(); p = 0
    body, last = ids[:-1], ids[-1]
    for i in range(0, len(body), T):
        lm.step(body[i:i + T], p, 'prefill'); p += len(body[i:i + T])
    res, t = [], last
    for _ in range(max_new):
        lg = lm.step([t], p, 'decode'); p += 1
        t = int(lg[0, -1].argmax())
        if t in stops: break
        res.append(t)
    return res
if __name__ == '__main__':
    import reboot_v2_pipeline as P
    from phone_gap_cpu import Llama
    tk = Llama('/tmp/plamo/q4km.gguf', None, seqs=1, ctx_per_seq=256)
    rows = [l.rstrip('\n').split('\t') for l in open(os.environ['LRT_SENTENCES'], encoding='utf-8') if l.strip()][:lim]
    f = open(out, 'w', encoding='utf-8'); t0 = time.time(); ntok = 0
    for dd, s in rows:
        ids = tk.tokenize(P._app_prompt(dd.split('-')[0], dd.split('-')[1], s, None, ()))
        r = translate(ids, tk.stop); ntok += len(r) + 1
        f.write(f'{dd}\t{s}\t{tk.detok(r).split(chr(10))[0].strip()}\n'); f.flush()
    print('done', len(rows), f'{time.time() - t0:.0f}s', ntok, 'tokens out')
