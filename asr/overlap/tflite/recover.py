"""trial detector ONNX -> state dict (GRU gate order zrh -> rzn), checked against ONNX Runtime"""
import onnx, torch, sys, numpy as np
from onnx import numpy_helper as nh
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "../../.."))
from asr.overlap.model import Detector
src, out = sys.argv[1], sys.argv[2]
m = onnx.load(src); init = {i.name: torch.tensor(nh.to_array(i).copy()) for i in m.graph.initializer}
d = Detector(256, arch='gru'); sd = d.state_dict()
def re(w):
    H = w.shape[0] // 3
    return torch.cat([w[H:2*H], w[:H], w[2*H:]])
for k in sd:
    if k in init: sd[k] = init[k]
for l, (wi, wh, b) in enumerate([('onnx::GRU_349', 'onnx::GRU_350', 'onnx::GRU_351'), ('onnx::GRU_369', 'onnx::GRU_370', 'onnx::GRU_371')]):
    sd[f'gru.weight_ih_l{l}'] = re(init[wi][0]); sd[f'gru.weight_hh_l{l}'] = re(init[wh][0])
    bb = init[b][0]; sd[f'gru.bias_ih_l{l}'] = re(bb[:768]); sd[f'gru.bias_hh_l{l}'] = re(bb[768:])
for n, k in [('count', 'onnx::MatMul_372'), ('act', 'onnx::MatMul_373'), ('change', 'onnx::MatMul_374')]:
    sd[f'{n}.weight'] = init[k].T.contiguous()
d.load_state_dict(sd); d.eval(); torch.save(sd, out)
import onnxruntime as ort
s = ort.InferenceSession(src); x = np.random.RandomState(0).randn(1, 64000).astype(np.float32) * 0.1
ins = s.get_inputs(); print([i.name for i in ins], [o.name for o in s.get_outputs()])
ref = s.run(None, {ins[0].name: x})
with torch.no_grad(): got = d(torch.tensor(x))
got = got if isinstance(got, (tuple, list)) else [got]
for r, g in zip(ref, got): print(r.shape, tuple(g.shape), float(np.abs(r - g.numpy()).max()))
