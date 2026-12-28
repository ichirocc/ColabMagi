"""fixed-shape .tflite (1.5 s window, batch 1 and 4; fp32 / fp16 weights / int8 weights x int16 activations) of the
overlap detector (from mel) and CAM++ (from fbank), each checked against its float model on public mixed speech."""
import camfx, sys, glob, json, numpy as np, torch, litert_torch, onnx, onnx2torch, soundfile as sf
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "../../.."))
from asr.overlap.model import Detector, FromMel, Features
from litert_quantizer import quantizer, qtyping
from litert_quantizer.algorithm_manager import AlgorithmName
from ai_edge_litert.interpreter import Interpreter
# python make.py OUT DETECTOR.pt CAM_DIR AUDIO_GLOB: windows of two public voices laid over each other (calibration and check)
OUT, CAM = sys.argv[1], sys.argv[3]; SEC = 1.5; N = int(SEC * 16000)
wavs = sorted(glob.glob(sys.argv[4], recursive=True))
rs = np.random.RandomState(0)
def one():
    x, _ = sf.read(wavs[rs.randint(len(wavs))], dtype='float32'); s = rs.randint(0, max(1, len(x) - N)); x = x[s:s + N]
    return np.pad(x, (0, N - len(x)))
def clips(k):
    out = []
    for _ in range(k):
        a, b = one(), one(); cut = rs.randint(N // 4, N); b[:cut] = 0
        out.append(a + b * 10 ** (rs.uniform(-6, 6) / 20) if rs.rand() < 0.5 else a)
    return torch.tensor(np.stack(out).astype(np.float32))
mel = Features().eval()
def melx(w):
    with torch.no_grad(): return mel(w)
calib_w, check_w = clips(64), clips(32)

def run(path, xs):
    it = Interpreter(model_path=path); it.allocate_tensors(); i = it.get_input_details()[0]; outs = []
    for x in xs:
        v = x.numpy().astype(np.float32)
        if i['dtype'] != np.float32:
            sc, zp = i['quantization']; v = np.clip(np.round(v / sc + zp), -32768, 32767).astype(i['dtype'])
        it.set_tensor(i['index'], v); it.invoke(); o2 = []
        for o in sorted(it.get_output_details(), key=lambda o: o['name']):
            t = it.get_tensor(o['index'])
            if o['dtype'] != np.float32: sc, zp = o['quantization']; t = (t.astype(np.float32) - zp) * sc
            o2.append(t)
        outs.append(o2)
    return outs

def build(name, model, feat, B, report):
    xs = [feat(calib_w[i:i + B]) for i in range(0, len(calib_w), B)]
    ck = [feat(check_w[i:i + B]) for i in range(0, len(check_w), B)]
    f32 = f'{OUT}/{name}_b{B}_fp32.tflite'
    litert_torch.convert(model, (xs[0],)).export(f32)
    q = quantizer.Quantizer(f32); q.add_weight_only_config('.*', qtyping.TFLOperationName.ALL_SUPPORTED, 16, algorithm_key=AlgorithmName.FLOAT_CASTING)
    q.quantize().export_model(f'{OUT}/{name}_b{B}_fp16.tflite', overwrite=True)
    q = quantizer.Quantizer(f32); q.add_static_config('.*', qtyping.TFLOperationName.ALL_SUPPORTED, 16, 8)
    inn = list(Interpreter(model_path=f32).get_signature_runner().get_input_details())[0]
    cal = q.calibrate({'serving_default': [{inn: x.numpy()} for x in xs]})
    q.quantize(cal).export_model(f'{OUT}/{name}_b{B}_a16w8.tflite', overwrite=True)
    with torch.no_grad(): ref = [model(x) for x in ck]
    ref = [[r.numpy() for r in (o if isinstance(o, (tuple, list)) else [o])] for o in ref]
    for kind in ['fp32', 'fp16', 'a16w8']:
        p = f'{OUT}/{name}_b{B}_{kind}.tflite'
        try: got = run(p, ck); report.append((name, B, kind, report_fn(name, ref, got)))
        except Exception as e: report.append((name, B, kind, {'cpu_error': str(e)[:160]}))
        print(report[-1], flush=True)

def report_fn(name, ref, got):
    if name.startswith('detector'):
        # match by shape: count (B,T,4) act (B,T,3) change (B,T)
        def pick(o, last): return [a for a in o if a.shape[-1] == last and a.ndim == 3][0] if last else [a for a in o if a.ndim == 2][0]
        cr = np.concatenate([pick(o, 4) for o in ref]); cg = np.concatenate([pick(o, 4) for o in got])
        ar = np.concatenate([pick(o, 3) for o in ref]); ag = np.concatenate([pick(o, 3) for o in got])
        return dict(count_same=round(float((cr.argmax(-1) == cg.argmax(-1)).mean()), 4), act_maxdiff=round(float(np.abs(ar - ag).max()), 4),
                    count_maxdiff=round(float(np.abs(cr - cg).max()), 4))
    r = np.concatenate([o[0] for o in ref]).reshape(-1, 512 if ref[0][0].shape[-1] == 512 else ref[0][0].shape[-1])
    g = np.concatenate([o[0] for o in got]).reshape(r.shape)
    cos = (r * g).sum(1) / np.linalg.norm(r, axis=1) / np.linalg.norm(g, axis=1)
    return dict(cos_min=round(float(cos.min()), 5), cos_mean=round(float(cos.mean()), 5))

report = []; DET_NAME = 'detector_' + (sys.argv[5] if len(sys.argv) > 5 else 'gru_trial')
d = Detector(256, arch='gru'); d.load_state_dict(torch.load(sys.argv[2], map_location='cpu')); d.eval()
for B in (1, 4): build(DET_NAME, FromMel(d).eval(), melx, B, report)
# CAM++ from the sherpa-onnx copy of 3D-Speaker (Apache-2.0); input = 80 log-mel-like frames, mean taken off by the caller

# Kaldi's fbank as the app computes it (rtranslator-native Fbank: povey window, pre-emphasis 0.97, snip_edges = false, mel 20-8000 Hz),
# 150 frames for the 1.5 s window of speaker.rs (47 x 512 samples), the window's mean taken off
K_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
def k_mel():
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0); lo = mel(20.0); step = (mel(8000.0) - lo) / 81
    mm = mel(np.arange(256) * 16000 / 512); W = np.zeros((80, 256))
    for b in range(80):
        l, c, r = lo + b * step, lo + (b + 1) * step, lo + (b + 2) * step
        W[b] = np.where((mm <= l) | (mm >= r), 0, np.where(mm <= c, (mm - l) / (c - l), (r - mm) / (r - c)))
    return W
K_MEL = k_mel(); CAM_N = 47 * 512
def kaldi(p):
    n = len(p); frames = (n + 80) // 160
    idx = (np.arange(frames) * 160 + 80 - 200)[:, None] + np.arange(400)[None]
    idx = np.where(idx < 0, -idx - 1, idx); idx = np.where(idx >= n, 2 * n - 1 - idx, idx)
    x = p[idx].astype(np.float64); x -= x.mean(1, keepdims=True)
    y = x.copy(); y[:, 1:] = x[:, 1:] - 0.97 * x[:, :-1]; y[:, 0] = x[:, 0] - 0.97 * x[:, 0]
    S = np.fft.rfft(y * K_WIN, 512); P = (S.real ** 2 + S.imag ** 2)[:, :256]
    f = np.log(np.maximum(P @ K_MEL.T, np.finfo(np.float32).eps)).astype(np.float32)
    return f - f.mean(0, keepdims=True)
def fb(w):
    return torch.tensor(np.stack([kaldi(np.pad(x.numpy(), (0, CAM_N - x.shape[0]))) for x in w]))
for B in (1, 4): build('campplus', camfx.load(f'{CAM}/cam_b{B}.onnx'), fb, B, report)
json.dump(report, open(f'{OUT}/check.json', 'w'), indent=1, ensure_ascii=False)
