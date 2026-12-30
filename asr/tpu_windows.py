"""Long sounds through the 10 s encoder in overlapping windows (the rule the app is to use), outputs stitched.
win.py <list of names> <out dir>   (run from the data folder: features*.log, fx/)"""
import sys, os, glob, numpy as np
from ai_edge_litert.interpreter import Interpreter
T, MIN_OV, D = 1000, int(os.environ.get('MIN_OV', '400')), 1024

def starts(F):
    if F <= T: return [0]
    n = -(-(F - MIN_OV) // (T - MIN_OV))
    last = -(-(F - T) // 8) * 8
    return [last * i // (n - 1) // 8 * 8 for i in range(n)]

def seams(st, F):
    return [0] + [(st[i - 1] + T + st[i]) // 2 // 8 for i in range(1, len(st))] + [(F - 1) // 8 + 1]

if __name__ == '__main__':
    names, out = [l.strip() for l in open(sys.argv[1]) if l.strip()], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    F = {}
    for f in glob.glob('features*.log'):
        for l in open(f, encoding='utf-8'):
            p = l.rstrip('\n').split('\t')
            if p[0] == 'fixed': F[p[1]] = int(p[2])
    it = Interpreter(model_path=os.environ.get('MODEL', 'w8dq.tflite'), num_threads=2)
    run = it.get_signature_runner('enc10')
    for n in names:
        if os.path.exists(f'{out}/{n}.enc.f32'): continue
        x = np.fromfile(f'fx/{n}.features.f32', dtype='<f4').reshape(-1, 80)
        st = starts(F[n]); sm = seams(st, F[n])
        full = np.zeros((sm[-1], D), '<f4')
        for i, s in enumerate(st):
            w = np.zeros((1, T, 80), 'f4'); m = np.zeros((1, T), 'f4'); k = min(T, F[n] - s)
            w[0, :k] = x[s:s + k]; m[0, :k] = 1
            y = list(run(features=w, mask=m).values())[0][0]
            full[sm[i]:sm[i + 1]] = y[sm[i] - s // 8: sm[i + 1] - s // 8]
        full.tofile(f'{out}/{n}.enc.f32.part'); os.rename(f'{out}/{n}.enc.f32.part', f'{out}/{n}.enc.f32')
        print(n, F[n], st, sm, flush=True)
