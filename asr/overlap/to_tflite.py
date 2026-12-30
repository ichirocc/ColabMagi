"""best.pt -> a plain .tflite (no ahead-of-time NPU compile, so no registration) for the phone's LiteRT.

  python -m asr.overlap.to_tflite BEST.pt OUT.tflite --arch conv|gru [--dim 256] [--seconds 4]

Input: log-mel (1, frames, 80) of a fixed window (4 s = 398 frames of 10 ms), computed by asr/overlap/model.Features
(Hann 400, hop 160, mel 20-8000 Hz, log(x + 1e-6)); output per 20 ms: count (4), activity (3), change (1).
Needs litert-torch (pip install litert-torch).
"""
import argparse, torch, litert_torch
from asr.overlap.model import Detector, FromMel, NFFT, HOP, MELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('best'); ap.add_argument('out'); ap.add_argument('--arch', default='conv')
    ap.add_argument('--dim', type=int, default=256); ap.add_argument('--seconds', type=float, default=4.0)
    a = ap.parse_args()
    d = Detector(a.dim, arch=a.arch); d.load_state_dict(torch.load(a.best, map_location='cpu')); d.eval()
    frames = (int(a.seconds * 16000) - NFFT) // HOP + 1
    litert_torch.convert(FromMel(d).eval(), (torch.randn(1, frames, MELS),)).export(a.out)
    print(a.out, frames, 'mel frames')


if __name__ == '__main__':
    main()
