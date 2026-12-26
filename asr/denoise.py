"""聞き取りの前に雑音を減らす小さなモデル（DPDFNet-4、Ceva、Apache-2.0、https://huggingface.co/Ceva-IP/DPDFNet）を、10 ms ずつ動かす。

  python -m asr.denoise MODEL.onnx [秒]      速さを測る（作った音で。1 コア）

減らした音だけを聞かせると、聞き取りはかえって悪くなる。元の音と半分ずつ混ぜると、大きな雑音の中だけ良くなる（12-27）。減らしたあとの大きい所が、
元より 20 dB を超えて小さければ、声が無い（VOICE_DB）。1 回に渡すのは 10 ms 分の周波数と、前からの続き（state）だけなので、話している間に進められる。
"""
from __future__ import annotations

import sys
import time

import numpy as np

SR, N, HOP = 16000, 320, 160
LATE = 2 * N                # モデルの出す音は、4 コマ（40 ms）遅れている
SHARE, VOICE_DB = .5, -20.
WINDOW = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(N) + .5) / N) ** 2).astype(np.float32)      # vorbis


class Denoiser:
    def __init__(self, model: str, threads: int = 1):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.s = ort.InferenceSession(model, o, providers=['CPUExecutionProvider'])
        m = self.s.get_modelmeta().custom_metadata_map
        nums = lambda k: np.array(m[k].split(','), np.float32)  # noqa: E731
        self.first = np.zeros(int(m['state_size']), np.float32)
        erb, spec = nums('erb_norm_init'), nums('spec_norm_init')
        self.first[:len(erb)], self.first[len(erb):len(erb) + len(spec)] = erb, spec

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """雑音を減らした、同じ長さの音。"""
        pad = np.pad(x.astype(np.float32), (N // 2, LATE + N + HOP), mode='constant')
        out, state = np.zeros(len(pad) + N, np.float32), self.first
        for i in range(0, len(pad) - N + 1, HOP):
            f = np.fft.rfft(pad[i:i + N] * WINDOW)
            y, state = self.s.run(None, {'spec': np.stack([f.real, f.imag], -1)[None, None].astype(np.float32), 'state_in': state})
            out[i:i + N] += np.fft.irfft(y[0, 0, :, 0] + 1j * y[0, 0, :, 1], N).astype(np.float32) * WINDOW
        return out[LATE + N // 2:][:len(x)]


def loud(x: np.ndarray) -> float:
    """100 ms ごとの大きさのうち、大きいほうから 2 割の平均。"""
    r = np.sort([np.sqrt(np.mean(x[i:i + SR // 10] ** 2)) for i in range(0, max(1, len(x) - SR // 10), SR // 20)])
    return float(r[-max(1, len(r) // 5):].mean())


def for_asr(x: np.ndarray, clean: np.ndarray) -> np.ndarray | None:
    """聞き取りに渡す音。声が無ければ None。"""
    if 20 * np.log10((loud(clean) + 1e-6) / (loud(x) + 1e-6)) < VOICE_DB:
        return None
    return SHARE * clean + (1 - SHARE) * x


if __name__ == '__main__':
    sec = float(sys.argv[2]) if len(sys.argv) > 2 else 20.
    d, x = Denoiser(sys.argv[1]), np.random.default_rng(0).normal(0, .05, int(sec * SR)).astype(np.float32)
    d(x[:SR])
    t = time.time()
    d(x)
    t = time.time() - t
    print(f'{sec:.0f} 秒の音に {t:.2f} 秒（1 コア、10 ms あたり {1000 * t / sec / 100:.2f} ms、声の長さの {100 * t / sec:.0f}%）')
