"""アプリの実行部で動かした雑音を減らす前処理（rtranslator-native の src/denoise.rs）を、onnxruntime で動かしたもの（asr/denoise.py）と比べる。

  python -m asr.denoise_app MODEL IN.wav OUT.wav      OUT.wav が、IN.wav を asr/denoise.py に通した音と同じか（30 dB 以上）を確かめる
"""
import sys
import wave

import numpy as np

from asr import denoise

def read(path: str) -> np.ndarray:
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768


if __name__ == '__main__':
    x, got = read(sys.argv[2]), read(sys.argv[3])
    want = denoise.for_asr(x, denoise.Denoiser(sys.argv[1])(x))
    db = 10 * np.log10(np.sum(want ** 2) / np.sum((want - got) ** 2))
    print(f'onnxruntime との一致 {db:.0f} dB')
    assert db > 30
