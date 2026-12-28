"""ベトナム語・ネパール語の聞き取りの、速さだけを測るための中身の無いモデルと音（phone/make_dummy.py と同じ考え方）。

  python phone/make_dummy_lang.py VIETASR_DIR PARAKEET_NE_DIR OUT     # OUT/vi, OUT/ne, OUT/5s.f32, OUT/10s.f32
"""
import array
import math
import shutil
import sys
from pathlib import Path

import onnx

from make_dummy import KEEP, tile


def copy(src: str, dst: Path, real: tuple[str, ...]) -> None:
    """real を名前に含むモデル（小さい部品）は本物のまま。"""
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        if f.suffix != '.onnx' or any(r in f.name for r in real):
            shutil.copy(f, dst)
            continue
        m = onnx.load(str(f))
        big = list(m.graph.initializer) + [a.t for n in m.graph.node if n.op_type == 'Constant' for a in n.attribute
                                           if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == onnx.TensorProto.FLOAT]   # 位置の表
        for t in big:
            if len(t.raw_data) > KEEP:
                t.raw_data = tile(t.raw_data, 8)
        onnx.save(m, str(dst / f.name))


def sound(secs: int) -> bytes:
    """both_bench と同じ作り物の音（16 kHz、float32）。"""
    tau, a = 2 * math.pi, array.array('f')
    for i in range(secs * 16000):
        t = i / 16000
        f0 = 140 + 30 * math.sin(t * 2.1)
        a.append((0.5 + 0.5 * math.sin(t * 3.7)) * (0.2 * math.sin(tau * f0 * t) + 0.1 * math.sin(tau * 2 * f0 * t) + 0.05 * math.sin(tau * 700 * t)))
    return a.tobytes()


if __name__ == '__main__':
    vi, ne, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    copy(vi, out / 'vi', ('decoder', 'joiner'))
    copy(ne, out / 'ne', ('joint',))
    for s in (5, 10):
        (out / f'{s}s.f32').write_bytes(sound(s))
