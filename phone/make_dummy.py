"""速さだけを測るための、中身の無いモデルを作る。

  python phone/make_dummy.py PARAKEET_DIR PLAMO.gguf OUT

形と大きさと計算の量は本物と同じ。大きな重みは、その重みの先頭の小さな一片を繰り返したものに置き換えるので、よく縮む
（約 1 GB の取り込みが数 MB になる）。書き起こしや訳は意味をなさないので、正しさの試験には使えない。
"""
import shutil
import sys
from pathlib import Path

import gguf
import onnx

KEEP = 65536   # これより小さい重み（偏り・正規化・表）は本物のまま
UNIT = 8192    # 繰り返す一片のおよその大きさ


def tile(b: bytes, block: int) -> bytes:
    n = max(1, UNIT // block) * block
    return (b[:n] * (len(b) // n + 1))[:len(b)]


def main(src: str, plamo: str, out: str) -> None:
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        if f.suffix != '.onnx':
            if f.name == 'ctc_w.bin':
                (d / f.name).write_bytes(tile(f.read_bytes(), 4))
            else:
                shutil.copy(f, d / f.name)
            continue
        m = onnx.load(str(f))
        for t in m.graph.initializer:
            if len(t.raw_data) > KEEP:
                t.raw_data = tile(t.raw_data, 8)
        onnx.save(m, str(d / f.name))
    r = gguf.GGUFReader(plamo)
    data = bytearray(Path(plamo).read_bytes())
    for t in r.tensors:
        if t.n_bytes > KEEP:
            a = int(t.data_offset)
            b = a + int(t.n_bytes)
            data[a:b] = tile(bytes(data[a:b]), gguf.GGML_QUANT_SIZES[t.tensor_type][1])
    (d / 'plamo.gguf').write_bytes(data)


if __name__ == '__main__':
    main(*sys.argv[1:4])
