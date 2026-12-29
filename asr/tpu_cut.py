"""Cut a .tflite down to the operators [a, b) of its first subgraph, with their tensors and constants, to find which
operator makes the G5 compiler fail on a model whose every operator the TPU takes.

  python asr/tpu_cut.py model.tflite out_dir name:a-b [name:a-b@1 ...]   # writes out_dir/name.tflite (@1: of the second subgraph)
  python asr/tpu_cut.py model.tflite --list a b [subgraph]               # the operators a..b with their tensors

Inputs of a cut: the tensors it reads that are made outside it (constants stay constants). Outputs: the tensors it
makes that are read outside it, or by nobody.
"""
from __future__ import annotations

import copy
import os
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S

NAMES = {v: k for k, v in S.BuiltinOperator.__dict__.items() if not k.startswith('_')}


def load(path: str):
    with open(path, 'rb') as f:
        raw = f.read()
    m = S.ModelT.InitFromPackedBuf(raw, 0)
    for b in m.buffers:   # big exports keep their constants after the flatbuffer, by offset and size: brought inside
        if b.size and b.offset > 1:
            b.data, b.offset, b.size = np.frombuffer(raw, np.uint8, b.size, b.offset), 0, 0
    return m


def op_name(m, o) -> str:
    c = m.operatorCodes[o.opcodeIndex]
    return NAMES.get(max(c.builtinCode, c.deprecatedBuiltinCode), '?')


def is_const(m, g, t: int) -> bool:
    d = m.buffers[g.tensors[t].buffer].data
    return d is not None and len(d) > 0


def cut(m, a: int, b: int, sub: int = 0) -> bytes:
    g = m.subgraphs[sub]
    ops = g.operators[a:b]
    if any(op_name(m, o) == 'STABLEHLO_COMPOSITE' for o in ops):
        raise SystemExit(f'operators {a}..{b - 1} hold a composite operator: its own subgraph would not come along')
    made = {int(t) for o in ops for t in o.outputs}
    read = [int(t) for o in ops for t in o.inputs if t >= 0]
    ins: list[int] = []
    for t in read:
        if t not in made and not is_const(m, g, t) and t not in ins:
            ins.append(t)
    later = {int(t) for o in g.operators[b:] for t in o.inputs} | {int(t) for t in g.outputs}
    outs = [int(t) for o in ops for t in o.outputs if int(t) in later or int(t) not in set(read)]
    keep: list[int] = []
    for t in ins + read + sorted(made):
        if t not in keep:
            keep.append(t)
    at = {t: i for i, t in enumerate(keep)}
    n = S.ModelT()
    n.version, n.description, n.operatorCodes = m.version, f'operators {a}..{b - 1}', m.operatorCodes
    n.buffers = [S.BufferT()]   # buffer 0: the empty one, by the format's rule
    sg = S.SubGraphT()
    sg.name, sg.tensors, sg.operators = 'main', [], []
    for t in keep:
        nt = copy.copy(g.tensors[t])
        if is_const(m, g, t):
            n.buffers.append(m.buffers[g.tensors[t].buffer])
            nt.buffer = len(n.buffers) - 1
        else:
            nt.buffer = 0
        sg.tensors.append(nt)
    for o in ops:
        no = copy.copy(o)
        no.inputs = [at[int(t)] if t >= 0 else -1 for t in o.inputs]
        no.outputs = [at[int(t)] for t in o.outputs]
        sg.operators.append(no)
    sg.inputs, sg.outputs = [at[t] for t in ins], [at[t] for t in outs]
    n.subgraphs = [sg]
    sd = S.SignatureDefT()
    sd.signatureKey, sd.subgraphIndex, sd.inputs, sd.outputs = 'serving_default', 0, [], []
    for kind, ts, to in (('in', ins, sd.inputs), ('out', outs, sd.outputs)):
        for i, t in enumerate(ts):
            x = S.TensorMapT()
            x.name, x.tensorIndex = f'{kind}{i}', at[t]
            to.append(x)
    n.signatureDefs = [sd]
    fb = flatbuffers.Builder(1 << 20)
    fb.Finish(n.Pack(fb), b'TFL3')
    return bytes(fb.Output())


def listing(m, a: int, b: int, sub: int = 0) -> None:
    g = m.subgraphs[sub]
    types = {v: k for k, v in S.TensorType.__dict__.items() if not k.startswith('_')}
    for k in range(a, min(b, len(g.operators))):
        o = g.operators[k]
        d = lambda t: 'none' if t < 0 else f"{'c' if is_const(m, g, t) else 't'}{t}:{types[g.tensors[t].type][:3]}{[int(x) for x in g.tensors[t].shape]}"
        print(k, op_name(m, o), [d(t) for t in o.inputs], '->', [d(t) for t in o.outputs])


def main() -> int:
    m = load(sys.argv[1])
    if sys.argv[2] == '--list':
        listing(m, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 0)
        return 0
    os.makedirs(sys.argv[2], exist_ok=True)
    for spec in sys.argv[3:]:
        name, r = spec.split(':')
        r, _, sub = r.partition('@')
        a, b = (int(x) for x in r.split('-'))
        data = cut(m, a, b, int(sub or 0))
        with open(f'{sys.argv[2]}/{name}.tflite', 'wb') as f:
            f.write(data)
        g = m.subgraphs[int(sub or 0)]
        print(name, f'operators {a}..{b - 1}', sorted({op_name(m, o) for o in g.operators[a:b]}), len(data) >> 10, 'KB', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
