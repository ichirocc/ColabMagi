"""Rewrite parts of a .tflite that the G5 compiler does not take into equal ones it does (found with asr/tpu_cut.py).

  python asr/tpu_patch.py in.tflite out.tflite repeat_fc [more ...]

gather:   GATHER_ND of a 1-D tensor by constant indices [..., 1]  ->  GATHER (axis 0) by the same indices [...]
          (the same values; no tensor of five dimensions is left)
softplus: where(log(1 + exp(x)) == inf, x, log(1 + exp(x)))       ->  relu(x) + log(1 + exp(-|x|))
          (the same function; no comparison, no boolean tensor, and no overflow at any precision)
repeat_*: one tensor concatenated with itself n times (each frame repeated n times: reshape [T,1,C] -> [T,1,1,C],
          concatenation of n copies -> [T,n,1,C], reshape -> [T*n,1,C]) written another way with the same values:
  repeat_mul     the concatenation alone becomes a product with ones of shape [1,n,1,1]
  repeat_gather  the three become one GATHER of the frames by constant indices 0,0,..,1,1,..
  repeat_resize  reshape [1,T,1,C] -> RESIZE_NEAREST_NEIGHBOR to [T*n,1] -> reshape
  repeat_fc      transpose [C,1,T] -> FULLY_CONNECTED by a constant 0/1 matrix [T*n,T] -> transpose
fcrt_*:   FULLY_CONNECTED whose weights are not constants but come at run time (x times W transposed, no bias; an
          adapter given as inputs), in every subgraph, written as a batch matmul of two run-time tensors [1,rows,in]:
  fcrt_bmm       W transposed by a TRANSPOSE, then BATCH_MATMUL
  fcrt_adj       BATCH_MATMUL with its own switch for the transposed right side (adj_y), no TRANSPOSE
same:     nothing (the file read and written back), to tell a refused rewrite from a refused re-writing of the file
fp16:     the constant float weights of FULLY_CONNECTED / CONV_2D / DEPTHWISE_CONV_2D kept in 16 bits, each read through
          a DEQUANTIZE (the form of the encoders that compile; the TPU computes in 16 bits anyway; half the file)
w8, w8dq: the constant 16-bit weights of FULLY_CONNECTED (read through a DEQUANTIZE) in 8 bits, one scale per output
          row, no zero point: a quarter of 32 bits, half of 16 (the form the translation model compiles in)
  w8             the operator reads the 8-bit weights itself (dynamic range: a CPU also rounds the input to 8 bits)
  w8dq           through the DEQUANTIZE as before: only the weights are rounded
unshare:  a constant of 4 KB or more that several operators read gets a copy for each reader
pad_*:    CONCATENATION of a tensor with constant zeros along the last axis (more channels, all zero) written another way:
  pad_pad        PAD by zeros at the end of the last axis
  pad_fc         FULLY_CONNECTED by a constant 0/1 matrix [C + p, C] (nothing of the shape is left for the compiler to see through)
slice_fc: SLICE that keeps a run of channels (last axis only) of a tensor [T,1,C] made by an ADD (the places where the
          model narrows between stacks, not the splits inside a layer) written as a FULLY_CONNECTED by a constant 0/1
          matrix [C', C]
ext:      the constants of 1 KB or more are written after the flatbuffer, found by offset and size (as the converter
          writes big models), not inside it. Not a rewrite: only where the bytes are
"""
from __future__ import annotations

import copy
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S

B = S.BuiltinOperator


def load(path: str):
    with open(path, 'rb') as f:
        raw = f.read()
    m = S.ModelT.InitFromPackedBuf(raw, 0)
    for b in m.buffers:   # big exports keep their constants after the flatbuffer, by offset and size: brought inside
        if b.size and b.offset > 1:
            b.data, b.offset, b.size = np.frombuffer(raw, np.uint8, b.size, b.offset), 0, 0
    return m


def save(m, path: str, outside: int = 0) -> None:
    """outside: constants of this many bytes or more go after the flatbuffer, each at a multiple of 64 (0: all inside)."""
    def pack() -> bytes:
        fb = flatbuffers.Builder(1 << 20)
        fb.Finish(m.Pack(fb), b'TFL3')
        return bytes(fb.Output())
    put = []
    for b in m.buffers if outside else []:
        if b.data is not None and len(b.data) >= outside:
            put.append((b, np.asarray(b.data, np.uint8)))
            b.data, b.offset, b.size = None, 2, len(b.data)   # the place comes below: any value above 1 takes the same room
    head = pack()
    at = len(head)
    for b, d in put:
        b.offset = at = at + -at % 64
        at += len(d)
    if put:
        first, head = len(head), pack()
        assert len(head) == first
    with open(path, 'wb') as f:
        f.write(head)
        for b, d in put:
            f.write(bytes(b.offset - f.tell()))
            f.write(d.tobytes())


def code_of(m, o) -> int:
    c = m.operatorCodes[o.opcodeIndex]
    return max(c.builtinCode, c.deprecatedBuiltinCode)


def opcode(m, builtin: int) -> int:
    for i, c in enumerate(m.operatorCodes):
        if max(c.builtinCode, c.deprecatedBuiltinCode) == builtin:
            return i
    c = S.OperatorCodeT()
    c.builtinCode, c.deprecatedBuiltinCode, c.version = builtin, min(builtin, 127), 1
    m.operatorCodes.append(c)
    return len(m.operatorCodes) - 1


def tensor_like(g, t: int, name: str) -> int:
    n = copy.copy(g.tensors[t])
    n.name, n.buffer = name.encode(), 0
    g.tensors.append(n)
    return len(g.tensors) - 1


def const(m, g, value: np.ndarray, name: str) -> int:
    b = S.BufferT()
    b.data = np.frombuffer(value.tobytes(), np.uint8)
    m.buffers.append(b)
    t = S.TensorT()
    t.shape, t.type, t.buffer, t.name = list(value.shape), S.TensorType.FLOAT32, len(m.buffers) - 1, name.encode()
    g.tensors.append(t)
    return len(g.tensors) - 1


def gather(m) -> int:
    g, n, done = m.subgraphs[0], 0, set()
    to = opcode(m, B.GATHER)
    for o in g.operators:
        if code_of(m, o) != B.GATHER_ND:
            continue
        params, idx = g.tensors[o.inputs[0]], g.tensors[o.inputs[1]]
        data = m.buffers[idx.buffer].data
        if len(params.shape) != 1 or data is None or len(data) == 0:
            continue
        if int(o.inputs[1]) not in done:   # layers of one size share the indices
            if idx.shape[-1] != 1:
                continue
            idx.shape = list(idx.shape[:-1])
            idx.shapeSignature = None
            done.add(int(o.inputs[1]))
        opt = S.GatherOptionsT()
        opt.axis, opt.batchDims = 0, 0
        o.opcodeIndex, o.builtinOptionsType, o.builtinOptions = to, S.BuiltinOptions.GatherOptions, opt
        n += 1
    return n


def softplus(m) -> int:
    g, n = m.subgraphs[0], 0
    made = {int(t): k for k, o in enumerate(g.operators) for t in o.outputs}
    used: dict[int, int] = {}
    for o in g.operators:
        for t in o.inputs:
            used[int(t)] = used.get(int(t), 0) + 1
    first = lambda code: next(o for o in g.operators if code_of(m, o) == code)
    add_like, mul_like = first(B.ADD), first(B.MUL)
    add, mul, relu, abs_ = opcode(m, B.ADD), opcode(m, B.MUL), opcode(m, B.RELU), opcode(m, B.ABS)
    minus = const(m, g, np.array(-1.0, np.float32), 'tpu_patch/minus_one')
    before: dict[int, list] = {}   # operators to put in front of the one at this place
    for k, sel in enumerate(g.operators):
        if code_of(m, sel) != B.SELECT:
            continue
        cond, x, lg = (int(t) for t in sel.inputs)
        eq = g.operators[made.get(cond, -1)] if cond in made else None
        log = g.operators[made.get(lg, -1)] if lg in made else None
        if eq is None or log is None or code_of(m, eq) != B.EQUAL or code_of(m, log) != B.LOG or int(eq.inputs[0]) != lg:
            continue
        plus = g.operators[made.get(int(log.inputs[0]), -1)]
        exp = g.operators[made.get(int(plus.inputs[0]), -1)] if code_of(m, plus) == B.ADD else None
        if exp is None or code_of(m, exp) != B.EXP or int(exp.inputs[0]) != x:
            continue
        # every tensor in between must be this pattern's own
        if used.get(cond) != 1 or used.get(lg) != 2 or used.get(int(log.inputs[0])) != 1 or used.get(int(plus.inputs[0])) != 1:
            continue
        a, neg, r = tensor_like(g, x, f'tpu_patch/abs_{n}'), tensor_like(g, x, f'tpu_patch/neg_{n}'), tensor_like(g, x, f'tpu_patch/relu_{n}')
        o_abs = S.OperatorT()
        o_abs.opcodeIndex, o_abs.inputs, o_abs.outputs = abs_, [x], [a]
        o_neg = copy.copy(mul_like)
        o_neg.opcodeIndex, o_neg.inputs, o_neg.outputs = mul, [a, minus], [neg]
        before[made[int(plus.inputs[0])]] = [o_abs, o_neg]
        exp.inputs = [neg]
        # the comparison's place: relu(x); the choice's place: relu(x) + log(...)
        eq.opcodeIndex, eq.inputs, eq.outputs, eq.builtinOptionsType, eq.builtinOptions = relu, [x], [r], S.BuiltinOptions.NONE, None
        sel.opcodeIndex, sel.inputs = add, [r, lg]
        sel.builtinOptionsType, sel.builtinOptions = add_like.builtinOptionsType, copy.copy(add_like.builtinOptions)
        n += 1
    ops = []
    for k, o in enumerate(g.operators):
        ops.extend(before.get(k, []))
        ops.append(o)
    g.operators = ops
    return n


def const_of(m, g, value: np.ndarray, name: str) -> int:
    b = S.BufferT()
    b.data = np.frombuffer(value.tobytes(), np.uint8)
    m.buffers.append(b)
    t = S.TensorT()
    t.shape, t.buffer, t.name = list(value.shape), len(m.buffers) - 1, name.encode()
    t.type = {np.dtype(np.float32): S.TensorType.FLOAT32, np.dtype(np.int32): S.TensorType.INT32}[value.dtype]
    g.tensors.append(t)
    return len(g.tensors) - 1


def reshaped(g, t: int, shape: list[int]) -> None:
    g.tensors[t].shape, g.tensors[t].shapeSignature = [int(x) for x in shape], None


def repeat_places(m) -> list[dict]:
    """reshape -> concatenation of one tensor with itself -> reshape, with the shapes of the docstring."""
    g = m.subgraphs[0]
    made = {int(t): k for k, o in enumerate(g.operators) for t in o.outputs}
    readers: dict[int, list[int]] = {}
    for k, o in enumerate(g.operators):
        for t in o.inputs:
            readers.setdefault(int(t), []).append(k)
    out = []
    for k, o in enumerate(g.operators):
        if code_of(m, o) != B.CONCATENATION or len(o.inputs) < 2 or len({int(t) for t in o.inputs}) != 1:
            continue
        x4, y4, n = int(o.inputs[0]), int(o.outputs[0]), len(o.inputs)
        p = {'cat': k, 'n': n, 'x4': x4, 'y4': y4, 'axis': int(o.builtinOptions.axis), 'chain': False}
        before, after = made.get(x4), readers.get(y4, [])
        if before is not None and len(after) == 1 and set(readers[x4]) == {k} and y4 not in g.outputs:
            a, c = g.operators[before], g.operators[after[0]]
            x3, y3 = int(a.inputs[0]), int(c.outputs[0])
            s3, s4 = [int(v) for v in g.tensors[x3].shape], [int(v) for v in g.tensors[x4].shape]
            if (code_of(m, a) == B.RESHAPE and code_of(m, c) == B.RESHAPE and p['axis'] == 1 and len(s3) == 3 and s3[1] == 1
                    and s4 == [s3[0], 1, 1, s3[2]] and [int(v) for v in g.tensors[y3].shape] == [s3[0] * n, 1, s3[2]]):
                p.update(chain=True, a=before, c=after[0], x3=x3, y3=y3, T=s3[0], C=s3[2])
        out.append(p)
    return out


def repeat(m, how: str) -> int:
    g, done, drop = m.subgraphs[0], 0, set()
    like = lambda code: next(o for o in g.operators if code_of(m, o) == code)
    for i, p in enumerate(repeat_places(m)):
        o, n = g.operators[p['cat']], p['n']
        if how == 'mul':
            shape = [int(v) for v in g.tensors[p['x4']].shape]
            if shape[p['axis']] != 1:
                continue
            ones = np.ones([n if d == p['axis'] else 1 for d in range(len(shape))], np.float32)
            mul = like(B.MUL)
            o.opcodeIndex, o.inputs = opcode(m, B.MUL), [p['x4'], const_of(m, g, ones, f'tpu_patch/ones_{i}')]
            o.builtinOptionsType, o.builtinOptions = mul.builtinOptionsType, copy.copy(mul.builtinOptions)
            done += 1
            continue
        if not p['chain']:
            continue
        a, c, T, C = g.operators[p['a']], g.operators[p['c']], p['T'], p['C']
        if how == 'gather':
            opt = S.GatherOptionsT()
            opt.axis, opt.batchDims = 0, 0
            a.opcodeIndex, a.inputs, a.outputs = opcode(m, B.GATHER), [p['x3'], const_of(m, g, np.repeat(np.arange(T, dtype=np.int32), n), f'tpu_patch/frames_{i}')], [p['y3']]
            a.builtinOptionsType, a.builtinOptions = S.BuiltinOptions.GatherOptions, opt
            drop |= {p['cat'], p['c']}
        elif how == 'resize':
            opt, ro = S.ResizeNearestNeighborOptionsT(), S.ReshapeOptionsT()
            opt.alignCorners, opt.halfPixelCenters = False, False
            ro.newShape = [1, T, 1, C]
            a.inputs, a.builtinOptionsType, a.builtinOptions = [p['x3'], const_of(m, g, np.array([1, T, 1, C], np.int32), f'tpu_patch/shape_{i}')], S.BuiltinOptions.ReshapeOptions, ro
            reshaped(g, p['x4'], [1, T, 1, C])
            o.opcodeIndex, o.inputs = opcode(m, B.RESIZE_NEAREST_NEIGHBOR), [p['x4'], const_of(m, g, np.array([T * n, 1], np.int32), f'tpu_patch/size_{i}')]
            o.builtinOptionsType, o.builtinOptions = S.BuiltinOptions.ResizeNearestNeighborOptions, opt
            reshaped(g, p['y4'], [1, T * n, 1, C])
        elif how == 'fc':
            fc, tr = like(B.FULLY_CONNECTED), like(B.TRANSPOSE)
            perm = const_of(m, g, np.array([2, 1, 0], np.int32), f'tpu_patch/perm_{i}')
            w = np.zeros((T * n, T), np.float32)
            w[np.arange(T * n), np.arange(T * n) // n] = 1.0
            fo = copy.copy(fc.builtinOptions)
            fo.keepNumDims = True
            for t_op, src, dst in ((a, p['x3'], p['x4']), (c, p['y4'], p['y3'])):
                t_op.opcodeIndex, t_op.inputs, t_op.outputs = opcode(m, B.TRANSPOSE), [src, perm], [dst]
                t_op.builtinOptionsType, t_op.builtinOptions = tr.builtinOptionsType, copy.copy(tr.builtinOptions)
            reshaped(g, p['x4'], [C, 1, T])
            o.opcodeIndex = opcode(m, B.FULLY_CONNECTED)
            o.inputs = [p['x4'], const_of(m, g, w, f'tpu_patch/repeat_{i}'), const_of(m, g, np.zeros(T * n, np.float32), f'tpu_patch/zeros_{i}')]
            o.builtinOptionsType, o.builtinOptions = fc.builtinOptionsType, fo
            reshaped(g, p['y4'], [C, 1, T * n])
        done += 1
    g.operators = [o for k, o in enumerate(g.operators) if k not in drop]
    return done


def pads(m, how: str) -> int:
    g, n = m.subgraphs[0], 0
    like = lambda code: next(o for o in g.operators if code_of(m, o) == code)
    for i, o in enumerate(g.operators):
        if code_of(m, o) != B.CONCATENATION or len(o.inputs) != 2 or o.builtinOptions.fusedActivationFunction != 0:
            continue
        x, z = int(o.inputs[0]), int(o.inputs[1])
        zeros, xs, p = m.buffers[g.tensors[z].buffer].data, [int(v) for v in g.tensors[x].shape], int(g.tensors[z].shape[-1])
        if zeros is None or len(zeros) == 0 or np.any(np.asarray(zeros)) or o.builtinOptions.axis not in (-1, len(xs) - 1):
            continue
        if how == 'pad':
            by = np.zeros((len(xs), 2), np.int32)
            by[-1, 1] = p
            o.opcodeIndex, o.inputs = opcode(m, B.PAD), [x, const_of(m, g, by, f'tpu_patch/pad_{i}')]
            o.builtinOptionsType, o.builtinOptions = S.BuiltinOptions.PadOptions, S.PadOptionsT()
        else:
            fc, C = like(B.FULLY_CONNECTED), xs[-1]
            w = np.zeros((C + p, C), np.float32)
            w[np.arange(C), np.arange(C)] = 1.0
            fo = copy.copy(fc.builtinOptions)
            fo.keepNumDims, fo.fusedActivationFunction = True, 0
            o.opcodeIndex = opcode(m, B.FULLY_CONNECTED)
            o.inputs = [x, const_of(m, g, w, f'tpu_patch/wider_{i}'), const_of(m, g, np.zeros(C + p, np.float32), f'tpu_patch/wider_zeros_{i}')]
            o.builtinOptionsType, o.builtinOptions = fc.builtinOptionsType, fo
        n += 1
    return n


def slice_fc(m) -> int:
    g, n = m.subgraphs[0], 0
    made = {int(t): o for o in g.operators for t in o.outputs}
    fc = next(o for o in g.operators if code_of(m, o) == B.FULLY_CONNECTED)
    for i, o in enumerate(g.operators):
        if code_of(m, o) != B.SLICE:
            continue
        x = int(o.inputs[0])
        xs, ys = [int(v) for v in g.tensors[x].shape], [int(v) for v in g.tensors[int(o.outputs[0])].shape]
        begin = m.buffers[g.tensors[int(o.inputs[1])].buffer].data
        if begin is None or len(xs) != 3 or xs[1] != 1 or xs[:2] != ys[:2] or x not in made or code_of(m, made[x]) != B.ADD:
            continue
        b = [int(v) for v in np.frombuffer(np.asarray(begin, np.uint8).tobytes(), np.int32)]
        if b[:2] != [0, 0]:
            continue
        w = np.zeros((ys[2], xs[2]), np.float32)
        w[np.arange(ys[2]), b[2] + np.arange(ys[2])] = 1.0
        fo = copy.copy(fc.builtinOptions)
        fo.keepNumDims, fo.fusedActivationFunction = True, 0
        o.opcodeIndex = opcode(m, B.FULLY_CONNECTED)
        o.inputs = [x, const_of(m, g, w, f'tpu_patch/narrow_{i}'), const_of(m, g, np.zeros(ys[2], np.float32), f'tpu_patch/narrow_zeros_{i}')]
        o.builtinOptionsType, o.builtinOptions = fc.builtinOptionsType, fo
        n += 1
    return n


def fcrt(m, adj: bool) -> int:
    done = 0
    for g in m.subgraphs:
        made = {int(t) for o in g.operators for t in o.outputs} | {int(t) for t in g.inputs}
        ops = []

        def tensor(like: int, shape: list[int], name: str) -> int:
            t = tensor_like(g, like, name)
            reshaped(g, t, shape)
            return t

        def reshape(src: int, dst: int) -> None:
            shape = [int(v) for v in g.tensors[dst].shape]
            o, opt = S.OperatorT(), S.ReshapeOptionsT()
            opt.newShape = shape
            o.opcodeIndex, o.inputs, o.outputs = opcode(m, B.RESHAPE), [src, const_of(m, g, np.array(shape, np.int32), f'tpu_patch/shape_{len(g.tensors)}')], [dst]
            o.builtinOptionsType, o.builtinOptions = S.BuiltinOptions.ReshapeOptions, opt
            ops.append(o)

        for o in g.operators:
            runtime = code_of(m, o) == B.FULLY_CONNECTED and int(o.inputs[1]) in made and all(t < 0 for t in o.inputs[2:])
            if not runtime or o.builtinOptions.fusedActivationFunction != 0:
                ops.append(o)
                continue
            x, w, y = int(o.inputs[0]), int(o.inputs[1]), int(o.outputs[0])
            xs, (n_out, n_in), ys = [int(v) for v in g.tensors[x].shape], [int(v) for v in g.tensors[w].shape], [int(v) for v in g.tensors[y].shape]
            rows = int(np.prod(xs)) // n_in
            x3 = x
            if xs != [1, rows, n_in]:
                x3 = tensor(x, [1, rows, n_in], f'tpu_patch/x_{done}')
                reshape(x, x3)
            if adj:
                right = tensor(w, [1, n_out, n_in], f'tpu_patch/w_{done}')
                reshape(w, right)
            else:
                turned = tensor(w, [n_in, n_out], f'tpu_patch/wt_{done}')
                t = S.OperatorT()
                t.opcodeIndex, t.inputs, t.outputs = opcode(m, B.TRANSPOSE), [w, const_of(m, g, np.array([1, 0], np.int32), f'tpu_patch/perm_{done}')], [turned]
                t.builtinOptionsType, t.builtinOptions = S.BuiltinOptions.TransposeOptions, S.TransposeOptionsT()
                ops.append(t)
                right = tensor(w, [1, n_in, n_out], f'tpu_patch/w_{done}')
                reshape(turned, right)
            y3 = y if ys == [1, rows, n_out] else tensor(y, [1, rows, n_out], f'tpu_patch/y_{done}')
            opt = S.BatchMatMulOptionsT()
            opt.adjX, opt.adjY, opt.asymmetricQuantizeInputs = False, adj, False
            o.opcodeIndex, o.inputs, o.outputs = opcode(m, B.BATCH_MATMUL), [x3, right], [y3]
            o.builtinOptionsType, o.builtinOptions = S.BuiltinOptions.BatchMatMulOptions, opt
            ops.append(o)
            if y3 != y:
                reshape(y3, y)
            done += 1
        g.operators = ops
    return done


def fp16(m) -> int:
    n = 0
    for g in m.subgraphs:
        first: dict[int, int] = {}   # tensor -> the first operator that reads it
        for k, o in enumerate(g.operators):
            for t in o.inputs:
                first.setdefault(int(t), k)
        before: dict[int, list] = {}
        for o in g.operators:
            if code_of(m, o) not in (B.FULLY_CONNECTED, B.CONV_2D, B.DEPTHWISE_CONV_2D) or len(o.inputs) < 2:
                continue
            w = int(o.inputs[1])
            t = g.tensors[w]
            data = m.buffers[t.buffer].data
            if t.type != S.TensorType.FLOAT32 or data is None or len(data) < 4096:
                continue
            v = np.frombuffer(np.asarray(data, np.uint8).tobytes(), np.float32)
            if not np.isfinite(v).all() or float(np.abs(v).max()) > 6.5e4:   # would not fit in 16 bits
                continue
            b = S.BufferT()
            b.data = np.frombuffer(v.astype(np.float16).tobytes(), np.uint8)
            m.buffers.append(b)
            half = S.TensorT()
            half.shape, half.type, half.buffer, half.name = list(t.shape), S.TensorType.FLOAT16, len(m.buffers) - 1, t.name + b'_f16'
            g.tensors.append(half)
            t.buffer = 0   # the 32-bit tensor is now made by the DEQUANTIZE (its old bytes go in unread())
            d = S.OperatorT()
            d.opcodeIndex, d.inputs, d.outputs = opcode(m, B.DEQUANTIZE), [len(g.tensors) - 1], [w]
            before.setdefault(first[w], []).append(d)
            n += 1
        g.operators = [x for k, o in enumerate(g.operators) for x in before.get(k, []) + [o]]
    return n


def w8(m, direct: bool) -> int:
    n = 0
    for g in m.subgraphs:
        make = {int(o.outputs[0]): o for o in g.operators if code_of(m, o) == B.DEQUANTIZE}
        done: dict[int, int] = {}
        for o in g.operators:
            if code_of(m, o) != B.FULLY_CONNECTED:
                continue
            dq = make.get(int(o.inputs[1]))
            if dq is None:
                continue
            src = int(dq.inputs[0])
            t = g.tensors[src]
            if src not in done:
                data = m.buffers[t.buffer].data
                if t.type != S.TensorType.FLOAT16 or data is None or len(data) < 4096:
                    continue
                v = np.frombuffer(np.asarray(data, np.uint8).tobytes(), np.float16).astype(np.float32).reshape([int(x) for x in t.shape])
                scale = np.maximum(np.abs(v).max(axis=1), 1e-9) / 127
                b = S.BufferT()
                b.data = np.frombuffer(np.clip(np.rint(v / scale[:, None]), -127, 127).astype(np.int8).tobytes(), np.uint8)
                m.buffers.append(b)
                q = S.TensorT()
                q.shape, q.type, q.buffer, q.name = list(t.shape), S.TensorType.INT8, len(m.buffers) - 1, t.name + b'_i8'
                q.quantization = S.QuantizationParametersT()
                q.quantization.scale, q.quantization.zeroPoint, q.quantization.quantizedDimension = scale.astype(np.float32), np.zeros(len(scale), np.int64), 0
                g.tensors.append(q)
                done[src] = len(g.tensors) - 1
                n += 1
            if direct:
                o.inputs = [o.inputs[0], done[src]] + list(o.inputs[2:])
            else:
                dq.inputs = [done[src]]
        read = {int(t) for o in g.operators for t in o.inputs} | {int(t) for t in g.outputs}
        g.operators = [o for o in g.operators if code_of(m, o) != B.DEQUANTIZE or int(o.outputs[0]) in read]
    return n


def unshare(m) -> int:
    n = 0
    for g in m.subgraphs:
        met: set[int] = set()
        for o in g.operators:
            o.inputs = [int(t) for t in o.inputs]
            for i, t in enumerate(o.inputs):
                data = m.buffers[g.tensors[t].buffer].data if t >= 0 else None
                if data is None or len(data) < 4096:
                    continue
                if t not in met:
                    met.add(t)
                    continue
                b = S.BufferT()
                b.data = np.array(data, np.uint8)
                m.buffers.append(b)
                own = copy.copy(g.tensors[t])
                own.name, own.buffer = g.tensors[t].name + f'_{n}'.encode(), len(m.buffers) - 1
                g.tensors.append(own)
                o.inputs[i] = len(g.tensors) - 1
                n += 1
    return n


def compact(m) -> int:
    """Tensors that nothing reads or makes any more are taken out."""
    gone = 0
    for gi, g in enumerate(m.subgraphs):
        keep = sorted({int(t) for o in g.operators for t in list(o.inputs) + list(o.outputs) if t >= 0} | {int(t) for t in g.inputs} | {int(t) for t in g.outputs})
        if len(keep) == len(g.tensors):
            continue
        at = {t: i for i, t in enumerate(keep)}
        gone += len(g.tensors) - len(keep)
        g.tensors = [g.tensors[t] for t in keep]
        for o in g.operators:
            o.inputs, o.outputs = [at[int(t)] if t >= 0 else -1 for t in o.inputs], [at[int(t)] for t in o.outputs]
        g.inputs, g.outputs = [at[int(t)] for t in g.inputs], [at[int(t)] for t in g.outputs]
        for sd in m.signatureDefs or []:
            if sd.subgraphIndex == gi:
                for x in list(sd.inputs) + list(sd.outputs):
                    x.tensorIndex = at[int(x.tensorIndex)]
    return gone


def unread(m) -> int:
    """Constants that no tensor points to any more are emptied (their place in the list stays)."""
    held = {0} | {int(t.buffer) for g in m.subgraphs for t in g.tensors} | {int(x.buffer) for x in m.metadata or []}
    gone = 0
    for i, b in enumerate(m.buffers):
        if i not in held and b.data is not None and len(b.data):
            gone += len(b.data)
            b.data = None
    return gone


WAYS = {'gather': gather, 'softplus': softplus, 'repeat_mul': lambda m: repeat(m, 'mul'), 'repeat_gather': lambda m: repeat(m, 'gather'),
        'repeat_resize': lambda m: repeat(m, 'resize'), 'repeat_fc': lambda m: repeat(m, 'fc'),
        'fcrt_bmm': lambda m: fcrt(m, False), 'fcrt_adj': lambda m: fcrt(m, True),
        'same': lambda m: 0,   # read and written back unchanged: the control for a rewrite that does not compile
        'fp16': fp16, 'w8': lambda m: w8(m, True), 'w8dq': lambda m: w8(m, False), 'unshare': unshare, 'pad_pad': lambda m: pads(m, 'pad'), 'pad_fc': lambda m: pads(m, 'fc'), 'slice_fc': slice_fc,
        'ext': lambda m: 1024}   # not a rewrite: tells save() where the constants go


def main() -> int:
    m = load(sys.argv[1])
    outside = 0
    for what in sys.argv[3:]:
        n = WAYS[what](m)
        outside = n if what == 'ext' else outside
        print(what, n, flush=True)
    compact(m)
    unread(m)
    save(m, sys.argv[2], outside)
    return 0


if __name__ == '__main__':
    sys.exit(main())
