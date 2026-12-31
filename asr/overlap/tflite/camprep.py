"""CAM++ ONNX -> fixed-shape ONNX (B, 150, 80) with every Reshape/Expand shape a constant and every tensor's shape recorded,
so onnx2torch can read it.  python camprep.py campplus.onnx B out.onnx"""
import sys, numpy as np, onnx, onnxsim, onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper as nh
src, B, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def record(m):
    names = [o for n in m.graph.node for o in n.output]
    g = onnx.ModelProto(); g.CopyFrom(m); del g.graph.output[:]; del g.graph.value_info[:]
    g.graph.output.extend([onnx.ValueInfoProto(name=x) for x in names])
    s = ort.InferenceSession(g.SerializeToString())
    r = s.run(None, {s.get_inputs()[0].name: np.random.randn(B, 150, 80).astype(np.float32)})
    dt = {np.dtype('float32'): TensorProto.FLOAT, np.dtype('int64'): TensorProto.INT64, np.dtype('bool'): TensorProto.BOOL,
          np.dtype('int32'): TensorProto.INT32}
    outs = {o.name for o in m.graph.output}; del m.graph.value_info[:]
    m.graph.value_info.extend([helper.make_tensor_value_info(x, dt[v.dtype], list(v.shape)) for x, v in zip(names, r) if x not in outs])
    return m


m = onnx.load(src)
m, ok = onnxsim.simplify(m, overwrite_input_shapes={m.graph.input[0].name: [B, 150, 80]}); assert ok
m = record(m)
shp = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(m.graph.value_info) + list(m.graph.output)}
for k, n in enumerate(x for x in m.graph.node if x.op_type in ('Reshape', 'Expand')):
    m.graph.initializer.append(nh.from_array(np.array(shp[n.output[0]], dtype=np.int64), f'fixed_shape_{k}')); n.input[1] = f'fixed_shape_{k}'
m, ok = onnxsim.simplify(m); assert ok
onnx.save(record(m), out)
