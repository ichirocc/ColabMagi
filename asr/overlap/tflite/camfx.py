"""onnx2torch module of the fixed-shape CAM++ with every Reshape/Expand/Slice shape made a Python constant (torch.export cannot trace them as tensors)"""
import onnx, onnx2torch, torch, operator

def load(path):
    gm = onnx2torch.convert(onnx.load(path)).eval()
    def const(a):
        if isinstance(a, torch.fx.Node) and a.op == 'get_attr':
            t = gm
            for p in a.target.split('.'): t = getattr(t, p)
            return [int(v) for v in t.tolist()]
        return None
    for n in list(gm.graph.nodes):
        if n.op != 'call_module': continue
        kind = type(gm.get_submodule(n.target)).__name__
        if kind == 'AvgPool1d':  # segment pooling of 100 frames; a 1.5 s window has fewer, so it is the mean over time
            with gm.graph.inserting_after(n): r = gm.graph.call_method('mean', (n.args[0], -1, True))
            n.replace_all_uses_with(r); gm.graph.erase_node(n)
        elif kind == 'OnnxReshape':
            s = const(n.args[1])
            with gm.graph.inserting_after(n): r = gm.graph.call_method('reshape', (n.args[0], tuple(s)))
            n.replace_all_uses_with(r); gm.graph.erase_node(n)
        elif kind == 'OnnxExpand':
            s = const(n.args[1])
            with gm.graph.inserting_after(n): r = gm.graph.call_function(torch.broadcast_to, (n.args[0], tuple(s)))
            n.replace_all_uses_with(r); gm.graph.erase_node(n)
        elif kind in ('OnnxSqueezeDynamicAxes', 'OnnxUnsqueezeDynamicAxes') and len(n.args) > 1:
            ax = const(n.args[1]); x = n.args[0]
            with gm.graph.inserting_after(n):
                if kind.startswith('OnnxSqueeze'):
                    for a in sorted(ax, reverse=True): x = gm.graph.call_function(torch.squeeze, (x, a))
                else:
                    for a in sorted(ax): x = gm.graph.call_function(torch.unsqueeze, (x, a))
            n.replace_all_uses_with(x); gm.graph.erase_node(n)
        elif kind == 'OnnxSlice':
            st, en = const(n.args[1]), const(n.args[2])
            ax = const(n.args[3]) if len(n.args) > 3 else list(range(len(st)))
            sp = const(n.args[4]) if len(n.args) > 4 else [1] * len(st)
            idx = [slice(None)] * 8; mx = max(ax)
            for a, s0, e0, p in zip(ax, st, en, sp): idx[a] = slice(s0, None if e0 >= 2**31 else e0, p)
            with gm.graph.inserting_after(n): r = gm.graph.call_function(operator.getitem, (n.args[0], tuple(idx[:mx + 1])))
            n.replace_all_uses_with(r); gm.graph.erase_node(n)
    gm.graph.eliminate_dead_code(); gm.recompile(); return gm
