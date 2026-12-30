"""manifest.json of a PLaMo TPU release whose main model takes the adapter (LoRA) as inputs.

    python tools/tpu/lorain_manifest.py <folder> [expected number of adapter inputs]

The folder holds the three model files; the manifest lists them (name, size, sha256) and the adapter inputs of the main
model (name, shape), which must be the same in the prefill and the decode signature: the app writes one adapter into both.
"""
import hashlib
import json
import mmap
import os
import sys

FILES = ('model_quantized_Google_Tensor_G5.tflite', 'embedder_quantized.tflite', 'auxiliary.tflite')


def lora_inputs(path: str) -> dict:
    """signature -> {input name: shape} for the inputs named lora_*; read in place (the file is over 1 GB)."""
    from ai_edge_litert import schema_py_generated as S
    with open(path, 'rb') as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        model = S.Model.GetRootAsModel(buf, 0)
        per = {}
        for i in range(model.SignatureDefsLength()):
            sd = model.SignatureDefs(i)
            sub = model.Subgraphs(sd.SubgraphIndex())
            per[sd.SignatureKey().decode()] = {
                t.Name().decode(): [int(x) for x in sub.Tensors(t.TensorIndex()).ShapeAsNumpy()]
                for t in (sd.Inputs(j) for j in range(sd.InputsLength())) if t.Name().decode().startswith('lora_')}
        return per


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def manifest(folder: str, expected: int = 0) -> dict:
    per = lora_inputs(f'{folder}/{FILES[0]}')
    with_lora = {k: v for k, v in per.items() if v}
    if not with_lora:
        raise SystemExit(f'no adapter inputs in {FILES[0]}: signatures {sorted(per)}')
    first = next(iter(with_lora.values()))
    for sig, got in with_lora.items():
        if got != first:
            raise SystemExit(f'{sig}: adapter inputs differ from the other signature')
    if sorted(with_lora) != sorted(k for k in per if k.startswith('prefill') or k == 'decode'):
        raise SystemExit(f'adapter inputs only in {sorted(with_lora)} of {sorted(per)}')
    if expected and len(first) != expected:
        raise SystemExit(f'{len(first)} adapter inputs, expected {expected}')
    for name in first:   # every A has its B and the two agree on the rank
        if name.startswith('lora_a_'):
            b = first.get('lora_b_' + name[7:])
            if b is None or b[1] != first[name][0]:
                raise SystemExit(f'{name}: no matching lora_b ({b})')
    files = [{'name': f, 'size': os.path.getsize(f'{folder}/{f}'), 'sha256': sha256(f'{folder}/{f}')} for f in FILES]
    names = sorted(first, key=lambda n: (int(n.split('_')[2]), n.split('_')[3], n.split('_')[1]))
    return {'files': files,
            'model': 'PLaMo 3 Translate 0.8B (pfnet/plamo-3-translate-0.8b 81cf269e), no adapter, Gemma 3 form, int8 weights, '
                     'Tensor G5; LoRA matrices as inputs (all zeros = no adapter)',
            'lora_rank': first[names[0]][0] if names[0].startswith('lora_a_') else first[names[0]][1],
            'lora_megabytes': sum(a * b for a, b in first.values()) * 4 >> 20,
            'lora_inputs': [{'name': n, 'shape': first[n]} for n in names]}


if __name__ == '__main__':
    m = manifest(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    with open(f'{sys.argv[1]}/manifest.json', 'w', encoding='utf-8') as out:
        json.dump(m, out, indent=1)
    for f in m['files']:
        print(f['name'], f['size'], f['sha256'][:12])
    print(len(m['lora_inputs']), 'adapter inputs, rank', m['lora_rank'], ',', m['lora_megabytes'], 'MB per signature')
