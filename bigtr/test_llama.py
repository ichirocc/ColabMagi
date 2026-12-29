"""llama.cpp の係の机上検証（起動の言葉と置き場だけ。本物の llama-server も GPU も使っていない）。python3 bigtr/test_llama.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_llama
d = tempfile.mkdtemp(); open(d + '/a.gguf', 'w').close(); open(d + '/z.gguf', 'w').close()
specs = {'m': {'repo': 'r', 'gguf': {'file': 'z.gguf'}}, 'n': {'repo': 'r'}}
e = engine_llama.LlamaEngine(specs, work=d, bin_dir='/b')
c = e.command('m', d)
assert c[0] == '/b/llama-server' and c[c.index('-m') + 1].endswith('/z.gguf') and c[c.index('--split-mode') + 1] == 'layer' and '-fa' not in c
n = e.command('n', d); assert n[n.index('-m') + 1].endswith('/a.gguf')                       # 名前の指定が無ければ、置き場の最初の GGUF
t = engine_llama.LlamaEngine(specs, work=d, bin_dir='/b', split='tensor').command('m', d)
assert t[t.index('--split-mode') + 1] == 'tensor' and t[t.index('-fa') + 1] == 'on' and t[t.index('-ctk') + 1] == 'f16'
assert engine_llama.LlamaEngine(specs, work=d, split='へん').split == 'layer'   # 知らない分け方は既定に戻す
try:
    e.gguf('m', tempfile.mkdtemp()); raise SystemExit('NG')
except RuntimeError:
    pass
assert e._alive() is False
print('llama: 6 件 OK')
