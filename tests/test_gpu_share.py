"""Kaggle の 1 セッションに学習を同居させる runner/gpu_share.py。手元で、GPU の代わりに番号だけ見て動かす。"""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'runner'))
import gpu_share as G  # noqa: E402

JOB = '''
import json, os, sys, time
time.sleep(__NAP__)
os.makedirs('/kaggle/working', exist_ok=True)
json.dump({'gpu': os.environ['CUDA_VISIBLE_DEVICES'], 'venv': sys.prefix}, open('/kaggle/working/result.json', 'w'))
print('done', flush=True)
sys.exit(__RC__)
'''


def _kernel(d, nap, rc, meta):
    d.mkdir()
    (d / 'entry.py').write_text(JOB.replace('__NAP__', str(nap)).replace('__RC__', str(rc)))
    (d / 'kernel-metadata.json').write_text(json.dumps({'id': 'me/x', 'code_file': 'entry.py', 'kernel_type': 'script', **meta}))


def test_two_gpus_three_jobs_and_a_failure_does_not_stop_the_other(tmp_path):
    _kernel(tmp_path / 'a', 3, 1, {'dataset_sources': ['me/d1'], 'enable_internet': True})
    _kernel(tmp_path / 'b', 0, 0, {'kernel_sources': ['me/k1'], 'dataset_sources': ['me/d1', 'me/d2']})
    _kernel(tmp_path / 'c', 0, 0, {})
    m = G.build(str(tmp_path / 'k'), [('vi', str(tmp_path / 'a')), ('overlap', str(tmp_path / 'b')), ('third', str(tmp_path / 'c'))])
    assert m['dataset_sources'] == ['me/d1', 'me/d2'] and m['kernel_sources'] == ['me/k1'] and m['enable_internet'] and m['id'] == 'me/magi-gpu-share'
    root = tmp_path / 'kg'
    (root / 'working').mkdir(parents=True)
    (root / 'tmp').mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / 'k' / 'entry.py')], env={**os.environ, 'SHARE_ROOT': str(root)}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    share = json.load(open(root / 'working' / 'share.json'))
    assert share['vi']['exit'] == 1 and share['overlap']['exit'] == 0 and share['third']['exit'] == 0
    got = {n: json.load(open(root / 'working' / n / 'result.json')) for n in ('vi', 'overlap', 'third')}
    assert got['vi']['gpu'] == '0' and got['overlap']['gpu'] == '1' and got['third']['gpu'] == '1'  # 3 本目は先に空いた GPU 1 へ
    assert all(g['venv'].endswith('venv_' + n) for n, g in got.items())                            # 入れ物は学習ごと
    assert (root / 'working' / 'vi' / 'job.log').read_text().strip().endswith('done')
