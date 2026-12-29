"""Kaggle でエンジン（vLLM）を先にしまい、GPU の機械では通信なしで入れる。python3 bigtr/test_kaggle_env.py
  store(out)            … CPU の段。部品（wheel）を out へ落とし、最後に印 ENGINE_OK を書く
  install(env, pattern) … GPU の段。しまった部品から入れる。無い・版が合わない・失敗のときは通信で入れる（遅いが動く）
Kaggle に元からある部品は触らない（別の置き場 env に入れる）。先行の例（コンペの wheel 持ち込み）と同じやり方。"""
import glob, json, os, shutil, subprocess, sys, time

PKGS = ['vllm', 'numba', 'huggingface_hub', 'runai-model-streamer']
PYV = '%d.%d' % sys.version_info[:2]


def _run(cmd, run=None):
    r = (run or subprocess.run)(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout or '')[-800:] + (r.stderr or '')[-800:]


def store(out, run=None, limit_gb=19.5):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rc, tail = _run([sys.executable, '-m', 'pip', 'download', '-q', '-d', out] + PKGS, run)
    if rc != 0:
        return {'ok': False, 'why': 'download', 'tail': tail}
    files = [f for f in os.listdir(out) if f.endswith(('.whl', '.tar.gz', '.zip'))]
    gb = sum(os.path.getsize(os.path.join(out, f)) for f in files) / 1e9
    if not any(f.startswith('vllm-') for f in files):
        return {'ok': False, 'why': 'no_vllm', 'tail': tail}
    if gb > limit_gb:
        return {'ok': False, 'why': 'too_big', 'gb': round(gb, 1)}
    json.dump({'python': PYV, 'files': len(files), 'pkgs': PKGS}, open(os.path.join(out, 'ENGINE_OK'), 'w'))
    return {'ok': True, 'files': len(files), 'gb': round(gb, 1), 'seconds': int(time.time() - t0)}


def found(pattern=None):
    """しまってある部品の置き場（印があり、Python の版が同じ物）。無ければ None。"""
    for pat in [x for x in (pattern or os.environ.get('MAGI_ENGINE_STORE', '')).split(':') if x]:
        for d in sorted(glob.glob(pat)):
            try:
                if json.load(open(os.path.join(d, 'ENGINE_OK')))['python'] == PYV:
                    return d
            except Exception:
                pass
    return None


def install(env, pattern=None, run=None):
    """env に入れて、その Python の場所と、どう入れたか（stored / online）を返す。"""
    py = os.path.join(env, 'bin', 'python')
    t0 = time.time()
    rc, tail = _run([sys.executable, '-m', 'venv', '--without-pip', env], run)
    if rc != 0:
        return {'ok': False, 'why': 'venv', 'tail': tail}
    base = [sys.executable, '-m', 'pip', '--python', py, 'install', '-q', '--compile']
    d, how = found(pattern), 'online'
    if d:
        rc, tail = _run(base + ['--no-index', '--find-links', d] + PKGS, run)
        how = 'stored' if rc == 0 else 'online'
    if how == 'online':
        rc, tail = _run(base + PKGS, run)
        if rc != 0:
            return {'ok': False, 'why': 'install', 'tail': tail}
    return {'ok': True, 'how': how, 'py': py, 'seconds': int(time.time() - t0)}
