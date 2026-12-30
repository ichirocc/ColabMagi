"""利用者が選んだモデルを、Kaggle の CPU の段で先にしまう（GPU の時間を落とすのに使わない）。python3 bigtr/test_kaggle_job.py
  store_model(model, out) … bigtr/models.json の id だけ受ける。out/<id>/ に落とし、最後に印 STORED_OK を書く（途中で切れた置き場は使われない）
ノートブック版（notebooks/bigtr_kaggle_store.ipynb）と同じ手順。こちらはアプリが API で動かすスクリプトから呼ぶ。"""
import json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERNS = ['*.json', '*.safetensors', '*.jinja', '*.model', '*.txt', 'tokenizer*', '*.py']   # 載せるのに要る物だけ（出力の上限 20 GB に収めるため）
LIMIT_GB = 19.6


def sha256_of(path, chunk=8 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(chunk), b''):
            h.update(buf)
    return h.hexdigest()


def store_model(model, out, fetch=None, tries=3, nap=20, sha=None):
    t0 = time.time()
    specs = {m['id']: m for m in json.load(open(HERE + '/models.json', encoding='utf-8'))['models'] if m.get('vllm') is not None or m.get('prompt')}
    if model not in specs:
        return {'ok': False, 'why': 'unknown'}
    size = specs[model].get('size_gb', 0)
    g = (specs[model].get('gguf') or {}) if specs[model].get('engine') == 'llama' else None   # llama.cpp で動かすモデル = GGUF 1 本だけをしまう
    os.makedirs(out, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    if size > LIMIT_GB:
        return {'ok': False, 'why': 'too_big', 'size_gb': size}
    if size + (0.4 if g else 1) > free:            # GGUF は 1 本をそのまま置くだけなので、余りは少しでよい
        return {'ok': False, 'why': 'no_room', 'free_gb': round(free, 1)}
    dst = os.path.join(out, model)
    if fetch is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=False)
        from huggingface_hub import snapshot_download, hf_hub_download
        if g:
            fetch = lambda repo, d: hf_hub_download(repo, g['file'], revision=g.get('rev'), local_dir=d)
        else:
            fetch = lambda repo, d: snapshot_download(repo, local_dir=d, allow_patterns=PATTERNS)
    err = None
    for turn in range(tries):                      # 通信が切れても、落とした分を引き継いでやり直す
        try:
            fetch(g['repo'] if g else specs[model]['repo'], dst); err = None
            break
        except Exception as e:
            err = '%s: %s' % (type(e).__name__, str(e)[:300])
            if 'No space' in err or 'Errno 28' in err:
                break
            time.sleep(nap)
    need = os.path.join(dst, g['file'] if g else 'config.json')
    if err or not os.path.exists(need):
        return {'ok': False, 'why': 'fetch', 'err': err, 'seconds': int(time.time() - t0)}
    if g:                                          # 落とした物が決めた物か（大きさ、次に中身）。違えば印を書かない = 使われない
        if g.get('bytes') and os.path.getsize(need) != g['bytes']:
            return {'ok': False, 'why': 'size', 'bytes': os.path.getsize(need), 'seconds': int(time.time() - t0)}
        if g.get('sha256') and (sha or sha256_of)(need) != g['sha256']:
            return {'ok': False, 'why': 'sha256', 'seconds': int(time.time() - t0)}
    shutil.rmtree(os.path.join(dst, '.cache'), ignore_errors=True)
    open(os.path.join(dst, 'STORED_OK'), 'w').write(model)      # 最後まで落とせた印
    files = [os.path.join(d, f) for d, _, fs in os.walk(dst) for f in fs]
    return {'ok': True, 'model': model, 'gb': round(sum(os.path.getsize(f) for f in files) / 1e9, 2), 'files': len(files), 'seconds': int(time.time() - t0)}
