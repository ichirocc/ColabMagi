"""利用者が選んだモデルを、Kaggle の CPU の段で先にしまう（GPU の時間を落とすのに使わない）。python3 bigtr/test_kaggle_job.py
  store_model(model, out) … bigtr/models.json の id だけ受ける。out/<id>/ に落とし、最後に印 STORED_OK を書く（途中で切れた置き場は使われない）
ノートブック版（notebooks/bigtr_kaggle_store.ipynb）と同じ手順。こちらはアプリが API で動かすスクリプトから呼ぶ。"""
import json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERNS = ['*.json', '*.safetensors', '*.jinja', '*.model', '*.txt', 'tokenizer*', '*.py']   # 載せるのに要る物だけ（出力の上限 20 GB に収めるため）
LIMIT_GB = 19.5


def store_model(model, out, fetch=None, tries=3, nap=20):
    t0 = time.time()
    specs = {m['id']: m for m in json.load(open(HERE + '/models.json', encoding='utf-8'))['models'] if m.get('vllm') is not None or m.get('prompt')}
    if model not in specs:
        return {'ok': False, 'why': 'unknown'}
    size = specs[model].get('size_gb', 0)
    os.makedirs(out, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    if size > LIMIT_GB:
        return {'ok': False, 'why': 'too_big', 'size_gb': size}
    if size + 1 > free:
        return {'ok': False, 'why': 'no_room', 'free_gb': round(free, 1)}
    dst = os.path.join(out, model)
    if fetch is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=False)
        from huggingface_hub import snapshot_download
        fetch = lambda repo, d: snapshot_download(repo, local_dir=d, allow_patterns=PATTERNS)
    err = None
    for turn in range(tries):                      # 通信が切れても、落とした分を引き継いでやり直す
        try:
            fetch(specs[model]['repo'], dst); err = None
            break
        except Exception as e:
            err = '%s: %s' % (type(e).__name__, str(e)[:300])
            if 'No space' in err or 'Errno 28' in err:
                break
            time.sleep(nap)
    if err or not os.path.exists(os.path.join(dst, 'config.json')):
        return {'ok': False, 'why': 'fetch', 'err': err, 'seconds': int(time.time() - t0)}
    shutil.rmtree(os.path.join(dst, '.cache'), ignore_errors=True)
    open(os.path.join(dst, 'STORED_OK'), 'w').write(model)      # 最後まで落とせた印
    files = [os.path.join(d, f) for d, _, fs in os.walk(dst) for f in fs]
    return {'ok': True, 'model': model, 'gb': round(sum(os.path.getsize(f) for f in files) / 1e9, 2), 'files': len(files), 'seconds': int(time.time() - t0)}
