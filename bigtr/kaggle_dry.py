"""GPU を使わない下見: しまったエンジンをつないだ機械で、読む速さ・つなぐ時間・最初の読み込みを測る（モデルは使わない）。
  main(out, t0, mode, job)   mode = install（本番と同じ道でつなぐ）/ read（保管場所から読む速さだけ）
                                    image（Kaggle に元から入っている部品と道具の一覧）/ net（通信で取る速さ。何も残さない）
結果は数字と設定だけ（会話の文も利用者名も入らない）。python3 bigtr/test_kaggle_job.py で机上検証。"""
import glob, json, os, shutil, subprocess, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_env


def sh(cmd, t=900):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return [p.returncode, round(time.time() - t0, 1), ((p.stdout or '') + (p.stderr or ''))[-600:]]
    except Exception as e:
        return [-1, round(time.time() - t0, 1), type(e).__name__]


def mounts():
    """つないだ保管場所の形: 置き場の種類と、元がどんな装置か（名前は出さない）。実行できない置き場（noexec）かどうかも見る。"""
    out = []
    try:
        for ln in open('/proc/mounts'):
            a = ln.split()
            if len(a) > 3 and (a[1].startswith('/kaggle/') or a[1] in ('/', '/tmp', '/dev/shm')):
                src = 'dev' if a[0].startswith('/dev/') else ('file' if a[0].startswith('/') else a[0][:12])
                opts = a[3].split(',')
                out.append([a[1].count('/') if a[1].startswith('/kaggle/') else a[1], a[2], src, opts[0], 'noexec' in opts])
    except Exception:
        pass
    return out[:20]


TOOLS = ('zstd', 'pzstd', 'pigz', 'lz4', 'xz', 'pixz', 'lbzip2', '7z', 'unzip', 'aria2c', 'curl', 'wget', 'git', 'uv', 'gcc', 'nvidia-smi')
PKGS = ('torch', 'torchvision', 'torchaudio', 'transformers', 'tokenizers', 'safetensors', 'numpy', 'accelerate', 'vllm', 'xformers', 'triton',
        'cupy-cuda12x', 'cupy-cuda13x', 'numba', 'llvmlite', 'huggingface-hub', 'hf-xet', 'hf-transfer', 'zstandard', 'lz4', 'bitsandbytes',
        'flashinfer-python', 'llama-cpp-python', 'ctranslate2', 'onnxruntime-gpu', 'tensorrt', 'pydantic', 'fastapi', 'openai', 'sentencepiece',
        'protobuf', 'pillow', 'opencv-python-headless', 'scipy', 'ray', 'pyzmq', 'msgspec', 'outlines', 'lark', 'einops', 'tiktoken',
        'mistral-common', 'compressed-tensors', 'gguf', 'optimum', 'auto-gptq', 'autoawq', 'sentence-transformers', 'tensorflow', 'jax', 'pip')


def du(path):
    n = 0
    for dp, _, fn in os.walk(path):
        for f in fn:
            try:
                n += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return round(n / 1e9, 2)


def image():
    """Kaggle の機械に元から入っている物: 部品の版、圧縮や取り込みの道具、置き場の空き。エンジンを小さくできるかを決める材料。"""
    from importlib import metadata
    R = {'tools': [t for t in TOOLS if shutil.which(t)], 'pkgs': {}, 'nvidia': []}
    for n in PKGS:
        try:
            R['pkgs'][n] = metadata.version(n)
        except Exception:
            pass
    try:
        ds = list(metadata.distributions())
        R['n_dists'] = len(ds)
        R['nvidia'] = sorted('%s==%s' % (d.metadata['Name'], d.version) for d in ds if str(d.metadata['Name'] or '').lower().startswith('nvidia-'))[:40]
    except Exception:
        pass
    code = ('import time,os; t=time.time(); import torch; print(torch.__version__, torch.version.cuda, round(time.time()-t,1), '
            'os.path.dirname(torch.__file__))')
    R['torch_import'] = sh('%s -c "%s"' % (sys.executable, code))
    R['torch_import2'] = sh('%s -c "%s"' % (sys.executable, code))
    try:
        d = R['torch_import'][2].strip().split()[-1]
        R['torch_gb'] = du(d)
        nv = os.path.join(os.path.dirname(d), 'nvidia')
        R['nvidia_gb'] = du(nv) if os.path.isdir(nv) else None
        R['site_depth'] = d.count('/')
    except Exception:
        pass
    R['df'] = {}
    for p in ('/kaggle/working', '/tmp', '/dev/shm', '/'):
        try:
            u = shutil.disk_usage(p)
            R['df'][p] = [round(u.total / 1e9, 1), round(u.free / 1e9, 1)]
        except Exception:
            pass
    R['zstd_py'] = sh('%s -c "import zstandard; print(zstandard.__version__)"' % sys.executable)[0] == 0
    return R


def net(model, conns=(8, 16), each=192 << 20, repo=None, name=None, opener=None):
    """通信で取る速さ（何本か並べて、一部だけ読んで捨てる。何も残さない）。保管場所から読むのとどちらが速いかを比べる材料。"""
    spec = {m['id']: m for m in json.load(open(HERE + '/models.json', encoding='utf-8'))['models']}.get(model) or {}
    repo = repo or spec.get('repo')
    if not repo:
        return {'ok': False, 'why': 'unknown'}
    opener = opener or (lambda url, headers: urllib.request.urlopen(urllib.request.Request(url, headers=dict(headers, **{'User-Agent': 'magi-bigtr'})), timeout=60))
    R = {'ok': False, 'runs': []}
    try:
        if not name:
            tree = json.loads(opener('https://huggingface.co/api/models/%s/tree/main' % repo, {}).read())
            big = sorted(((f.get('lfs') or {}).get('size') or f.get('size') or 0, f['path']) for f in tree if f['path'].endswith('.safetensors'))
            size, name = big[-1]
            R['file_gb'] = round(size / 1e9, 2)
        url = 'https://huggingface.co/%s/resolve/main/%s' % (repo, name)
        for n in conns:
            got, lock = [0], threading.Lock()

            def go(i):
                try:
                    r = opener(url, {'Range': 'bytes=%d-%d' % (i * each, (i + 1) * each - 1)})
                    while True:
                        b = r.read(4 << 20)
                        if not b:
                            break
                        with lock:
                            got[0] += len(b)
                except Exception:
                    pass
            t0 = time.time()
            ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            s = time.time() - t0
            R['runs'].append({'conns': n, 'gb': round(got[0] / 1e9, 2), 'seconds': round(s, 1), 'mb_s': int(got[0] / 1e6 / max(s, 1e-3)), 'full': got[0] == n * each})
        R['ok'] = any(x['full'] for x in R['runs'])
    except Exception as e:
        R['why'] = type(e).__name__
    return R


def read_all(files, threads, chunk=8 << 20):
    """ファイルを threads 本で並べて読み、合計の大きさと秒数を返す。"""
    todo, lock, total = list(files), threading.Lock(), [0]

    def go():
        while True:
            with lock:
                if not todo:
                    return
                f = todo.pop()
            n = 0
            try:
                with open(f, 'rb', buffering=0) as h:
                    while True:
                        b = h.read(chunk)
                        if not b:
                            break
                        n += len(b)
            except Exception:
                pass
            with lock:
                total[0] += n
    t0 = time.time()
    ts = [threading.Thread(target=go) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s = time.time() - t0
    return {'gb': round(total[0] / 1e9, 2), 'seconds': round(s, 1), 'mb_s': int(total[0] / 1e6 / max(s, 1e-3)), 'threads': threads}


def read_chunks(files, threads, chunk=64 << 20):
    """ファイルを chunk ごとに切って、threads 本で並べて読む（1 つの大きなファイルでも並べて読める。重みの先読みと同じ読み方）。"""
    todo, lock, total = [], threading.Lock(), [0]
    for f in files:
        try:
            for off in range(0, os.path.getsize(f), chunk):
                todo.append((f, off))
        except OSError:
            pass
    todo.reverse()

    def go():
        while True:
            with lock:
                if not todo:
                    return
                f, off = todo.pop()
            n = 0
            try:
                fd = os.open(f, os.O_RDONLY)
                try:
                    while n < chunk:
                        got = len(os.pread(fd, min(8 << 20, chunk - n), off + n))
                        if not got:
                            break
                        n += got
                finally:
                    os.close(fd)
            except Exception:
                pass
            with lock:
                total[0] += n
    t0 = time.time()
    ts = [threading.Thread(target=go) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s = time.time() - t0
    return {'gb': round(total[0] / 1e9, 2), 'seconds': round(s, 1), 'mb_s': int(total[0] / 1e6 / max(s, 1e-3)), 'threads': threads}


def importtime(py, top=14):
    """最初の読み込みで、どの部品に時間がかかるか（上位だけ）。"""
    p = subprocess.run([py, '-X', 'importtime', '-c', 'import vllm, torch'], capture_output=True, text=True, timeout=900)
    rows = []
    for ln in p.stderr.split('\n'):
        if ln.startswith('import time:') and '|' in ln:
            a = ln[len('import time:'):].split('|')
            try:
                rows.append((int(a[1]), int(a[0]), a[2].strip(), len(a[2]) - len(a[2].lstrip())))
            except ValueError:
                pass
    tops = sorted([r for r in rows if r[3] <= 1], reverse=True)[:top]        # いちばん外側の部品を、合計の長い順に
    return [[name, round(cum / 1e6, 1)] for cum, self_us, name, depth in tops]


def main(out, t0=None, mode='install', job=None, pattern='/kaggle/input/*/engine', env='/tmp/magi_env', run=None, opener=None):
    R = {'job': job, 'mode': mode, 'ok': False, 't0': int(t0 or time.time()), 'at_start': round(time.time() - (t0 or time.time()), 1)}

    def save():
        json.dump(R, open(out, 'w'))
    try:
        R['uptime'] = int(float(open('/proc/uptime').read().split()[0]))
    except Exception:
        pass
    R['cores'] = os.cpu_count()
    try:
        R['ram_gb'] = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1)
    except Exception:
        pass
    R['py'] = sys.version.split()[0]
    R['mounts'] = mounts()
    if mode == 'image':
        R['image'] = image()
        R['ok'] = True
        save()
        return R
    if mode.startswith('net'):                                   # net-<モデルの id>
        R['net'] = net(mode[4:], opener=opener)
        R['ok'] = bool(R['net'].get('ok'))
        save()
        return R
    d = kaggle_env.found(pattern)
    R['found'] = bool(d)
    R['depth'] = d.count('/') if d else None
    save()
    if not d:
        return R
    tars = sorted(glob.glob(os.path.join(d, 'engine*.tar*')))
    R['shards'] = [round(os.path.getsize(f) / 1e9, 2) for f in tars]
    if mode.startswith('readx'):                                 # readx-<本数>: 全部を細かく切って並べて読む（冷えた状態で 1 回だけ測れる）
        R['readx'] = read_chunks(tars, max(1, int(mode[6:] or 16)))
        R['ok'] = True
        save()
        return R
    if mode == 'install-shm':                                    # メモリの上の置き場へ展開する（ディスクに書く時間を無くせるか）
        env = '/dev/shm/magi_env'
        try:
            u = shutil.disk_usage('/dev/shm')
            R['shm_gb'] = [round(u.total / 1e9, 1), round(u.free / 1e9, 1)]
        except Exception:
            pass
    if mode == 'read':
        R['read1'] = read_all(tars[:1], 1)                       # 1 本だけ（1 本あたりの速さ）
        R['read_rest'] = read_all(tars[1:], max(1, len(tars) - 1))   # 残りを並べて（並べたときの合計の速さ）
        R['read_again'] = read_all(tars[:1], 1)                  # もう一度（メモリに残った分の速さ）
        R['ok'] = True
        save()
        return R
    r = kaggle_env.install(env, pattern, run=run, online=False)      # 本番と同じ道（冷えた状態からの展開）
    py = r.pop('py', None)
    R['install'] = r
    R['at_installed'] = round(time.time() - R['t0'], 1)
    save()
    if not r.get('ok'):
        return R
    code = 'import time; t=time.time(); import vllm, torch; print(vllm.__version__, torch.__version__, round(time.time()-t,1))'
    try:
        R['import_top'] = importtime(py)                         # 最初の読み込み（どこが長いかも控える）
    except Exception as e:
        R['import_top'] = type(e).__name__
    R['at_imported'] = round(time.time() - R['t0'], 1)
    R['import2'] = sh('%s -c "%s"' % (py, code))
    R['import3'] = sh('%s -c "%s"' % (py, code))
    R['disk_write'] = sh('dd if=/dev/zero of=/tmp/magi_z.bin bs=16M count=64 conv=fdatasync 2>&1 | tail -1; rm -f /tmp/magi_z.bin')
    R['ok'] = True
    save()
    return R
