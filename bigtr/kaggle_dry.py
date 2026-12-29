"""GPU を使わない下見: しまったエンジンをつないだ機械で、読む速さ・つなぐ時間・最初の読み込みを測る（モデルは使わない）。
  main(out, t0, mode, job)   mode = install（本番と同じ道でつなぐ）/ install-lazy（先に読まずにつなぐ。最初の読み込みが何をどれだけ使うか）
                                    install-copy（大きな部品を置き場へ写す逃げ道）/ read・readx-<本数>（保管場所から読む速さだけ）
                                    image（Kaggle に元から入っている部品と道具の一覧）/ net-<モデル>（通信で取る速さ。何も残さない）
                                    both-<モデル>（保管場所と通信を同時に。速さの上限が別々かどうか）/ sys（書く速さ、権限、設定）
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
    t0, c0 = time.time(), cpu()
    ts = [threading.Thread(target=go) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s = time.time() - t0
    return {'gb': round(total[0] / 1e9, 2), 'seconds': round(s, 1), 'mb_s': int(total[0] / 1e6 / max(s, 1e-3)), 'threads': threads,
            'cpu': busy(c0, cpu())}


def cpu():
    """機械全体の CPU の使われ方を数える元（/proc/stat の 1 行目）: (働いた時間, 全部の時間)。"""
    try:
        a = [int(x) for x in open('/proc/stat').readline().split()[1:9]]
        return sum(a) - a[3] - a[4], sum(a)
    except Exception:
        return 0, 0


def busy(c0, c1):
    """2 つの時点の間で、CPU が働いていた割合（%。全部のコアの平均）。"""
    return round(100.0 * (c1[0] - c0[0]) / max(1, c1[1] - c0[1]))


def resident(path):
    """そのファイルの中身のうち、いまメモリに載っている大きさ（バイト）。調べられなければ None。"""
    import ctypes
    try:
        size = os.path.getsize(path)
        if not size:
            return 0
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, 1, 2, fd, 0)                # PROT_READ, MAP_PRIVATE
        finally:
            os.close(fd)
        if addr in (None, ctypes.c_void_p(-1).value):
            return None
        pages = (size + 4095) // 4096
        vec = ctypes.create_string_buffer(pages)
        rc = libc.mincore(addr, size, vec)
        libc.munmap(addr, size)
        return None if rc != 0 else min(size, sum(b & 1 for b in vec.raw) * 4096)
    except Exception:
        return None


def touched(store, top=12):
    """大きな共有ライブラリのうち、メモリに載っている分: 合計と、部品（いちばん上の名前）ごとの MB。最初の読み込みが実際に使う量の目安。"""
    by, total, all_ = {}, 0, 0
    for path, name, size in kaggle_env.big_rows(store):
        n = resident(os.path.join(store, 'big', name))
        if n is None:
            return None
        key = path.split(os.sep, 1)[0]
        by[key] = by.get(key, 0) + n
        total += n
        all_ += size
    return {'gb': round(total / 1e9, 2), 'of_gb': round(all_ / 1e9, 2), 'by': sorted(([k, int(v / 1e6)] for k, v in by.items()), key=lambda x: -x[1])[:top]}


def write_speed(path, mb=4096, step=512):
    """その置き場へ mb メガを書く速さ（書き終わりを待たない書き方）。step メガごとの経過秒を返す。途中から遅くなる所が、書き込みが待たされ始める量。"""
    f, buf, marks = os.path.join(path, 'magi_w.bin'), b'\0' * (16 << 20), []
    try:
        t0, n = time.time(), 0
        with open(f, 'wb', buffering=0) as h:
            while n < mb << 20:
                h.write(buf)
                n += len(buf)
                if n % (step << 20) == 0:
                    marks.append(round(time.time() - t0, 2))
        return {'ok': True, 'mb': mb, 'marks': marks, 'mb_s': int(n / 1e6 / max(time.time() - t0, 1e-3))}
    except Exception as e:
        return {'ok': False, 'why': type(e).__name__, 'marks': marks}
    finally:
        try:
            os.remove(f)
        except OSError:
            pass


def can_exec(d):
    """その置き場のファイルを、実行できる形でメモリに映せるか。できない置き場（noexec）では共有ライブラリ（.so）を読み込めない。"""
    import mmap
    p = os.path.join(d, '.magi_exec')
    try:
        with open(p, 'wb') as f:
            f.write(b'\0' * 4096)
        with open(p, 'rb') as f:
            mmap.mmap(f.fileno(), 4096, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_EXEC).close()
        return True
    except (OSError, ValueError):
        return False
    finally:
        try:
            os.remove(p)
        except OSError:
            pass


def system(mb=4096, places=('/tmp', '/kaggle/working', '/kaggle/temp'), step=512):
    """機械の設定と権限（読むだけ。何も変えない）と、置き場ごとの書く速さ。"""
    R = {'vm': {}, 'uid': os.getuid()}
    for k in ('dirty_ratio', 'dirty_background_ratio', 'dirty_bytes', 'dirty_background_bytes', 'dirty_expire_centisecs', 'memfd_noexec'):
        try:
            R['vm'][k] = open('/proc/sys/vm/' + k).read().strip()
        except Exception:
            pass
    R['vm_writable'] = os.access('/proc/sys/vm/dirty_ratio', os.W_OK)
    try:
        st = dict(x.split(':', 1) for x in open('/proc/self/status').read().split('\n') if ':' in x)
        eff = int(st['CapEff'].strip(), 16)
        R['cap_eff'], R['cap_sys_admin'] = '%x' % eff, bool(eff >> 21 & 1)
    except Exception:
        pass
    R['tmpfs'] = []
    try:
        for ln in open('/proc/mounts'):
            a = ln.split()
            if len(a) > 3 and a[2] in ('tmpfs', 'ramfs') and not a[1].startswith(('/proc', '/sys')):
                try:
                    u = shutil.disk_usage(a[1])
                    size = round(u.total / 1e9, 1)
                except Exception:
                    size = None
                R['tmpfs'].append([a[1] if not a[1].startswith('/kaggle/input') else a[1].count('/'), size, 'noexec' in a[3].split(','),
                                   os.access(a[1], os.W_OK), can_exec(a[1]) if os.access(a[1], os.W_OK) else None])
    except Exception:
        pass
    R['tmpfs'] = R['tmpfs'][:20]
    R['loop'] = len(glob.glob('/dev/loop*'))
    R['fuse_dev'] = os.path.exists('/dev/fuse')
    R['mem'] = {}
    try:
        mem = dict(x.split(':')[0:2] for x in open('/proc/meminfo').read().split('\n') if ':' in x)
        R['mem'] = {k: round(int(mem[k].split()[0]) / 1e6, 1) for k in ('MemTotal', 'MemAvailable', 'Cached', 'Dirty', 'Shmem') if k in mem}
    except Exception:
        pass
    R['write'] = {}
    for i, p in enumerate(places):
        if os.path.isdir(p) and os.access(p, os.W_OK):
            R['write'][i] = write_speed(p, mb, step)
    two = [i for i in (0, 1) if R['write'].get(i, {}).get('ok')]
    if len(two) == 2:                                            # 2 つの置き場へ同時に書く（別々の装置なら、合計が速くなる）
        res = {}
        ts = [threading.Thread(target=lambda i=i: res.update({i: write_speed(places[i], mb, step)})) for i in two]
        t0 = time.time()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        R['write_both'] = {'seconds': round(time.time() - t0, 1), 'mb_s': [res.get(i, {}).get('mb_s') for i in two]}
    return R


DLCHECK = r"""
import ctypes, json, os, sys
site, top, rows = sys.argv[1], sys.argv[3], json.load(open(sys.argv[2]))
if top in ('torch', 'nvidia', 'cudnn', 'nccl', 'cuda', 'vllm'):
    import torch
bad, n = [], 0
for path, name, size in rows:
    if path.split(os.sep, 1)[0] != top:
        continue
    n += 1
    try:
        ctypes.CDLL(os.path.join(site, path))
    except OSError as e:
        bad.append([os.path.basename(path), str(e)[-140:]])
print(json.dumps({'n': n, 'bad': bad}))
"""


def dlcheck(py, store, site):
    """大きな共有ライブラリを、置き場の場所から 1 つずつ読み込めるか（部品ごとに別のプロセスで）。リンクのままで読み込めない物を見つけるため。
    GPU の無い機械では GPU のドライバを要る物は読み込めないので、写した形（install-copy）の結果と比べて読む。"""
    rows = kaggle_env.big_rows(store)
    out, lst = {}, os.path.join(os.path.dirname(site), 'magi_rows.json')
    json.dump(rows, open(lst, 'w'))
    for top in sorted(set(r[0].split(os.sep, 1)[0] for r in rows)):
        try:
            p = subprocess.run([py, '-c', DLCHECK, site, lst, top], capture_output=True, text=True, timeout=300)
            out[top] = json.loads(p.stdout.strip().split('\n')[-1]) if p.returncode == 0 else {'rc': p.returncode, 'tail': (p.stderr or '')[-200:]}
        except Exception as e:
            out[top] = {'rc': -1, 'tail': type(e).__name__}
    return out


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


def main(out, t0=None, mode='install', job=None, pattern='/kaggle/input/*/engine', env='/tmp/magi_env', run=None, opener=None, tune=None):
    tune = tune or {}                                            # 机上の試験のときだけ: 書く量や取る量を小さくする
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
    if mode == 'sys':
        R['sys'] = system(**tune)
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
    libs = [os.path.join(d, 'big', r[1]) for r in kaggle_env.big_rows(d)]
    R['shards'] = [round(os.path.getsize(f) / 1e9, 2) for f in tars]
    R['libs'] = [len(libs), round(sum(r[2] for r in kaggle_env.big_rows(d)) / 1e9, 2)]
    if mode.startswith('readx'):                                 # readx-<本数>: 全部を細かく切って並べて読む（冷えた状態で 1 回だけ測れる）
        R['readx'] = read_chunks(tars + libs, max(1, int(mode[6:] or 16)))
        R['ok'] = True
        save()
        return R
    if mode.startswith('both'):                                  # both-<モデルの id>: 保管場所から読むのと、通信で取るのを同時に
        res = {}
        ts = [threading.Thread(target=lambda: res.update(readx=read_chunks(tars + libs, 16))),
              threading.Thread(target=lambda: res.update(net=net(mode[5:], conns=(16, 16), opener=opener, **tune)))]
        c0 = cpu()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        R.update(res, cpu=busy(c0, cpu()))
        R['ok'] = bool(res.get('net', {}).get('ok'))
        save()
        return R
    if mode == 'read':
        R['read1'] = read_all(tars[:1], 1)                       # 1 本だけ（1 本あたりの速さ）
        R['read_rest'] = read_all(tars[1:], max(1, len(tars) - 1))   # 残りを並べて（並べたときの合計の速さ）
        R['read_again'] = read_all(tars[:1], 1)                  # もう一度（メモリに残った分の速さ）
        R['ok'] = True
        save()
        return R
    kw = {'install-lazy': {'warm_threads': 0}, 'install-copy': {'big': 'copy'}}.get(mode, {})
    load = mode[13:] if mode.startswith('install-busy-') else None    # install-busy-<モデルの id>: 読み込みの間、通信で大きな物を取り続ける
    c0 = cpu()
    r = kaggle_env.install(env, pattern, run=run, online=False, **kw)    # 本番と同じ道（冷えた状態から）
    py = r.pop('py', None)
    R['install'] = r
    R['install_cpu'] = busy(c0, cpu())
    R['at_installed'] = round(time.time() - R['t0'], 1)
    R['touched0'] = touched(d)
    save()
    if not r.get('ok'):
        return R
    code = 'import time; t=time.time(); import vllm, torch; print(vllm.__version__, torch.__version__, round(time.time()-t,1))'
    bg, res = None, {}
    if load:                                                     # 本番では、エンジンの立ち上げと重みを読む作業が重なる。そのときの遅れを見る
        bg = threading.Thread(target=lambda: res.update(net=net(load, conns=(16, 16, 16), opener=opener, **tune)), daemon=True)
        bg.start()
        time.sleep(1.0 if not tune else 0)
    try:
        R['import_top'] = importtime(py)                         # 最初の読み込み（どこが長いかも控える）
    except Exception as e:
        R['import_top'] = type(e).__name__
    R['at_imported'] = round(time.time() - R['t0'], 1)
    if bg:
        R['import_busy'] = sh('%s -c "%s"' % (py, code))
        bg.join()
        R['net'] = res.get('net')
    R['touched1'] = touched(d)                                   # 最初の読み込みのあと、大きな部品のどれだけがメモリに載っているか
    R['import2'] = sh('%s -c "%s"' % (py, code))
    R['import3'] = sh('%s -c "%s"' % (py, code))
    R['ok'] = R['import2'][0] == 0
    save()
    if libs and mode in ('install', 'install-copy'):             # 大きな部品を 1 つずつ読み込めるか（リンクの形と写した形を比べる）
        t = time.time()
        R['dlcheck'] = dlcheck(py, d, os.path.join(env, 'lib', 'python' + kaggle_env.PYV, 'site-packages'))
        R['dlcheck_s'] = round(time.time() - t, 1)
        save()
    return R
