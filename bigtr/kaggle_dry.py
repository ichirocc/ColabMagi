"""GPU を使わない下見: しまったエンジンをつないだ機械で、読む速さ・つなぐ時間・最初の読み込みを測る（モデルは使わない）。
  main(out, t0, mode, job)   mode = install（本番と同じ道でつなぐ。大きな部品は並べて写す）/ install-need（立ち上げで使わない部品は写さない）
                                    install-link（写さずにリンクを張って先に読む）/ install-lazy（リンクだけ。先に読まない）
                                    どれも末尾に -work を付けると、置き場を /tmp でなく出力の置き場の下にする（書く速さの違いを見る。終わったら消す）
                                    install-busy-<モデル>（最初の読み込みの間、通信で大きな物を取り続ける）
                                    read・readx-<本数>（保管場所から読む速さだけ）/ cache（読んだ中身が、どんなときにメモリから消えるか）
                                    image（Kaggle に元から入っている部品と道具の一覧）/ net-<モデル>（通信で取る速さ。何も残さない）
                                    both-<モデル>（保管場所と通信を同時に。速さの上限が別々かどうか）/ sys（書く速さ、権限、設定）
                                    disk（置き場ごとの装置と、書き続けたときの速さ）
                                    places（書ける置き場を全部ならべる。出力として保存されない速い置き場があるかを見る）
                                    beside（出力の置き場と同じ装置の上の別の置き場のようす。印を置いて、出力に入るかを見る）
                                    install-beside（その別の置き場へエンジンを置き、消さずに終わる。終わりが見えるまでの時間が延びないかを見る）
                                    model-<モデル>（しまったモデルをつないで: 見つかるか、読む速さ、言葉の区切りとひな形、
                                                   まとめ訳が渡す設定をエンジンが受け付けるか。訳はしない。中身は kaggle_look.py）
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


def write_speed(path, mb=4096, step=512, limit_s=None):
    """その置き場へ mb メガを書く速さ（書き終わりを待たない書き方）。step メガごとの経過秒を返す。途中から遅くなる所が、書き込みが待たされ始める量。
    limit_s を過ぎたら、そこで止める（遅い置き場で時間を使い過ぎない）。"""
    f, buf, marks = os.path.join(path, 'magi_w.bin'), b'\0' * (16 << 20), []
    try:
        t0, n = time.time(), 0
        with open(f, 'wb', buffering=0) as h:
            while n < mb << 20:
                h.write(buf)
                n += len(buf)
                if n % (step << 20) == 0:
                    marks.append(round(time.time() - t0, 2))
                if limit_s and time.time() - t0 > limit_s:
                    break
        return {'ok': True, 'mb': n >> 20, 'marks': marks, 'mb_s': int(n / 1e6 / max(time.time() - t0, 1e-3))}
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


def meminfo(keys=('MemAvailable', 'Cached', 'Dirty', 'Writeback', 'Mapped', 'Shmem')):
    """メモリのようす（GB）。ファイルを開かずに見られるので、読んだ中身がメモリに残っているかの目安になる。"""
    try:
        mem = dict(x.split(':')[0:2] for x in open('/proc/meminfo').read().split('\n') if ':' in x)
        return {k: round(int(mem[k].split()[0]) / 1e6, 2) for k in keys if k in mem}
    except Exception:
        return {}


def place(path):
    """その置き場の装置と設定（保管場所の名前は出さない）: 種類、装置の番号、設定、大きさと空き（GB）、先読みの幅（KB）。"""
    R, best = {}, None
    try:
        for ln in open('/proc/self/mountinfo'):
            a = ln.split()
            if '-' not in a or len(a) < 10:
                continue
            i = a.index('-')
            mp = a[4]
            if (path == mp or path.startswith(mp.rstrip('/') + '/')) and (best is None or len(mp) >= len(best[0])):
                best = (mp, a[2], a[5], a[i + 1], a[i + 2], a[i + 3] if len(a) > i + 3 else '')
    except Exception:
        pass
    if best:
        short = lambda o: ','.join(x if '=' not in x or ('/' not in x and len(x) <= 40) else x.split('=', 1)[0] for x in o.split(','))
        R.update(dev=best[1], opts=best[2], fs=best[3], src=best[4] if best[4].startswith('/dev/') else best[4][:12], sopts=short(best[5])[:300],
                 depth=best[0].count('/'))
        for q in ('/sys/dev/block/%s/queue/rotational', '/sys/dev/block/%s/../queue/rotational'):
            try:
                R['rotational'] = int(open(q % best[1]).read())
                break
            except Exception:
                pass
        try:
            R['ra_kb'] = int(open('/sys/class/bdi/%s/read_ahead_kb' % best[1]).read())
            R['ra_w'] = os.access('/sys/class/bdi/%s/read_ahead_kb' % best[1], os.W_OK)
        except Exception:
            pass
    try:
        u = shutil.disk_usage(path)
        R['gb'] = [round(u.total / 1e9, 1), round(u.free / 1e9, 1)]
    except Exception:
        pass
    return R


def disks(mb=12288, step=512, limit_s=25, places=('/tmp', '/kaggle/working', '/dev/shm'), settle_s=20):
    """置き場ごとの装置と、書き続けたときの速さ。書き終わりを待たない量を超えると、装置の速さまで落ちる。その境目と、落ちたあとの速さを見る。"""
    R = {'place': {}, 'write': {}, 'mem': meminfo()}
    for p in places:
        if not os.path.isdir(p):
            continue
        R['place'][p] = place(p)
        if os.access(p, os.W_OK):
            w = write_speed(p, min(mb, 6144) if R['place'][p].get('fs') == 'tmpfs' else mb, step, limit_s)
            w['dirty_gb'] = meminfo(('Dirty', 'Writeback'))
            R['write'][p] = w
            t = time.time()
            while time.time() - t < settle_s and sum(meminfo(('Dirty', 'Writeback')).values()) > 0.3:      # 次の置き場を、書き残しの無い状態から測る
                time.sleep(0.5)
    return R


BESIDE = ('/kaggle/huggingface', '/kaggle/nbdev')        # 5 回目の実測: 出力の置き場と同じ装置（速い）の上にある、書ける別の置き場


def beside(out='/kaggle/working', cands=BESIDE):
    """出力の置き場と同じ装置の上にある、書ける別の置き場（出力としては保存されない見込みの所）。無ければ None。"""
    try:
        dev = os.stat(out).st_dev
        for c in cands:
            if os.path.isdir(c) and os.access(c, os.W_OK) and os.stat(c).st_dev == dev:
                return c
    except OSError:
        pass
    return None


def beside_look(out='/kaggle/working', cands=BESIDE, hidden='.magi_keep'):
    """別の置き場に元から何があるか（名前だけ）、その置き場を指す設定、を見て、印のファイルを置く（消さない）。
    出力の置き場には隠しフォルダの印も置く。あとで出力の一覧を見れば、どれが出力として保存されるかが分かる。"""
    import re
    R = {'env': {k: v[:80] for k, v in os.environ.items() if v.startswith('/kaggle') and not re.search('KEY|TOKEN|SECRET|PASS', k.upper())},
         'dirs': {}, 'marks': [], 'pick': beside(out, cands)}
    for c in tuple(cands) + (out,):
        try:
            names = sorted(os.listdir(c))
            R['dirs'][c] = {'n': len(names), 'names': [x[:40] for x in names[:12]], 'same_dev': os.stat(c).st_dev == os.stat(out).st_dev}
        except OSError as e:
            R['dirs'][c] = {'err': type(e).__name__}
    for c in cands:
        try:
            open(os.path.join(c, 'magi_mark.txt'), 'w').write('x')
            R['marks'].append(c)
        except OSError:
            pass
    try:
        os.makedirs(os.path.join(out, hidden), exist_ok=True)
        open(os.path.join(out, hidden, 'magi_mark.txt'), 'w').write('x')
        R['hidden'] = hidden
    except OSError:
        pass
    return R


def all_places(mb=6144, step=512, limit_s=12, settle_s=15, most=4, need_gb=12.0,
               extra=('/kaggle/temp', '/kaggle/tmp', '/tmp', '/var/tmp', '/root', '/opt', '/usr/local', '/mnt', '/home', '/run'),
               known=('/', '/tmp', '/kaggle/working', '/dev/shm')):
    """書ける置き場を全部ならべる: つながっている場所の名前（機械に元からある名前だけ。深い所の名前は出さない）、種類、装置、空き、
    書けるか、実行できる形で映せるか。装置がまだ測っていない物で、空きが need_gb 以上ある所は、書き続けたときの速さも測る（most か所まで）。
    出力の置き場は速いが、残した物が出力として保存される。同じくらい速くて保存されない置き場があれば、そちらを使いたい。"""
    R = {'rows': [], 'write': {}}
    seen, cands = set(), []
    try:
        for ln in open('/proc/self/mountinfo'):
            a = ln.split()
            mp = a[4] if len(a) > 4 else ''
            if mp == '/' or (mp.count('/') <= 2 and not mp.startswith(('/proc', '/sys', '/dev/', '/etc/')) and os.path.isdir(mp)):
                cands.append(mp)
    except Exception:
        pass
    made = []
    for p in extra:
        if p in ('/kaggle/temp', '/kaggle/tmp') and not os.path.exists(p):       # 無ければ作ってみる（作れた = 根の置き場の上のただのフォルダ）
            try:
                os.makedirs(p)
                made.append(p)
            except OSError:
                pass
        if os.path.isdir(p):
            cands.append(p)
    done_dev = set()
    for p in cands:
        if p in seen:
            continue
        seen.add(p)
        row = dict(place(p), at=p, made=p in made)
        if not str(row.get('src', '')).startswith('/dev/') and row.get('src') not in ('overlay', 'tmpfs', 'shm', 'proc', 'sysfs', 'none'):
            row.pop('src', None)                                 # 装置でない元（保管場所の名前など）は出さない
        row['w'] = os.access(p, os.W_OK)
        row['x'] = can_exec(p) if row['w'] else None
        R['rows'].append(row)
        if p in known:
            done_dev.add(row.get('dev'))
    for row in R['rows']:
        free = (row.get('gb') or [0, 0])[1]
        if len(R['write']) >= most or not row.get('w') or row.get('dev') in done_dev or free < need_gb or row.get('fs') == 'tmpfs':
            continue
        done_dev.add(row.get('dev'))
        w = write_speed(row['at'], mb, step, limit_s)
        w['dirty_gb'] = meminfo(('Dirty', 'Writeback'))
        R['write'][row['at']] = w
        t = time.time()
        while time.time() - t < settle_s and sum(meminfo(('Dirty', 'Writeback')).values()) > 0.3:
            time.sleep(0.5)
    for p in made:
        try:
            os.rmdir(p)
        except OSError:
            pass
    return R


PROBE = r"""
import ctypes, json, mmap, os, random, sys, time
path, how, t0, ticks, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), [float(x) for x in sys.argv[4].split(',') if x], int(sys.argv[5])
size, rnd, out = os.path.getsize(path), random.Random(7), {'how': how, 'ticks': []}
t = time.time()
if how == 'cdll':
    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        print(json.dumps(dict(out, err=str(e)[-80:])))
        sys.exit(0)
    real, spans = os.path.realpath(path), []
    for ln in open('/proc/self/maps'):
        a = ln.split(None, 5)
        if len(a) == 6 and a[5].strip() == real and a[1].startswith('r'):
            lo, hi = [int(x, 16) for x in a[0].split('-')]
            spans.append((lo, hi))
    if not spans:
        print(json.dumps(dict(out, err='nomap')))
        sys.exit(0)

    def touch(k):
        lo, hi = spans[k % len(spans)]
        ctypes.string_at(lo + rnd.randrange(0, max(1, (hi - lo) // 4096)) * 4096, 1)
else:
    fd = os.open(path, os.O_RDONLY)
    if how == 'dl':
        os.read(fd, 832)
        os.fstat(fd)
    m = mmap.mmap(fd, size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_EXEC)
    os.close(fd)

    def touch(k):
        m[rnd.randrange(0, max(1, size // 4096)) * 4096]
out['open_ms'] = round((time.time() - t) * 1000, 1)
for tick in ticks:
    while time.time() - t0 < tick:
        time.sleep(0.05)
    ms = []
    for k in range(n):
        a = time.time()
        touch(k)
        ms.append((time.time() - a) * 1000)
    out['ticks'].append([round(time.time() - t0, 1), round(sum(ms), 1), round(max(ms), 1)])
print(json.dumps(out))
"""


def cache_life(store, span=150, ticks=(2, 8, 15, 25, 40, 65, 90, 120, 145), n=16, lo=16e6, hi=400e6):
    """保管場所から読んだ中身が、どんなときにメモリから消えるかを確かめる（1 つの場面に 1 つのファイル）。
    場面: idle_a / idle_b（読んだあと何もしない。b は直後の確認もしない）、poll（一定の間隔で開いて確かめる）、hold（開いたままにする）、
    map（別のプロセスが実行できる形で映して、時々さわる）、dl（共有ライブラリの読み込みと同じ手順で映す）、cdll（本当に読み込む）、
    other（途中で別のプロセスが開いて閉じる）、late（途中で別のプロセスが初めて映す）。
    さわる 1 回ごとの待ち時間（ミリ秒）で、メモリから出たのか、保管場所へ取りに行ったのかが分かる。"""
    rows = [r for r in kaggle_env.big_rows(store) if lo <= r[2] <= hi]

    def take(pred=None):
        for i, r in enumerate(rows):
            if pred is None or pred(r):
                return rows.pop(i)
        return rows.pop(0) if rows else None
    sub = {'cdll': take(lambda r: any(k in r[1] for k in ('libcurand', 'libnvJitLink', 'libcufft.', 'libllvmlite', 'libnvrtc.so')))}
    rows.sort(key=lambda r: r[2])                                # 残りは小さい順（読む量を抑える）
    for k in ('map', 'dl', 'late', 'other', 'hold', 'poll', 'idle_a', 'idle_b'):
        sub[k] = take()
    sub = {k: r for k, r in sub.items() if r}
    path = {k: os.path.join(store, 'big', r[1]) for k, r in sub.items()}
    pct = lambda k: None if resident(path[k]) is None else round(100.0 * resident(path[k]) / sub[k][2])
    S = {k: {'name': r[1].split('-', 1)[-1], 'mb': int(r[2] / 1e6)} for k, r in sub.items()}
    R = {'mem0': meminfo(('Cached', 'Mapped')), 'subjects': S, 'poll': [], 'mem': []}

    def read(k):
        t = time.time()
        with open(path[k], 'rb', buffering=0) as h:
            while h.read(8 << 20):
                pass
        S[k]['read_s'] = round(time.time() - t, 1)
    ts = [threading.Thread(target=read, args=(k,)) for k in sub]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    T = time.time()
    for k in sub:
        if k != 'idle_b':
            S[k]['res0'] = pct(k)
    arg = lambda k, how, tk: [sys.executable, '-c', PROBE, path[k], how, str(T), ','.join(str(x) for x in tk), str(n)]
    kids = {k: subprocess.Popen(arg(k, k, ticks), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for k in ('map', 'dl', 'cdll') if k in sub}
    fd = os.open(path['hold'], os.O_RDONLY) if 'hold' in sub else None
    other_at, late_at, every, nxt = span * 0.2, span * 0.47, max(0.2, span / 15.0), 0.0
    while time.time() - T < span:
        t = time.time() - T
        if t >= nxt:
            nxt += every
            R['mem'].append([round(t, 1)] + list(meminfo(('Cached', 'Mapped')).values()))
            if 'poll' in sub:
                R['poll'].append([round(t, 1), pct('poll')])
        if 'other' in sub and t >= other_at and 'other_at' not in S['other']:
            S['other']['other_at'] = round(t, 1)
            subprocess.run([sys.executable, '-c', 'import os,sys; os.close(os.open(sys.argv[1], os.O_RDONLY))', path['other']])
        if 'late' in sub and t >= late_at and 'late' not in kids:
            kids['late'] = subprocess.Popen(arg('late', 'dl', (round(t + span * 0.02, 2), round(t + span * 0.06, 2))), stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, text=True)
        time.sleep(min(0.5, span / 50.0))
    for k, p in kids.items():
        try:
            S[k]['kid'] = json.loads(p.communicate(timeout=60)[0].strip().split('\n')[-1])
        except Exception as e:
            p.kill()
            S[k]['kid'] = {'err': type(e).__name__}
    for k in sub:
        S[k]['res_end'] = pct(k)                                 # hold は、まだ開いたままの状態
    if fd is not None:
        os.close(fd)
        S['hold']['res_closed'] = pct('hold')
    R['mem1'] = meminfo(('Cached', 'Mapped'))
    return R


IMPORT1 = r"""
import json, os, sys, time
t = time.time()
import vllm, torch
inner, names, mb, seen = round(time.time() - t, 1), [], 0, set()
try:
    for ln in open('/proc/self/maps'):
        a = ln.split(None, 5)
        p = a[5].strip() if len(a) == 6 else ''
        if p.startswith('/') and '.so' in p and p not in seen:
            seen.add(p)
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            if size >= int(sys.argv[1]):
                names.append(os.path.basename(p))
                mb += size / 1e6
except Exception:
    pass
print(json.dumps({'v': [str(vllm.__version__), str(torch.__version__)], 'inner': inner, 'big': [len(names), int(mb)], 'names': sorted(names), 'end': time.time()}))
sys.stdout.flush()
"""


def import_once(py, names=False, big_min=kaggle_env.BIG_MIN):
    """別のプロセスでエンジンを読み込む: 全体の秒数（wall）、読み込みの文そのものの秒数（inner）、終わるまでの秒数（exit_s）、
    読み込まれた大きな共有ライブラリの数と合計 MB。names=True で、その名前も返す（立ち上げで要る物の一覧になる）。"""
    t0 = time.time()
    try:
        p = subprocess.run([py, '-c', IMPORT1, str(big_min)], capture_output=True, text=True, timeout=900)
        wall = time.time() - t0
        d = json.loads(p.stdout.strip().split('\n')[-1]) if p.returncode == 0 else {'tail': (p.stderr or '')[-300:]}
        if d.get('end'):
            d['exit_s'] = round(t0 + wall - d.pop('end'), 1)
        if not names:
            d.pop('names', None)
        return dict(d, rc=p.returncode, wall=round(wall, 1))
    except Exception as e:
        return {'rc': -1, 'why': type(e).__name__, 'wall': round(time.time() - t0, 1)}


# install-need で写さない物（立ち上げで使わない見込みの物）。実測（4 回目）: 立ち上げで要る物を 1 つでもリンクのままにすると、最初の読み込みが
# 25〜47 秒遅れる（nvrtc がそうだった。libtorch_cuda が頼っている）。GPU の回で使われた物の一覧（times.json の libs_used）が取れるまで、本番では使わない
LAZY = r'cudnn_(engines|graph|ext|adv|cnn|ops|heuristic)|cutlass|tokenspeed|llvmlite|tilelang|cv2|opencv|z3'


def look_model(model, py, store=None, threads=16, limit_s=420, side=None):
    """しまったモデルを GPU なしで確かめる。見つかるか、保管場所から読む速さ（本番の先読みと同じ読み方）、
    エンジンの python で kaggle_look.py（言葉の区切り、ひな形、設定の受け付け）。訳はしない。"""
    import signal, tempfile
    import engine_offline, engine_vllm
    out = {'ok': False, 'found': False}
    d = engine_vllm.stored(model, store or os.environ.get('MAGI_STORE') or '/kaggle/input/*/models/{id}')
    if not d:
        return out
    names = sorted(os.listdir(d))
    w = [n for n in names if n.endswith('.safetensors')]
    out.update(found=True, files=len(names), weights=len(w), gb=round(sum(os.path.getsize(os.path.join(d, n)) for n in w) / 1e9, 2))
    info = {}
    for th in engine_offline.warm(d, threads=threads, info=info):
        th.join()
    out['read'] = dict(info, mb_s=round(info['gb'] * 1000 / max(info['seconds'], 0.1)) if 'seconds' in info else None)
    side = side or os.path.join(tempfile.gettempdir(), 'magi_look.json')
    try:
        os.remove(side)
    except OSError:
        pass
    t0 = time.time()
    p = subprocess.Popen([py, os.path.join(HERE, 'kaggle_look.py'), d, model, side], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        out['look_rc'] = p.wait(timeout=limit_s)
    except subprocess.TimeoutExpired:
        out['look_rc'] = 'timeout'
    try:
        os.killpg(p.pid, signal.SIGKILL)                             # 立ち上げかけた部品が残っていれば止める
    except Exception:
        pass
    out['look_s'] = round(time.time() - t0, 1)
    try:
        out['look'] = json.load(open(side))
    except Exception:
        out['look'] = {}
    L = out['look']
    out['ok'] = bool((L.get('parts') or {}).get('ok') and (L.get('tok') or {}).get('ok') and (L.get('args') or {}).get('ok')
                     and 'llm' in L and not L['llm'].get('bad_args'))
    return out


def main(out, t0=None, mode='install', job=None, pattern='/kaggle/input/*/engine', env='/tmp/magi_env', run=None, opener=None, tune=None,
         work='/kaggle/working/.magi_env'):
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
    if mode == 'disk':
        R['disk'] = disks(**tune)
        R['ok'] = True
        save()
        return R
    if mode == 'places':
        R['places'] = all_places(**tune)
        R['ok'] = True
        save()
        return R
    if mode == 'beside':
        R['beside'] = beside_look(**tune)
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
    if mode.startswith('model-'):                                # model-<モデルの id>: しまったモデルを、GPU を使わずに確かめる
        r = kaggle_env.install(env, pattern, run=run, online=False)
        py = r.pop('py', None)
        R['install'] = {k: r.get(k) for k in ('ok', 'why', 'how', 'seconds') if k in r}
        R['at_installed'] = round(time.time() - R['t0'], 1)
        save()
        if r.get('ok'):
            R['model'] = look_model(mode[6:], py, **tune)
            R['ok'] = bool(R['model'].get('ok'))
        R['mem_end'] = meminfo()
        save()
        return R
    if mode == 'cache':
        try:
            R['kernel'] = os.uname().release
        except Exception:
            pass
        R['place'] = place(d)
        R['cache'] = cache_life(d, **tune)
        R['ok'] = True
        save()
        return R
    if mode == 'read':
        R['read1'] = read_all(tars[:1], 1)                       # 1 本だけ（1 本あたりの速さ）
        R['read_rest'] = read_all(tars[1:], max(1, len(tars) - 1))   # 残りを並べて（並べたときの合計の速さ）
        R['read_again'] = read_all(tars[:1], 1)                  # もう一度（メモリに残った分の速さ）
        R['ok'] = True
        save()
        return R
    in_work = mode.endswith('-work')                             # 置き場を出力の置き場の下にする（/tmp より速く書けるかを見る）。終わったら必ず消す
    in_beside = mode.endswith('-beside')                         # 出力の置き場と同じ装置の上の、別の置き場に置く。消さずに終わる
    base = mode[:-5] if in_work else mode[:-7] if in_beside else mode
    kw = {'install-link': {'big': 'link'}, 'install-lazy': {'big': 'link', 'warm_threads': 0}, 'install-need': {'lazy': LAZY}}.get(base, {})
    load = base[13:] if base.startswith('install-busy-') else None    # install-busy-<モデルの id>: 読み込みの間、通信で大きな物を取り続ける
    env = work if in_work else env
    if in_beside:
        top = beside(os.path.dirname(work), tune.get('cands', BESIDE))
        R['beside'] = top
        if not top:
            save()
            return R
        env = os.path.join(top, '.magi_env')
        R['beside_had'] = os.path.exists(env)                    # 前の回の物が残っているか（残るなら、回をまたいで持ち越される置き場）
    try:
        c0 = cpu()
        r = kaggle_env.install(env, pattern, run=run, online=False, **kw)    # 本番と同じ道（冷えた状態から）
        py = r.pop('py', None)
        R['install'] = r
        R['install_cpu'] = busy(c0, cpu())
        R['at_installed'] = round(time.time() - R['t0'], 1)
        R['mem_installed'] = meminfo()
        try:
            R['free_gb'] = round(shutil.disk_usage(os.path.dirname(env)).free / 1e9, 1)     # 置いたあとの、その装置の空き
        except OSError:
            pass
        save()
        if not r.get('ok'):
            return R
        bg, res = None, {}
        if load:                                                 # 本番では、エンジンの立ち上げと重みを読む作業が重なる。そのときの遅れを見る
            bg = threading.Thread(target=lambda: res.update(net=net(load, conns=(16, 16, 16), opener=opener, **tune)), daemon=True)
            bg.start()
            time.sleep(1.0 if not tune else 0)
        R['import1'] = import_once(py, names=True)               # 最初の読み込み（つないだ直後。間に何も挟まない）
        R['at_imported'] = round(time.time() - R['t0'], 1)
        R['mem_imported'] = meminfo()
        if bg:
            bg.join()
            R['net'] = res.get('net')
        if r.get('big_how') == 'link' or r.get('lazy'):
            R['touched1'] = touched(d)                           # リンクのままの部品のうち、最初の読み込みのあとメモリに載っている分
        R['import2'] = import_once(py)
        R['import3'] = import_once(py)
        R['ok'] = R['import1'].get('rc') == 0 and R['import2'].get('rc') == 0
        save()
        return R
    finally:
        if in_work:
            t = time.time()
            shutil.rmtree(env, ignore_errors=True)
            R['clean_s'] = round(time.time() - t, 1)
            R['cleaned'] = not os.path.exists(env)
            save()
