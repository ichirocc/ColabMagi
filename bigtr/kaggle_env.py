"""Kaggle でエンジン（vLLM）を先にしまい、GPU の機械ではつなぐだけにする。python3 bigtr/test_kaggle_env.py
  store(out)            … CPU の段。別の置き場に入れ終わった部品を、何本かの tar にして out へ置き、最後に印 ENGINE_OK を書く
  install(env, pattern) … GPU の段。しまった tar を並べて展開する。無い・版が合わない・こわれているときは通信で入れる（遅いが動く）
Kaggle に元からある部品は触らない（別の置き場 env に入れる）。
大きな共有ライブラリ（.so で BIG_MIN 以上。全体の大半）は tar に入れず、そのままの形で big/ にしまう。つなぐときは展開も写しもせず、
置き場から保管場所の実物へリンクを張り、中身を並べて読んでメモリに載せておく（warm）。
  実測（Kaggle の CPU、2026-12-30）: 保管場所からは並べて読むと毎秒 約 800 MB で読めるのに、ディスクへは毎秒 約 200 MB でしか書けず、
  全部をディスクへ展開すると 48 秒かかった。メモリの上の置き場（/dev/shm）は 20 秒で展開できたが、そこの共有ライブラリは読み込めない（noexec）。
  保管場所（gcsfuse）は読み込める置き場で、1 度読んだ中身は開き直してもメモリに残る。だから「書かずに読むだけ」にする。
  先に読んでおかないと、使う所だけを少しずつ取りに行くので遅い（Google の案内も、重みは先にまとめて読む形を勧めている）。
実測（Kaggle の CPU、2026-12-30）: 部品（wheel）から入れ直すと 226 秒、入れ終わった形を動かして読み込むと 3 秒。だから入れ終わった形でしまう。
ファイルは約 10 万個あるので、そのままは置かずに tar にまとめる。"""
import glob, json, os, shutil, subprocess, sys, threading, time

PKGS = ['vllm', 'numba', 'huggingface_hub', 'runai-model-streamer']
PYV = '%d.%d' % sys.version_info[:2]
MUST = ['vllm/__init__.py', 'torch/__init__.py']        # 展開のあと、これが無ければ使わない
BIG_MIN = 8 << 20                                       # これ以上の共有ライブラリは tar に入れず、そのままの形でしまう
FIRST = ('torch', 'nvidia', 'cudnn', 'nccl', 'cuda', 'vllm', 'triton')   # 先に読む順（いちばん上の名前）。最初の読み込みで要る物から


def _run(cmd, run=None):
    r = (run or subprocess.run)(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout or '')[-800:] + (r.stderr or '')[-800:]


def venv(env, run=None):
    """空の置き場（pip なし）を作り、部品を入れる場所を返す。"""
    rc, tail = _run([sys.executable, '-m', 'venv', '--without-pip', env], run)
    site = os.path.join(env, 'lib', 'python' + PYV, 'site-packages')
    if rc == 0:
        os.makedirs(site, exist_ok=True)
    return rc, tail, site


def is_lib(path):
    b = os.path.basename(path)
    return b.endswith('.so') or '.so.' in b


def bigs(site, big_min=BIG_MIN):
    """そのままの形でしまう大きな共有ライブラリ（リンクは除く）を、先に読む順に並べて返す: [(場所, 大きさ)]。"""
    out = []
    for dp, dn, fn in os.walk(site):
        for f in fn:
            p = os.path.join(dp, f)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if is_lib(f) and not os.path.islink(p) and st.st_size >= big_min:
                out.append((os.path.normpath(os.path.relpath(p, site)), st.st_size))
    rank = lambda path: FIRST.index(path.split(os.sep, 1)[0]) if path.split(os.sep, 1)[0] in FIRST else len(FIRST)
    return sorted(out, key=lambda x: (rank(x[0]), -x[1], x[0]))


def lists(site, n, skip=()):
    """部品のファイルを、大きさがほぼ等しい n 組に分ける（名前の順のまま区切る）。skip = 入れない物（そのままの形でしまう分）。"""
    items, skip = [], set(skip)
    for dp, dn, fn in os.walk(site):
        rel = os.path.relpath(dp, site)
        for d in dn:
            if os.path.islink(os.path.join(dp, d)):
                items.append((os.path.normpath(os.path.join(rel, d)), 0))
        for f in fn:
            try:
                items.append((os.path.normpath(os.path.join(rel, f)), os.lstat(os.path.join(dp, f)).st_size))
            except OSError:
                pass
    items = sorted(x for x in items if x[0] not in skip)
    total = sum(s for _, s in items) or 1
    out, acc = [[] for _ in range(n)], 0
    for path, size in items:
        out[min(n - 1, acc * n // total)].append(path)
        acc += size
    return [x for x in out if x], len(items), total


def sizes(site, top=25):
    """部品ごとの大きさ（MB）の大きい順。どれが場所を取っているかを見るため。"""
    out = []
    try:
        for name in os.listdir(site):
            p, n = os.path.join(site, name), 0
            if os.path.isdir(p) and not os.path.islink(p):
                for dp, _, fn in os.walk(p):
                    for f in fn:
                        try:
                            n += os.lstat(os.path.join(dp, f)).st_size
                        except OSError:
                            pass
            else:
                try:
                    n = os.lstat(p).st_size
                except OSError:
                    pass
            out.append([name, int(n / 1e6)])
    except OSError:
        pass
    return sorted(out, key=lambda x: -x[1])[:top]


def _copy(src, dst):
    shutil.copyfile(src, dst)
    return os.path.getsize(dst)


def pack(site, out, shards=8, zst=False, big_min=BIG_MIN):
    """入れ終わった部品を out へ置く（並べて作る）: 大きな共有ライブラリは big/ にそのままの形で、残りは shards 本の tar に。
    big_min=None は全部を tar に入れる（古い形）。zst=True は tar を圧縮する（zstd が要る）。"""
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    big = bigs(site, big_min) if big_min is not None else []
    rows, big_ok = [], True
    if big:
        os.makedirs(os.path.join(out, 'big'), exist_ok=True)
        rows = [[path, '%04d-%s' % (i, os.path.basename(path)), size] for i, (path, size) in enumerate(big)]
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda r: _copy(os.path.join(site, r[0]), os.path.join(out, 'big', r[1])), rows))
        big_ok = got == [r[2] for r in rows]
        json.dump(rows, open(os.path.join(out, 'big.json'), 'w'))
    groups, files, total = lists(site, shards, skip=[r[0] for r in rows])
    ps = []
    for i, g in enumerate(groups):
        lst = os.path.join(out, 'list%d' % i)
        open(lst, 'wb').write(b'\0'.join(x.encode('utf-8', 'surrogateescape') for x in g) + b'\0')
        tar = 'tar --null --verbatim-files-from --no-recursion -C "%s" -T "%s" -cf ' % (site, lst)
        name = os.path.join(out, 'engine%d.tar' % i) + ('.zst' if zst else '')
        ps.append(subprocess.Popen(tar + ('- | zstd -q -3 -T2 -o "%s"' % name if zst else '"%s"' % name), shell=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    bad = [p.wait() for p in ps]
    for i in range(len(groups)):
        os.remove(os.path.join(out, 'list%d' % i))
    names = sorted(f for f in os.listdir(out) if f.startswith('engine') and '.tar' in f)
    gb = sum(os.path.getsize(os.path.join(out, f)) for f in names) / 1e9
    big_gb = sum(r[2] for r in rows) / 1e9
    return {'ok': not any(bad) and len(names) == len(groups) and big_ok, 'files': files + len(rows), 'gb': round(gb + big_gb, 2),
            'raw_gb': round((total + sum(r[2] for r in rows)) / 1e9, 2), 'shards': len(groups), 'zst': bool(zst),
            'seconds': round(time.time() - t0, 1), 'libs': len(rows), 'libs_gb': round(big_gb, 2), 'tar_gb': round(gb, 2)}


def big_rows(store):
    """しまってある大きな共有ライブラリの表: [[置き場での場所, 保管場所での名前, 大きさ]]（先に読む順）。無ければ空。"""
    try:
        return [r for r in json.load(open(os.path.join(store, 'big.json'))) if len(r) == 3]
    except (OSError, ValueError):
        return []


def warm(store, threads=16, chunk=32 << 20, rows=None):
    """大きな共有ライブラリの中身を、表の順に threads 本で並べて読む（メモリに載せるだけ。どこにも書かない）。"""
    rows = big_rows(store) if rows is None else rows
    todo, lock, total = [], threading.Lock(), [0]
    for path, name, size in rows:
        todo += [(os.path.join(store, 'big', name), off) for off in range(0, size, chunk)]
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
            except OSError:
                pass
            with lock:
                total[0] += n
    t0 = time.time()
    ts = [threading.Thread(target=go, daemon=True) for _ in range(max(1, threads))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    sec = time.time() - t0
    return {'gb': round(total[0] / 1e9, 2), 'seconds': round(sec, 1), 'mb_s': int(total[0] / 1e6 / max(sec, 1e-3)), 'files': len(rows),
            'full': total[0] == sum(r[2] for r in rows)}


def unpack(store, site, big='link', warm_threads=16):
    """しまった物をつなぐ: tar は並べて展開し、大きな共有ライブラリは保管場所の実物へリンクを張って、中身を先に読んでおく。
    big = 'link'（リンク。書かない）/ 'copy'（置き場へ写す。遅いが、リンクで読み込めないときの逃げ道）。warm_threads=0 は先に読まない。"""
    t0 = time.time()
    names = sorted(f for f in os.listdir(store) if f.startswith('engine') and '.tar' in f)
    os.makedirs(site, exist_ok=True)
    rows, w, wt = big_rows(store), {}, None
    if rows and big == 'link' and warm_threads:                # tar の展開と同時に読み始める
        wt = threading.Thread(target=lambda: w.update(warm(store, warm_threads, rows=rows)), daemon=True)
        wt.start()
    ps = []
    for f in names:
        src = os.path.join(store, f)
        cmd = ('zstd -dc "%s" | tar --no-same-owner -xf - -C "%s"' if f.endswith('.zst') else 'tar --no-same-owner -xf "%s" -C "%s"') % (src, site)
        ps.append(subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    bad = [p.wait() for p in ps]
    tar_s, big_ok = round(time.time() - t0, 1), True
    try:
        have = {e.name: e.stat().st_size for e in os.scandir(os.path.join(store, 'big'))} if rows else {}
        for path, name, size in rows:
            dst = os.path.join(site, path)
            if have.get(name) != size:
                big_ok = False
                break
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.lexists(dst):
                os.remove(dst)
            if big == 'link':
                os.symlink(os.path.join(store, 'big', name), dst)
            else:
                shutil.copyfile(os.path.join(store, 'big', name), dst)
    except OSError:
        big_ok = False
    if wt:
        wt.join()
    ok = bool(names) and not any(bad) and big_ok and all(os.path.exists(os.path.join(site, m)) for m in MUST)
    return {'ok': ok, 'shards': len(names), 'seconds': round(time.time() - t0, 1), 'tar_s': tar_s, 'libs': len(rows) if big_ok else -1,
            'how': big if rows else 'tar', 'warm': w or None}


def store(out, run=None, limit_gb=19.5, build='/tmp/magi_build', shards=8, zst=False, big_min=BIG_MIN):
    t0 = time.time()
    shutil.rmtree(build, ignore_errors=True)
    rc, tail, site = venv(build, run)
    if rc != 0:
        return {'ok': False, 'why': 'venv', 'tail': tail}
    rc, tail = _run([sys.executable, '-m', 'pip', '--python', os.path.join(build, 'bin', 'python'), 'install', '-q', '--compile'] + PKGS, run)
    if rc != 0:
        return {'ok': False, 'why': 'install', 'tail': tail}
    if not all(os.path.exists(os.path.join(site, m)) for m in MUST):
        return {'ok': False, 'why': 'no_vllm', 'tail': tail}
    install_s = round(time.time() - t0, 1)
    big = sizes(site)
    shutil.rmtree(out, ignore_errors=True)
    r = pack(site, out, shards, zst, big_min)
    shutil.rmtree(build, ignore_errors=True)
    if not r['ok']:
        return {'ok': False, 'why': 'pack', 'tail': ''}
    if r['gb'] > limit_gb:
        return {'ok': False, 'why': 'too_big', 'gb': r['gb']}
    json.dump({'python': PYV, 'form': 'tar', 'shards': r['shards'], 'zst': r['zst'], 'files': r['files'], 'pkgs': PKGS, 'libs': r['libs']},
              open(os.path.join(out, 'ENGINE_OK'), 'w'))
    return dict(r, install_s=install_s, seconds=int(time.time() - t0), big=big)


def stores(pattern=None):
    """印（ENGINE_OK）の読める置き場を全部: [(場所, 印の中身)]。置き場が 1〜2 段深くても探す。"""
    out = []
    pats = [x for x in (pattern or os.environ.get('MAGI_ENGINE_STORE', '')).split(':') if x]
    for pat in [y for x in pats for y in [x] + ([x.replace('/*/', '/*/*/', 1), x.replace('/*/', '/*/*/*/', 1)] if '/*/' in x else [])]:
        for d in sorted(glob.glob(pat)):
            try:
                out.append((d, json.load(open(os.path.join(d, 'ENGINE_OK')))))
            except Exception:
                pass
    return out


def found(pattern=None):
    """しまってある部品の置き場（印があり、Python の版が同じ物）。無ければ None。"""
    for d, ok in stores(pattern):
        if ok.get('python') == PYV and ok.get('form') == 'tar' and (not ok.get('zst') or shutil.which('zstd')):
            return d
    return None


def install(env, pattern=None, run=None, online=True, big=None, warm_threads=None):
    """env に入れて、その Python の場所と、どう入れたか（stored / online）を返す。
    online=False のときは、しまった物が使えなければ入れ直さずに失敗を返す（GPU の時間を準備に使わない）。
    big / warm_threads は unpack と同じ（言わなければ MAGI_BIG、MAGI_ENGINE_WARM、無ければ link と 16 本）。"""
    py = os.path.join(env, 'bin', 'python')
    t0 = time.time()
    big = big or os.environ.get('MAGI_BIG') or 'link'
    warm_threads = int(os.environ.get('MAGI_ENGINE_WARM') or 16) if warm_threads is None else warm_threads
    shutil.rmtree(env, ignore_errors=True)
    rc, tail, site = venv(env, run)
    if rc != 0:
        return {'ok': False, 'why': 'venv', 'tail': tail}
    d, how, un = found(pattern), 'online', None
    if d:
        un = unpack(d, site, big, warm_threads)
        if un['ok']:
            how = 'stored'
        else:                                               # こわれた展開は捨てて、通信で入れ直す
            shutil.rmtree(site, ignore_errors=True)
            os.makedirs(site, exist_ok=True)
    if how == 'online' and not online:
        other = sorted({str(ok.get('python')) for _, ok in stores(pattern)}) if not d else []      # 置き場はあるのに Python の版が違う = しまい直しが要る
        return {'ok': False, 'why': 'unpack' if d else 'python' if other else 'no_store', 'seconds': int(time.time() - t0), 'unpack_s': un and un['seconds'],
                'py_here': PYV, 'py_store': other}
    if how == 'online':
        rc, tail = _run([sys.executable, '-m', 'pip', '--python', py, 'install', '-q', '--compile'] + PKGS, run)
        if rc != 0:
            return {'ok': False, 'why': 'install', 'tail': tail}
    more = {k: un[k] for k in ('tar_s', 'libs', 'warm') if un and how == 'stored'}
    return dict({'ok': True, 'how': how, 'py': py, 'seconds': int(time.time() - t0), 'unpack_s': un and un['seconds'],
                 'big_how': un['how'] if un and how == 'stored' else None}, **more)
