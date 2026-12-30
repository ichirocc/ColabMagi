"""Kaggle でエンジン（vLLM）を先にしまい、GPU の機械ではつなぐだけにする。python3 bigtr/test_kaggle_env.py
  store(out)            … CPU の段。別の置き場に入れ終わった部品を、何本かの tar にして out へ置き、最後に印 ENGINE_OK を書く
  install(env, pattern) … GPU の段。しまった tar を並べて展開する。無い・版が合わない・こわれているときは通信で入れる（遅いが動く）
Kaggle に元からある部品は触らない（別の置き場 env に入れる）。
大きな共有ライブラリ（.so で BIG_MIN 以上。全体の大半）は tar に入れず、そのままの形で big/ にしまう。つなぐときは、tar の展開と同時に、
細かく切って並べて置き場へ写す（big='copy'。いまの決まり）。保管場所の実物へリンクを張って中身を先に読むだけの形（big='link'）も残してある。
  実測（Kaggle の CPU、2026-12-30）: 保管場所（gcsfuse）からは並べて読むと毎秒 約 800 MB で読める（CPU が頭打ち）。全部を tar にして /tmp へ
  展開すると 48 秒。リンクの形は、つなぐのは 9〜21 秒で済むが、最初の読み込みが 3 秒から 40〜130 秒に延びた（読んでおいた中身が、
  読み込みのときにメモリから消える。先に読まなければ 470 秒）。だからリンクの形は決まりにしない。
  1 本ずつ順に写す形（3 回目までの copy）は 50 秒。
  4 回目の実測: 並べて写す形でも /tmp に置くと 45 秒（4 GB を超えると書き込みが約 20 秒止まる）、最初の読み込みは 10 秒。出力の置き場
  （/kaggle/working）に置くと 23 秒、最初の読み込みは 3 秒。だから置き場は pick_env で決める（出力の置き場の下。使い終わったら必ず消す）。
  立ち上げで要る大きな部品は 67 個のうち 16 個（3.1 GB）。そのうち 1 つでもリンクのままにすると、最初の読み込みが 25〜47 秒に延びた。
実測（Kaggle の CPU、2026-12-30）: 部品（wheel）から入れ直すと 226 秒、入れ終わった形を動かして読み込むと 3 秒。だから入れ終わった形でしまう。
ファイルは約 10 万個あるので、そのままは置かずに tar にまとめる。"""
import glob, json, os, shutil, subprocess, sys, threading, time

PKGS = ['vllm', 'numba', 'huggingface_hub', 'runai-model-streamer']
PYV = '%d.%d' % sys.version_info[:2]
MUST = ['vllm/__init__.py', 'torch/__init__.py']        # 展開のあと、これが無ければ使わない
BIG_MIN = 8 << 20                                       # これ以上の共有ライブラリは tar に入れず、そのままの形でしまう
FIRST = ('torch', 'nvidia', 'cudnn', 'nccl', 'cuda', 'vllm', 'triton')   # 先に読む順（いちばん上の名前）。最初の読み込みで要る物から


def pick_env(out='/kaggle/working', tmp='/tmp', need_gb=13.0, name='.magi_env'):
    """エンジンを置く場所を決める: (置き場, 出力の置き場の下かどうか)。
    出力の置き場は書き続けても速いが、残した物は Kaggle が出力として保存してしまう。だから呼ぶ側が、使い終わったら必ず消す。
    出力の置き場が無い・書けない・空きが need_gb に足りないときは、tmp の下に置く（遅いが、消し忘れても出力に残らない）。"""
    try:
        if os.path.isdir(out) and os.access(out, os.W_OK) and shutil.disk_usage(out).free >= need_gb * 1e9:
            return os.path.join(out, name), True
    except OSError:
        pass
    return os.path.join(tmp, 'magi_env'), False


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


def copy_big(store, site, rows, threads=16, chunk=32 << 20):
    """大きな共有ライブラリを、細かく切って threads 本で並べて置き場へ写す。1 切れごとに開き直す（保管場所は、開いた 1 本を頭から順に読むときが速い）。
    写した合計のバイト数と、1 つでも失敗したかを返す。"""
    todo, lock, total, bad = [], threading.Lock(), [0], [False]
    for path, name, size in rows:
        dst = os.path.join(site, path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst):
            os.remove(dst)
        with open(dst, 'wb') as f:
            f.truncate(size)
        todo += [(os.path.join(store, 'big', name), dst, off, min(chunk, size - off)) for off in range(0, size, chunk)]
    todo.reverse()

    def go():
        while not bad[0]:
            with lock:
                if not todo:
                    return
                src, dst, off, want = todo.pop()
            n = 0
            try:
                fd, out = os.open(src, os.O_RDONLY), os.open(dst, os.O_WRONLY)
                try:
                    while n < want:
                        buf = os.pread(fd, min(8 << 20, want - n), off + n)
                        if not buf:
                            break
                        os.pwrite(out, buf, off + n)
                        n += len(buf)
                finally:
                    os.close(fd)
                    os.close(out)
            except OSError:
                pass
            with lock:
                total[0] += n
                if n != want:
                    bad[0] = True
    ts = [threading.Thread(target=go, daemon=True) for _ in range(max(1, threads))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return total[0], bad[0]


def unpack(store, site, big='copy', warm_threads=16, lazy=None):
    """しまった物をつなぐ: tar は並べて展開し、同時に大きな共有ライブラリを用意する。
    big = 'copy'（細かく切って並べて置き場へ写す）/ 'link'（保管場所の実物へリンクを張り、中身を先に読む。書かない）。warm_threads=0 は先に読まない。
    lazy = 正規表現。場所がこれに合う大きな共有ライブラリは、写さず読まず、リンクだけ張る（立ち上げで使わない物。使われたら、その分だけ遅く読まれる）。"""
    import re
    t0 = time.time()
    names = sorted(f for f in os.listdir(store) if f.startswith('engine') and '.tar' in f)
    os.makedirs(site, exist_ok=True)
    rows, w, got, big_ok = big_rows(store), {}, {}, True
    try:
        have = {e.name: e.stat().st_size for e in os.scandir(os.path.join(store, 'big'))} if rows else {}
    except OSError:
        have = {}
    if any(have.get(name) != size for path, name, size in rows):
        rows, big_ok = [], False
    late = [r for r in rows if lazy and re.search(lazy, r[0])]
    now = [r for r in rows if r not in late]
    ps = []
    for f in names:
        src = os.path.join(store, f)
        cmd = ('zstd -dc "%s" | tar --no-same-owner -xf - -C "%s"' if f.endswith('.zst') else 'tar --no-same-owner -xf "%s" -C "%s"') % (src, site)
        ps.append(subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    wt = None
    if now and big == 'copy':                                  # tar の展開と同時に写し始める
        wt = threading.Thread(target=lambda: got.update(zip(('bytes', 'bad'), copy_big(store, site, now))), daemon=True)
    elif now and warm_threads:                                 # tar の展開と同時に読み始める
        wt = threading.Thread(target=lambda: w.update(warm(store, warm_threads, rows=now)), daemon=True)
    t1 = time.time()
    if wt:
        wt.start()
    bad = [p.wait() for p in ps]
    tar_s = round(time.time() - t0, 1)
    if wt:
        wt.join()
    big_s = round(time.time() - t1, 1)
    try:
        for path, name, size in (late if big == 'copy' else rows):
            dst = os.path.join(site, path)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(store, 'big', name), dst)
    except OSError:
        big_ok = False
    if big == 'copy' and now and (got.get('bad') or got.get('bytes') != sum(r[2] for r in now)):
        big_ok = False
    ok = bool(names) and not any(bad) and big_ok and all(os.path.exists(os.path.join(site, m)) for m in MUST)
    return {'ok': ok, 'shards': len(names), 'seconds': round(time.time() - t0, 1), 'tar_s': tar_s, 'libs': len(rows) if big_ok else -1,
            'how': big if rows else 'tar', 'warm': w or None, 'big_s': big_s if wt else None,
            'copied': [len(now), round(sum(r[2] for r in now) / 1e9, 2)] if big == 'copy' and rows else None, 'lazy': len(late)}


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


def llama_model(req=None):
    """用件（まとめ訳の 1 行目の prepare）のモデルが、llama.cpp で動かす物ならその id。違えば None（読めないときも None = これまでどおり vLLM）。"""
    try:
        import engine_offline
        model = engine_offline.model_of(req or os.path.join(os.environ.get('MAGI_TMP') or '/tmp', 'requests.jsonl'))
        here = os.path.dirname(os.path.abspath(__file__))
        specs = {m['id']: m for m in json.load(open(os.path.join(here, 'models.json'), encoding='utf-8'))['models']}
        return model if (specs.get(model) or {}).get('engine') == 'llama' else None
    except Exception:
        return None


def install_llama(env, fetch=None, gpu=None):
    """llama.cpp で動かすモデルのとき: vLLM はつながず、llama-server（版と中身は bigtr/llama_bin.json で固定。どの包みを使うかは engine_llama.plans）を置く。
    置き場は出力の外（tmp の下）。場所は印のファイルに書き、まとめ訳のプロセスが読む。Python は機械に元からある物を使う。"""
    import engine_llama
    t0 = time.time()
    kind = 'cuda' if (engine_llama.has_gpu() if gpu is None else gpu) else 'cpu'
    r = (fetch or engine_llama.fetch_bin)(os.path.join(os.environ.get('MAGI_TMP') or '/tmp', 'magi_llama'), kind)
    info = {k: r.get(k) for k in ('tag', 'kind', 'set', 'host', 'how', 'why', 'first', 'mb', 'file') if r.get(k) is not None}
    if kind == 'cuda':
        info['cuda'] = engine_llama.cuda_seen()
    if not r.get('ok'):
        return {'ok': False, 'why': 'llama', 'llama': info, 'seconds': int(time.time() - t0)}
    engine_llama.write_marker({'bin': r['bin'], 'libs': r.get('libs') or [], 'env': env, 'kind': kind, 'tag': r.get('tag'), 'fit': engine_llama.fit_name(r)})
    return {'ok': True, 'how': 'llama', 'py': sys.executable, 'seconds': int(time.time() - t0), 'unpack_s': None, 'big_how': None, 'llama': info}


def install(env, pattern=None, run=None, online=True, big=None, warm_threads=None, lazy=None):
    """env に入れて、その Python の場所と、どう入れたか（stored / online / llama）を返す。
    online=False のときは、しまった物が使えなければ入れ直さずに失敗を返す（GPU の時間を準備に使わない）。
    big / warm_threads / lazy は unpack と同じ（言わなければ MAGI_BIG、MAGI_ENGINE_WARM、MAGI_BIG_LAZY、無ければ copy と 16 本と「なし」）。
    用件のモデルが llama.cpp で動かす物なら、install_llama に任せる（本文のひな形は変えずに、モデルで道が分かれる）。"""
    if run is None and llama_model():
        return install_llama(env)
    py = os.path.join(env, 'bin', 'python')
    t0 = time.time()
    big = big or os.environ.get('MAGI_BIG') or 'copy'
    lazy = os.environ.get('MAGI_BIG_LAZY') or None if lazy is None else lazy
    warm_threads = int(os.environ.get('MAGI_ENGINE_WARM') or 16) if warm_threads is None else warm_threads
    shutil.rmtree(env, ignore_errors=True)
    rc, tail, site = venv(env, run)
    if rc != 0:
        return {'ok': False, 'why': 'venv', 'tail': tail}
    d, how, un = found(pattern), 'online', None
    if d:
        un = unpack(d, site, big, warm_threads, lazy)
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
    more = {k: un[k] for k in ('tar_s', 'libs', 'warm', 'big_s', 'copied', 'lazy') if un and how == 'stored'}
    return dict({'ok': True, 'how': how, 'py': py, 'seconds': int(time.time() - t0), 'unpack_s': un and un['seconds'],
                 'big_how': un['how'] if un and how == 'stored' else None}, **more)
