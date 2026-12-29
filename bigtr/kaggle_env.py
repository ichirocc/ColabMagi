"""Kaggle でエンジン（vLLM）を先にしまい、GPU の機械ではつなぐだけにする。python3 bigtr/test_kaggle_env.py
  store(out)            … CPU の段。別の置き場に入れ終わった部品を、何本かの tar にして out へ置き、最後に印 ENGINE_OK を書く
  install(env, pattern) … GPU の段。しまった tar を並べて展開する。無い・版が合わない・こわれているときは通信で入れる（遅いが動く）
Kaggle に元からある部品は触らない（別の置き場 env に入れる）。
実測（Kaggle の CPU、2026-12-30）: 部品（wheel）から入れ直すと 226 秒、入れ終わった形を動かして読み込むと 3 秒。だから入れ終わった形でしまう。
ファイルは約 10 万個あるので、そのままは置かずに tar にまとめる。"""
import glob, json, os, shutil, subprocess, sys, time

PKGS = ['vllm', 'numba', 'huggingface_hub', 'runai-model-streamer']
PYV = '%d.%d' % sys.version_info[:2]
MUST = ['vllm/__init__.py', 'torch/__init__.py']        # 展開のあと、これが無ければ使わない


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


def lists(site, n):
    """部品のファイルを、大きさがほぼ等しい n 組に分ける（名前の順のまま区切る）。"""
    items = []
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
    items.sort()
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


def pack(site, out, shards=8, zst=False):
    """入れ終わった部品を shards 本の tar にして out へ置く（並べて作る）。zst=True は圧縮する（zstd が要る）。"""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    groups, files, total = lists(site, shards)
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
    return {'ok': not any(bad) and len(names) == len(groups), 'files': files, 'gb': round(gb, 2), 'raw_gb': round(total / 1e9, 2),
            'shards': len(groups), 'zst': bool(zst), 'seconds': round(time.time() - t0, 1)}


def unpack(store, site):
    """しまった tar を並べて展開する。"""
    t0 = time.time()
    names = sorted(f for f in os.listdir(store) if f.startswith('engine') and '.tar' in f)
    os.makedirs(site, exist_ok=True)
    ps = []
    for f in names:
        src = os.path.join(store, f)
        cmd = ('zstd -dc "%s" | tar --no-same-owner -xf - -C "%s"' if f.endswith('.zst') else 'tar --no-same-owner -xf "%s" -C "%s"') % (src, site)
        ps.append(subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    bad = [p.wait() for p in ps]
    ok = bool(names) and not any(bad) and all(os.path.exists(os.path.join(site, m)) for m in MUST)
    return {'ok': ok, 'shards': len(names), 'seconds': round(time.time() - t0, 1)}


def store(out, run=None, limit_gb=19.5, build='/tmp/magi_build', shards=8, zst=False):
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
    r = pack(site, out, shards, zst)
    shutil.rmtree(build, ignore_errors=True)
    if not r['ok']:
        return {'ok': False, 'why': 'pack', 'tail': ''}
    if r['gb'] > limit_gb:
        return {'ok': False, 'why': 'too_big', 'gb': r['gb']}
    json.dump({'python': PYV, 'form': 'tar', 'shards': r['shards'], 'zst': r['zst'], 'files': r['files'], 'pkgs': PKGS},
              open(os.path.join(out, 'ENGINE_OK'), 'w'))
    return dict(r, install_s=install_s, seconds=int(time.time() - t0), big=big)


def found(pattern=None):
    """しまってある部品の置き場（印があり、Python の版が同じ物）。無ければ None。置き場が 1〜2 段深くても探す。"""
    pats = [x for x in (pattern or os.environ.get('MAGI_ENGINE_STORE', '')).split(':') if x]
    for pat in [y for x in pats for y in [x] + ([x.replace('/*/', '/*/*/', 1), x.replace('/*/', '/*/*/*/', 1)] if '/*/' in x else [])]:
        for d in sorted(glob.glob(pat)):
            try:
                ok = json.load(open(os.path.join(d, 'ENGINE_OK')))
                if ok['python'] == PYV and ok.get('form') == 'tar' and (not ok.get('zst') or shutil.which('zstd')):
                    return d
            except Exception:
                pass
    return None


def install(env, pattern=None, run=None, online=True):
    """env に入れて、その Python の場所と、どう入れたか（stored / online）を返す。
    online=False のときは、しまった物が使えなければ入れ直さずに失敗を返す（GPU の時間を準備に使わない）。"""
    py = os.path.join(env, 'bin', 'python')
    t0 = time.time()
    shutil.rmtree(env, ignore_errors=True)
    rc, tail, site = venv(env, run)
    if rc != 0:
        return {'ok': False, 'why': 'venv', 'tail': tail}
    d, how, un = found(pattern), 'online', None
    if d:
        un = unpack(d, site)
        if un['ok']:
            how = 'stored'
        else:                                               # こわれた展開は捨てて、通信で入れ直す
            shutil.rmtree(site, ignore_errors=True)
            os.makedirs(site, exist_ok=True)
    if how == 'online' and not online:
        return {'ok': False, 'why': 'no_store' if not d else 'unpack', 'seconds': int(time.time() - t0), 'unpack_s': un and un['seconds']}
    if how == 'online':
        rc, tail = _run([sys.executable, '-m', 'pip', '--python', py, 'install', '-q', '--compile'] + PKGS, run)
        if rc != 0:
            return {'ok': False, 'why': 'install', 'tail': tail}
    return {'ok': True, 'how': how, 'py': py, 'seconds': int(time.time() - t0), 'unpack_s': un and un['seconds']}
