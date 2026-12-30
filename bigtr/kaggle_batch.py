"""Kaggle のまとめ訳: 用件のファイルを読み、訳して、返事のファイルを書いて終わる。待ち続けない。入口も開かない。
  python3 bigtr/kaggle_batch.py <用件.jsonl> <返事.jsonl>
用件のファイルは通信の取り決め v1 の「file」の形（1 行目が prepare。どのモデルかは、その行で利用者が決めた id）。
モデルは CPU の段でしまってある物だけを使う（MAGI_STORE）。会話の文は画面にも記録にも出さない（数だけ出す）。
返事の隣に 2 つ書く（どちらも会話の文は入らない）:
  diag.json  … 動かす前の機械のようす（GPU の名前と枚数、ドライバの版、記憶、置き場の空き、部品の版）。思わぬ失敗の手がかり
  times.json … 段ごとの秒数、行の数、どの用件の物か（job）"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import middle, filecarrier, engine_offline

BATCH = 64            # 1 度にモデルへ渡す文の数。まとめ訳は急がないので、会話用（4）より大きくして、まとめて計算させる


def gpus_and_vram():
    try:
        mibs = [int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                                               capture_output=True, text=True, timeout=10).stdout.split()]
        return max(1, len(mibs)), sum(mibs) * 1.048576 / 1000 - 2.5 * (len(mibs) - 1)
    except Exception:
        return 1, 0.0


def diag():
    """機械のようす（会話の文は入らない）。どれかが読めなくても、読めた分だけ返す。"""
    d = {'python': '%d.%d.%d' % sys.version_info[:3]}
    try:
        import platform
        d['libc'], d['kernel'] = '-'.join(platform.libc_ver()), os.uname().release.split('-')[0]
    except Exception:
        pass
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,driver_version', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=10)
        d['gpus'] = [x.strip() for x in r.stdout.strip().split('\n') if x.strip()]
    except Exception as e:
        d['gpus'] = 'none: ' + type(e).__name__
    try:
        mem = dict(x.split(':')[0:2] for x in open('/proc/meminfo').read().split('\n') if ':' in x)
        d['ram_gb'] = round(int(mem['MemTotal'].split()[0]) / 1e6, 1)
        d['ram_free_gb'] = round(int(mem['MemAvailable'].split()[0]) / 1e6, 1)
        d['cores'] = os.cpu_count()
    except Exception:
        pass
    import shutil
    for name, path in (('tmp_free_gb', '/tmp'), ('work_free_gb', '/kaggle/working')):
        try:
            d[name] = round(shutil.disk_usage(path).free / 1e9, 1)
        except Exception:
            pass
    try:
        from importlib import metadata
        d['parts'] = {}
        for p in ('vllm', 'torch', 'transformers', 'runai-model-streamer'):
            try:
                d['parts'][p] = metadata.version(p)
            except Exception:
                pass
    except Exception:
        pass
    try:                                             # つないだ保管場所の形（どんな種類の置き場か、名前は出さずに数だけ）
        fs = {}
        for ln in open('/proc/mounts'):
            a = ln.split()
            if len(a) > 2 and a[1].startswith('/kaggle/input'):
                fs[a[2]] = fs.get(a[2], 0) + 1
        d['input_fs'] = fs
    except Exception:
        pass
    return d


class Echo:
    """試し用: モデルも GPU も使わない。通り道（置く、動かす、受け取る）だけを確かめる。"""
    step = 0
    def download(self, m, progress): pass
    def load(self, m, progress): pass
    def unload(self): pass
    def translate_batch(self, items): return ['試し（%s→%s）: %s' % (s, t, x) for s, t, x, e in items]


def libs_used(text=None, big=8 << 20, size_of=None):
    """このまとめ訳の間に実際に読み込まれた、大きな共有ライブラリの名前と、使われた量（MB）: {名前: MB}。
    置き場は問わない（写した物も、保管場所につないだままの物も拾う。保管場所の通し番号は名前から外す）。
    次の回から「つなぐ物」を使った物だけに絞るための記録（名前だけ。会話の文は入らない）。text と size_of は机上の試験用。"""
    import re
    used = {}
    size_of = size_of or os.path.getsize
    try:
        if text is not None:
            blobs = [text]
        else:
            sid, blobs = os.getsid(0), []
            for pid in [x for x in os.listdir('/proc') if x.isdigit()]:
                try:
                    if os.getsid(int(pid)) == sid:
                        blobs.append(open('/proc/%s/smaps' % pid).read())
                except Exception:
                    pass
        sizes = {}
        for blob in blobs:
            mine, name = {}, None
            for ln in blob.split('\n'):
                m = re.match(r'^[0-9a-f]+-[0-9a-f]+ \S+ \S+ \S+ \S+(?:\s+(\S.*))?$', ln)
                if m:                                # 区画の見出しの行（場所の無い区画もある）
                    path, name = m.group(1) or '', None
                    base = os.path.basename(path)
                    if path.startswith('/') and ('.so' in base):
                        if path not in sizes:
                            try:
                                sizes[path] = size_of(path)
                            except OSError:
                                sizes[path] = 0
                        if sizes[path] >= big:
                            name = re.sub(r'^\d{4}-', '', base)
                elif name and ln.startswith('Rss:'):
                    mine[name] = mine.get(name, 0) + int(ln.split()[1])
            for k, v in mine.items():
                used[k] = max(used.get(k, 0), v)
    except Exception:
        pass
    return {k: round(v / 1024, 1) for k, v in sorted(used.items())}


# エンジンが動かしながら作る物の置き場（vLLM 0.36.0 の snapshot/runtime.py が挙げている場所と、CUDA のドライバーの作り置き）
CACHE_ROOTS = (('vllm', 'VLLM_CACHE_ROOT', '~/.cache/vllm'), ('triton', 'TRITON_CACHE_DIR', '~/.triton/cache'),
               ('flashinfer', 'FLASHINFER_CACHE_DIR', '~/.cache/flashinfer'), ('humming', None, '~/.humming'),
               ('nv', 'CUDA_CACHE_PATH', '~/.nv/ComputeCache'), ('inductor', 'TORCHINDUCTOR_CACHE_DIR', None))


def cache_roots():
    import glob, tempfile
    out = []
    for key, env, dflt in CACHE_ROOTS:
        d = (os.environ.get(env) if env else None) or dflt
        if d:
            out.append((key, os.path.expanduser(d)))
    if not os.environ.get('TORCHINDUCTOR_CACHE_DIR'):
        out += [('inductor%d' % n, d) for n, d in enumerate(sorted(glob.glob(os.path.join(tempfile.gettempdir(), 'torchinductor_*'))))]
    return out


def caches(side, limit_mb=64, top=8):
    """エンジンが動かしながら作った物（GPU 向けに組み立てた計算の部品、測った記憶の割り当てなど）を、置き場ごとに数える: {置き場: [数, MB]}。
    合計が小さければ caches.tar にまとめて出力へ写す。毎回作り直しているなら、次の回から持ち込めば、その時間を省ける。
    会話の文は入らない（計算の部品と数字だけ）。"""
    import tarfile
    out, total, have = {'roots': {}, 'top': {}}, 0.0, []
    try:
        for key, d in cache_roots():
            rows = []
            for dp, _, fn in os.walk(d):
                for f in fn:
                    try:
                        rows.append((os.path.getsize(os.path.join(dp, f)), os.path.relpath(os.path.join(dp, f), d)))
                    except OSError:
                        pass
            mb = sum(r[0] for r in rows) / 1e6
            out['roots'][key] = [len(rows), round(mb, 1)]
            if rows:
                out['top'][key] = [[rel[-80:], round(size / 1000)] for size, rel in sorted(rows, reverse=True)[:top]]
                total += mb
                have.append((key, d))
        out['mb'] = round(total, 1)
        if have and total <= limit_mb:
            with tarfile.open(os.path.join(side, 'caches.tar'), 'w') as t:
                for key, d in have:
                    t.add(d, arcname=key)
            out['saved'] = True
    except Exception as e:
        out['why'] = type(e).__name__
    return out


def read_bin():
    import engine_llama
    return engine_llama.read_marker()


def llama_engine(specs, side, v):
    """llama.cpp の係と、仲立ちに知らせる記憶の大きさ。モデルは、しまってある物を手元へ写して使う（置き場は、出力の置き場の下で
    あとから消される所。入らなければ tmp）。GPU が無い機械では、確かめ用の合図（MAGI_LLAMA_CPU=1）があるときだけ CPU で動かす。"""
    import engine_llama, kaggle_env
    tmp = os.environ.get('MAGI_TMP') or '/tmp'
    cpu = not engine_llama.has_gpu()
    if cpu and os.environ.get('MAGI_LLAMA_CPU') == '1':
        try:
            mem = dict(x.split(':')[0:2] for x in open('/proc/meminfo').read().split('\n') if ':' in x)
            v = int(mem['MemAvailable'].split()[0]) / 1e6 / 0.92          # 仲立ちの「載るか」の見方に、空いているメモリを当てる
        except Exception:
            v = 0.0
    env = engine_llama.read_marker().get('env') or kaggle_env.pick_env(os.environ.get('MAGI_OUT') or '/kaggle/working', tmp)[0]
    local = os.path.join(env, 'gguf') if os.path.dirname(env) != tmp.rstrip('/') else os.path.join(tmp, 'magi_gguf')
    return engine_llama.LlamaEngine(specs, work=os.path.join(tmp, 'magi_llama_work'), offline=True, cpu=cpu, local=local), v


def uptime():
    try:
        return int(float(open('/proc/uptime').read().split()[0]))
    except Exception:
        return -1


def clock(engine, marks):
    """エンジンの各段（探す、載せる、訳す）の始まりと終わりの時刻を控える。合計の時間の内訳を出すため。"""
    for name in ('download', 'load', 'translate_batch'):
        def wrap(f=getattr(engine, name), name=name):
            def g(*a, **k):
                m = marks.setdefault(name, [time.time(), 0, 0, 0.0])
                t = time.time()
                try:
                    return f(*a, **k)
                finally:
                    m[1] = time.time(); m[2] += 1; m[3] += m[1] - t
            return g
        setattr(engine, name, wrap())


def main(src, dst, engine=None, vram=None, wait_s=None, batch=BATCH):
    t_start, up_start, marks = time.time(), uptime(), {}
    side = os.path.dirname(os.path.abspath(dst))
    wait_s = wait_s or 60 * float(os.environ.get('MAGI_MAX_MIN') or 660)   # ここまでに終わらなければ、訳せた分だけ書いて終わる
    specs = {m['id']: m for m in json.load(open(HERE + '/models.json', encoding='utf-8'))['models'] if m.get('vllm') is not None or m.get('prompt')}
    n, v = gpus_and_vram()
    v = float(os.environ.get('MAGI_VRAM_GB') or v)
    echo = os.environ.get('MAGI_ECHO') == '1'
    try:
        json.dump(dict(diag(), echo=echo, vram_gb=round(v, 1), job=os.environ.get('MAGI_JOB') or None), open(os.path.join(side, 'diag.json'), 'w'))
    except Exception:
        pass
    llama = not echo and engine is None and (specs.get(engine_offline.model_of(src)) or {}).get('engine') == 'llama'
    if llama:                                                            # llama.cpp で動かすモデル（GGUF）: サーバーをこの機械の中だけで立てて訳す
        engine, v = llama_engine(specs, side, v)
    engine = engine or (Echo() if echo else engine_offline.OfflineEngine(specs, gpus=n))
    if echo:
        specs, v = {'echo': {'name': '試し（訳さない）', 'size_gb': 0}}, 99.0
    clock(engine, marks)
    mid = middle.Middle([{'id': i, 'name': m.get('name', i), 'score': m.get('score'), 'size_gb': m.get('size_gb', 0), 'caps': list(m.get('caps') or [])} for i, m in specs.items()],
                        engine, boot='k%d' % int(time.time()), own=[('ja', 'ne', 'こんにちは')], carriers=('file',),
                        max_batch=batch, vram_gb=v if vram is None else vram, overlap=False)   # まとめ訳は、どの係でも 1 回にまとめて渡す
    mid.hub.window = batch                                               # まとめ訳は、受け付ける数も 1 度に渡す数に合わせる
    mid.hub.max_min = max(mid.hub.max_min, int(wait_s / 60) + 10)        # 仲立ちの時間切れより先に、こちらの上限で終わらせる
    mid.hub.idle_min = max(mid.hub.idle_min, int(wait_s / 60) + 10)
    t0 = time.time()
    with open(src, encoding='utf-8') as f, open(dst, 'w', encoding='utf-8') as o:
        def write(s):
            o.write(s + '\n'); o.flush()                                 # 途中で止められても、訳せた分は残る
        st = filecarrier.run(mid, [x for x in f.read().split('\n') if x.strip()], write, wait_s=wait_s)
    mid.close()
    st['seconds'] = int(time.time() - t0)
    st['job'] = os.environ.get('MAGI_JOB') or None
    st['step'] = getattr(engine, 'step', 0)
    st['fast'] = bool(getattr(engine, 'fast', False))
    st['loader'] = getattr(engine, 'loader', None)
    st['phase'], st['error'] = mid.hub.phase, mid.hub.error
    st['warm'] = dict(getattr(engine, 'warm', None) or {})         # 保管場所から重みを読んだ大きさと秒数
    if llama:                                                      # llama.cpp の係のようす（道具の版、モデルの置き方、口の数。会話の文は入らない）
        st['llama'] = {'cpu': bool(engine.cpu), 'slots': engine.slots, 'ctx': engine.ctx, 'lean': engine.lean, 'fell': engine.fell, 'placed': engine.placed,
                       'gpu_mb': getattr(engine, 'gpu_mb', None), 'offload': getattr(engine, 'offload', None),
                       'bin': {k: v for k, v in (engine.bin or read_bin()).items() if k in ('tag', 'kind', 'set', 'fit', 'how', 'why', 'first', 'seconds')}}
    st['why'] = list(mid.hub.error_why or [])[:6]                  # 準備が失敗した手がかり（例外の名前と、起動の記録の ASCII の行だけ）
    st['libs_used'] = libs_used()                                  # 実際に読み込まれた大きな部品（次から、先に読む物を絞る材料）
    st['caches'] = {} if echo else caches(side)                    # エンジンが作った計算の部品の作り置き（次から持ち込めるかを見る材料）
    span = lambda k: round(marks[k][1] - marks[k][0], 1) if k in marks and marks[k][1] else None
    st['times'] = {'t_start': int(t_start), 't_end': int(time.time()), 'up_start': up_start, 'up_end': uptime(),
                   'find_s': span('download'), 'load_s': span('load'), 'translate_s': span('translate_batch'),
                   'calls': marks.get('translate_batch', [0, 0, 0])[2], 'gen_s': round(marks.get('translate_batch', [0, 0, 0, 0.0])[3], 1),
                   't_env': int(float(os.environ.get('MAGI_T0') or 0)) or None}
    try:                                             # 返事の隣に、段ごとの秒数を書く（会話の文は入らない）
        json.dump(st, open(os.path.join(side, 'times.json'), 'w'))
    except Exception:
        pass
    print(json.dumps(st))                            # 数だけ（行の数、こわれた行、残り、かかった秒）
    sys.stdout.flush()
    if os.environ.get('MAGI_HARD_EXIT') == '1':      # 書き終えたら、すぐ終わる（エンジンの後片付けで止まって GPU の時間を使わないように）
        os._exit(0)
    engine.unload()
    return st


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
