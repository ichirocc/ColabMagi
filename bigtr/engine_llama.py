"""llama.cpp（llama-server）でモデルを動かす係。vLLM では載らないモデルと機械の道（T4 の世代で動かす 4 ビットの GGUF など）。python3 bigtr/test_llama.py
受け口は vLLM と同じ形（OpenAI の /v1）なので、訳す側は VllmEngine をそのまま使う。変わるのは、道具の入手、モデルのファイル（GGUF 1 本）、
起動の言葉、残りの長さの数え方だけ。
  fetch_bin   … 道具（llama-server）を置く。公式の release の配布物を、版と SHA-256 を決めて落とす（bigtr/llama_bin.json）
  LlamaEngine … 1 つのモデルを llama-server で動かす。Colab = 道具もモデルも自分で落とす / Kaggle = しまってある物だけを使う（offline=True）
  Router      … モデルごとに、動かす係（vLLM / llama.cpp）を選ぶ。仲立ちからは 1 つの係に見える（models.json の engine が "llama" なら llama.cpp）
先行の例から: GPU 2 枚は既定の「層ごと」（layer）で分ける。「テンソルごと」（tensor）は llama.cpp が試験中としている分け方で、
flash attention と量子化しない KV が要る。MAGI_SPLIT=tensor で切り替えて試せる（既定は layer）。
/health は読み込みの間も 200 を返すので、中身の status が ok になるまで待つ。
外向けの入口は作らない（127.0.0.1 だけ）。文は記録に出さない（llama-server は既定の細かさでは要求の中身を記録しない）。"""
import glob, hashlib, json, os, re, shlex, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import engine_vllm

HERE = os.path.dirname(os.path.abspath(__file__))
PIN = os.path.join(HERE, 'llama_bin.json')
SPLITS = ('layer', 'tensor', 'none')
# 記憶不足の印になる言葉（llama.cpp の記録から。GPU の記憶切れ、載せる場所の確保の失敗）
MEMORY_WORDS = (b'out of memory', b'failed to allocate', b'unable to allocate', b'insufficient memory')
ARG_WORDS = (b'invalid argument', b'unknown argument', b'unrecognized', b'error: unknown')   # 起動の言葉を知らないと言われたときの印
OPTIONAL = (['--no-webui'], ['--no-slots'], ['--reasoning-format', 'none'])                  # 無くても動く起動の言葉（版が替わって通らなければ外す）
DRIVER_DIRS = ('/usr/lib64-nvidia', '/usr/local/nvidia/lib64', '/usr/local/cuda/lib64')      # ドライバーの部品がある場所（Colab、Kaggle）
WHY = re.compile(r'\b(error|failed|unable|cannot|unknown|unsupported|not supported)\b', re.I)
OFFLOAD = re.compile(rb'offloaded (\d+)/(\d+) layers to GPU')                                 # llama.cpp が自分で書く「GPU に載せた層の数」


def pin(path=None) -> dict:
    with open(path or PIN, encoding='utf-8') as f:
        return json.load(f)


def has_gpu(run=subprocess.run) -> bool:
    try:
        r = run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        return r.returncode == 0 and bool(r.stdout.split())
    except Exception:
        return False


def gpu_used_mb(run=subprocess.run):
    """GPU の記憶の、いま使われている量の合計（MB）。読めなければ None。"""
    try:
        r = run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        return sum(int(x) for x in r.stdout.split()) if r.returncode == 0 and r.stdout.split() else None
    except Exception:
        return None


def marker_path() -> str:
    return os.path.join(os.environ.get('MAGI_TMP') or '/tmp', 'magi_llama.json')


def read_marker() -> dict:
    """先に置いた道具の場所（Kaggle のまとめ訳で、つなぐ段が書く）。無ければ空。"""
    try:
        with open(marker_path(), encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write_marker(d: dict) -> None:
    with open(marker_path(), 'w', encoding='utf-8') as f:
        json.dump(d, f)


def _get(url, dst, want, note=None, tries=3, opener=urllib.request.urlopen):
    """1 本落として SHA-256 を確かめる。返り: (合ったか, 実際の SHA-256, だめな理由)。合わない物は残さない。"""
    got, why = None, 'fetch'
    for turn in range(tries):
        h, part = hashlib.sha256(), dst + '.part'
        try:
            with opener(urllib.request.Request(url, headers={'User-Agent': 'magi-bigtr'}), timeout=60) as r, open(part, 'wb') as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
                    h.update(buf)
                    if note:
                        note(len(buf))
            got = h.hexdigest()
            if got == want:
                os.replace(part, dst)
                return True, got, None
            why = 'sha256'                         # 中身が決めた物と違う: 使わない。落とし直しても同じなので、やり直さない
            break
        except Exception as e:                     # 通信が切れた: 少し待ってやり直す
            why = 'fetch: ' + type(e).__name__
            time.sleep(2 + 3 * turn)
        finally:
            try:
                os.remove(part)
            except OSError:
                pass
    return False, got, why


def _extract(tar_path, dst) -> None:
    """展開する。置き場の外へ出る名前やリンクは受け付けない。"""
    with tarfile.open(tar_path) as t:
        try:
            t.extractall(dst, filter='data')
        except TypeError:                          # filter を知らない古い Python: 自分で確かめる
            base = os.path.realpath(dst)
            for m in t.getmembers():
                p = os.path.realpath(os.path.join(dst, m.name))
                if not (p == base or p.startswith(base + os.sep)) or m.isdev() or ((m.issym() or m.islnk()) and os.path.isabs(m.linkname)):
                    raise RuntimeError('bad tar')
            t.extractall(dst)


def _find(dst):
    """展開した中から llama-server の場所と、共有ライブラリのある場所の並びを探す。無ければ None。"""
    server, libs = None, set()
    for dp, _, fn in os.walk(os.path.join(dst, 'x')):
        for f in fn:
            if f == 'llama-server' and server is None:
                server = os.path.join(dp, f)
            if f.endswith('.so') or '.so.' in f:
                libs.add(dp)
    return {'bin': os.path.dirname(server), 'libs': sorted(libs)} if server else None


def fetch_bin(dst, kind, p=None, get=None, progress=None) -> dict:
    """道具を dst に置く: 公式の配布物を落とし、SHA-256 を確かめ、展開する。印（BIN_OK）が同じ版・同じ種類・同じ中身なら何もしない。
    kind = cuda / cpu。返り: {ok, bin（llama-server のある場所）, libs（共有ライブラリのある場所の並び）, tag, kind, how, seconds, why}"""
    t0 = time.time()
    p = p or pin()
    files = (p.get('sets') or {}).get(kind) or []
    out = {'ok': False, 'tag': p.get('tag'), 'kind': kind}
    if not files or not all(f.get('sha256') for f in files):
        return dict(out, why='unpinned')           # 中身を決めていない物は落とさない
    want = ' '.join([str(p.get('tag')), kind] + [f['sha256'] for f in files])
    mark = os.path.join(dst, 'BIN_OK')
    try:
        with open(mark, encoding='utf-8') as f:
            same = f.read() == want
        found = _find(dst) if same else None
        if found:
            return dict(out, ok=True, how='kept', seconds=0.0, **found)
    except OSError:
        pass
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.join(dst, 'dl'))
    total, done = sum(int(f.get('bytes') or 0) for f in files) or 1, [0]

    def note(n):
        done[0] += n
        if progress:
            progress('install', min(99, int(100 * done[0] / total)))
    try:
        for f in files:
            ok, sha, why = (get or _get)('%s/%s/%s' % (p['base'], p['tag'], f['file']), os.path.join(dst, 'dl', f['file']), f['sha256'], note)
            if not ok:
                return dict(out, why=why, file=f['file'], sha256=sha, seconds=round(time.time() - t0, 1))
        for f in files:
            _extract(os.path.join(dst, 'dl', f['file']), os.path.join(dst, 'x'))
        shutil.rmtree(os.path.join(dst, 'dl'), ignore_errors=True)
        found = _find(dst)
        if not found:
            return dict(out, why='no_server', seconds=round(time.time() - t0, 1))
        os.chmod(os.path.join(found['bin'], 'llama-server'), 0o755)
        with open(mark, 'w', encoding='utf-8') as f:
            f.write(want)
    except Exception as e:
        return dict(out, why='unpack: ' + type(e).__name__, seconds=round(time.time() - t0, 1))
    return dict(out, ok=True, how='fetched', seconds=round(time.time() - t0, 1), mb=int(done[0] / 1e6), **found)


def pcopy(src, dst, threads=16, chunk=32 << 20):
    """大きなファイル 1 本を、細かく切って threads 本で並べて写す（Kaggle の保管場所は並べて読むと速い）。返り: 全部写せたか。"""
    size = os.path.getsize(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as f:
        f.truncate(size)
    todo, lock, bad = list(range(0, size, chunk))[::-1], threading.Lock(), [False]

    def go():
        while not bad[0]:
            with lock:
                if not todo:
                    return
                off = todo.pop()
            want, n = min(chunk, size - off), 0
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
            if n != want:
                bad[0] = True
    ts = [threading.Thread(target=go, daemon=True) for _ in range(max(1, threads))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return not bad[0]


class LlamaEngine(engine_vllm.VllmEngine):
    memory_words = MEMORY_WORDS
    server_words = ('llama-server',)

    def __init__(self, specs, work='/content/bigtr', bin_dir=None, split=None, port=None, cpu=None, slots=None, ctx=None,
                 offline=False, local=None, get_bin=None, **kw):
        super().__init__(specs, work=work, port=port or int(os.environ.get('MAGI_LLAMA_PORT') or 8212), **kw)
        mark = {} if bin_dir or os.environ.get('MAGI_LLAMA_BIN') else read_marker()
        self.bin_dir = bin_dir or os.environ.get('MAGI_LLAMA_BIN') or mark.get('bin') or ''
        self.libs = list(mark.get('libs') or [])
        self.split = split or os.environ.get('MAGI_SPLIT', 'layer')
        if self.split not in SPLITS:
            self.split = 'layer'
        self.cpu = cpu                              # None = 落とすときに GPU の有無で決める
        self._slots, self._ctx = slots, ctx
        self.offline, self.local = offline, local   # offline = しまってある物だけを使う / local = モデルを手元へ写す置き場（保管場所から直接は読まない）
        self._get_bin = get_bin or fetch_bin
        self.lean, self.placed, self.bin = False, {}, {}
        if 'start' not in kw:
            self._start = self._spawn
        if 'fetch' not in kw:
            self._fetch = self._gguf_fetch

    # ---- 機械に合わせた形 ----
    def is_cpu(self) -> bool:
        if self.cpu is None:
            self.cpu = not has_gpu()
        return self.cpu

    @property
    def slots(self) -> int:                         # 同時に訳す口の数。GPU = 8（仲立ちが 1 度に送る数）、CPU = 2
        return int(self._slots or os.environ.get('MAGI_LLAMA_SLOTS') or (2 if self.is_cpu() else 8))

    @property
    def ctx(self) -> int:                           # 全部の口を合わせた長さ。1 口 = 1024（1 文の上限）
        return int(self._ctx or 1024 * self.slots)

    @property
    def http_timeout(self) -> int:
        return 900 if self.is_cpu() else 120

    # ---- 落とす ----
    def _gguf_fetch(self, model, progress) -> str:
        g = self.specs[model].get('gguf') or {}
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            with open(f'{self.work}/pip.log', 'ab') as log:
                subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True, stdout=log, stderr=subprocess.STDOUT)
            from huggingface_hub import hf_hub_download
        f = hf_hub_download(g['repo'], g['file'], revision=g.get('rev'), cache_dir=f'{self.work}/hf')
        if g.get('bytes') and os.path.getsize(f) != g['bytes']:
            raise RuntimeError('gguf size')
        return os.path.dirname(f)

    def _place(self, model, d) -> str:
        """しまってあるモデルの使い方: local があれば手元へ並べて写す（保管場所から直接読むと、飛び飛びの読み出しが遅い）。写せなければそのまま使う。"""
        if not self.local or os.environ.get('MAGI_GGUF') == 'direct':
            self.placed = {'how': 'direct'}
            return d
        src = self.gguf(model, d)
        dst = os.path.join(self.local, os.path.basename(src))
        t0, size = time.time(), os.path.getsize(src)
        try:
            if not (os.path.exists(dst) and os.path.getsize(dst) == size):
                os.makedirs(self.local, exist_ok=True)
                if shutil.disk_usage(self.local).free < size + (300 << 20) or not pcopy(src, dst):
                    raise OSError('copy')
            sec = time.time() - t0
            self.placed = {'how': 'copy', 'gb': round(size / 1e9, 2), 'seconds': round(sec, 1), 'mb_s': int(size / 1e6 / max(sec, 1e-3))}
            return self.local
        except OSError:
            try:
                os.remove(dst)
            except OSError:
                pass
            self.placed = {'how': 'direct', 'copy': 'failed'}
            return d

    def download(self, model, progress) -> None:
        os.makedirs(self.work, exist_ok=True)
        if not (self.bin_dir and os.path.exists(os.path.join(self.bin_dir, 'llama-server'))):
            progress('install', 0)
            self.bin = self._get_bin(os.path.join(self.work, 'llama_bin'), 'cpu' if self.is_cpu() else 'cuda', progress=progress)
            if not self.bin.get('ok'):
                raise RuntimeError('llama bin: %s' % self.bin.get('why'))
            self.bin_dir, self.libs = self.bin['bin'], list(self.bin.get('libs') or [])
        if model in self.path:
            return
        kept = engine_vllm.stored(model)            # 先にしまってあれば（CPU の段で落とした物）、落とさずにそれを使う
        if kept:
            self.path[model] = self._place(model, kept)
            return
        if self.offline:
            raise RuntimeError('not stored')        # まとめ訳では落とさない（GPU の時間を落とすのに使わない）
        total, stop = self.specs[model].get('size_gb', 0) * 1e9, [False]

        def watch():                                # 落とした量を置き場の大きさで見る（おおよその進み）
            while not stop[0]:
                got = 0
                for d, _, fs in os.walk(f'{self.work}/hf'):
                    for f in fs:
                        try:
                            got += os.path.getsize(os.path.join(d, f))
                        except OSError:
                            pass
                if total:
                    progress('download', min(99, int(100 * got / total)))
                time.sleep(2)
        w = threading.Thread(target=watch, daemon=True)
        w.start()
        try:
            self.path[model] = self._fetch(model, progress)
        finally:
            stop[0] = True
            w.join()

    # ---- 読み込む ----
    def gguf(self, model, path) -> str:
        want = (self.specs[model].get('gguf') or {}).get('file')
        if want and os.path.exists(os.path.join(path, want)):
            return os.path.join(path, want)
        found = sorted(glob.glob(os.path.join(path, '*.gguf')))
        if not found:
            raise RuntimeError('no gguf')
        return found[0]

    def command(self, model, path) -> list:
        cpu = self.is_cpu()
        cmd = [os.path.join(self.bin_dir, 'llama-server'), '-m', self.gguf(model, path), '--alias', model,
               '--host', '127.0.0.1', '--port', str(self.port),
               '-ngl', '0' if cpu else '99', '-c', str(self.ctx), '-np', str(self.slots),      # 口の数 x 1024 = 1 文の上限
               '--seed', '0', '--jinja']            # 会話の形は、モデルのファイルが持つ型を使う（Hy-MT3 は既定で「考えない」）
        if cpu:
            cmd += ['-t', str(os.cpu_count() or 4)]
        else:
            cmd += ['--split-mode', self.split]
            if self.split == 'tensor':               # 試験中の分け方に要る設定（llama.cpp の docs/multi-gpu.md）
                cmd += ['-fa', 'on', '-ctk', 'f16', '-ctv', 'f16']
        if not self.lean:
            cmd += [x for o in OPTIONAL for x in o]
        return cmd + shlex.split(os.environ.get('MAGI_LLAMA_ARGS', ''))

    def _spawn(self, model, path):
        dirs = [self.bin_dir] + [d for d in self.libs if d != self.bin_dir] + [d for d in DRIVER_DIRS if os.path.isdir(d)]
        env = dict(os.environ, LD_LIBRARY_PATH=':'.join(dirs + [os.environ.get('LD_LIBRARY_PATH', '')]).strip(':'))   # 一緒に置いた .so を見つけさせる
        log = open(f'{self.work}/vllm.log', 'ab')   # 記録の名前は vLLM と同じ（diag が読む）
        self.gpu_before = None if self.is_cpu() else gpu_used_mb()      # 起こす前に GPU で使われていた記憶（あとで、増えた分を見る）
        return subprocess.Popen(self.command(model, path), stdout=log, stderr=subprocess.STDOUT, env=env)

    def _alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + '/health', timeout=2) as r:
                return r.status == 200 and json.loads(r.read().decode('utf-8')).get('status') == 'ok'
        except Exception:
            return False

    def _log_part(self, most=400000) -> bytes:
        try:
            with open(f'{self.work}/vllm.log', 'rb') as f:
                f.seek(max(getattr(self, 'log_from', 0), os.path.getsize(f.name) - most))
                return f.read()
        except OSError:
            return b''

    def load(self, model, progress, wait_s=900, alive=None) -> None:
        try:
            super().load(model, progress, wait_s, alive)
        except MemoryError:
            raise
        except RuntimeError:
            if self.lean or not any(w in self._log_part().lower() for w in ARG_WORDS):
                raise
            self.lean = True                        # 起動の言葉を知らないと言われた（版の違い）: 無くても動く物を外して、1 回だけやり直す
            self.retried = (self.diag().get('why') or [])[-3:]   # やり直しの前に、断られた行を控える（次の起動で、記録の目印が先へ進む）
            super().load(model, progress, wait_s, alive)
        self._on_gpu(model)

    def _on_gpu(self, model) -> None:
        """GPU で動かすはずのとき、モデルが本当に GPU に載ったかを確かめる。
        GPU 用の部品を読めないと、llama.cpp は黙って CPU で動く（訳は出るが、桁違いに遅い）。その形では使わない。
        見る物は 2 つ: llama.cpp が自分で書く「載せた層の数」と、起こす前から増えた GPU の記憶。層の数が書いてあればそれで決め、無ければ記憶の量で決める。"""
        self.gpu_mb = self.offload = None
        if self.is_cpu():
            return
        m = OFFLOAD.findall(self._log_part())
        self.offload = [int(m[-1][0]), int(m[-1][1])] if m else None
        after = gpu_used_mb()
        self.gpu_mb = None if after is None else max(0, after - (getattr(self, 'gpu_before', None) or 0))
        try:
            need = os.path.getsize(self.gguf(model, self.path[model])) / 1e6 * 0.5
        except (OSError, RuntimeError, KeyError):
            need = None
        if self.offload[0] == 0 if self.offload else (need is not None and self.gpu_mb is not None and self.gpu_mb < need):
            self.unload()
            raise RuntimeError('no gpu offload')

    def diag(self, n=1500) -> dict:
        out = super().diag(n)
        rows = [ln.strip()[-300:] for ln in self._log_part().decode('utf-8', 'replace').splitlines() if WHY.search(ln) and ln.isascii()]
        if rows:                                    # llama.cpp は例外の名前でなく「error: …」と書く: その行を手がかりに足す（ASCII の行だけ。終わりに近い方から）
            out['why'] = list(dict.fromkeys(list(out.get('why') or []) + rows[-8:]))[-8:]
        if self.bin:
            out['llama'] = {k: self.bin.get(k) for k in ('tag', 'kind', 'how', 'why', 'seconds') if k in self.bin}
        if getattr(self, 'retried', None):
            out['retried'] = self.retried
        if getattr(self, 'gpu_mb', None) is not None:
            out['gpu_mb'] = self.gpu_mb             # 読み込みで増えた、GPU の記憶（MB）
        if getattr(self, 'offload', None):
            out['offload'] = self.offload           # GPU に載せた層の数 [載せた数, 全部の数]
        return out

    # ---- 訳す ----
    def _room(self, messages, kwargs):
        """この指示のあとに残る長さ（トークン）。llama-server の数え方: 会話の型に入れた文（/apply-template）を区切る（/tokenize）。"""
        try:
            text = self._post('/apply-template', {'messages': messages})['prompt']
            return self.ctx // self.slots - len(self._post('/tokenize', {'content': text})['tokens'])
        except Exception:
            return None

    def _room_text(self, prompt):
        try:
            return self.ctx // self.slots - len(self._post('/tokenize', {'content': prompt, 'add_special': True})['tokens'])
        except Exception:
            return None

    def _ask(self, path, body):
        # 前に訳した文の計算を使い回させない: 使い回すと、同じ文でも、直前に何を訳したかで計算の端数が変わり、訳が変わることがある
        return super()._ask(path, dict(body, cache_prompt=False))

    def translate_batch(self, items: list) -> list:
        if getattr(self, '_pool_n', 8) != self.slots:    # 口の数だけ同時に送る（それより多く送ると、サーバーの中で待つ間に時間切れになる）
            self.pool, self._pool_n = ThreadPoolExecutor(max(1, self.slots)), self.slots
        return list(self.pool.map(self._one, items))


class Router:
    """モデルごとに、動かす係を選ぶ（models.json の engine が "llama" なら llama.cpp、ほかは vLLM）。仲立ちからは 1 つの係に見える。
    GPU は 1 つなので、別の係のモデルは先に降ろす。"""
    overlap = True

    def __init__(self, specs, work='/content/bigtr', vllm=None, llama=None):
        self.specs = specs
        self.kinds = {'vllm': vllm or engine_vllm.ColabEngine(specs, work=work),
                      'llama': llama or LlamaEngine(specs, work=os.path.join(work, 'llama'))}
        self.cur = self.last = None                 # cur = いまモデルを載せている係 / last = 最後に準備を頼んだ係（失敗の手がかりは、こちらに聞く）

    def of(self, model):
        return self.kinds['llama' if (self.specs.get(model) or {}).get('engine') == 'llama' else 'vllm']

    def warm(self):
        w = getattr(self.kinds['vllm'], 'warm', None)
        return w() if callable(w) else None

    def download(self, model, progress) -> None:
        e = self.last = self.of(model)
        os.makedirs(e.work, exist_ok=True)
        return e.download(model, progress)

    def load(self, model, progress, *a, **k) -> None:
        e = self.of(model)
        for other in self.kinds.values():
            if other is not e:
                other.unload()
        self.cur, self.last = None, e
        e.load(model, progress, *a, **k)
        self.cur = e

    def unload(self) -> None:
        for e in self.kinds.values():
            e.unload()
        self.cur = None

    def translate_batch(self, items: list) -> list:
        if self.cur is None:
            raise RuntimeError('no model')
        return self.cur.translate_batch(items)

    def __getattr__(self, name):                    # ほかの問い合わせ（diag、took、marks、how など）は、いま動かしている係へ
        if name in ('kinds', 'cur', 'last', 'specs'):
            raise AttributeError(name)
        return getattr(self.cur or self.last or self.kinds['vllm'], name)
