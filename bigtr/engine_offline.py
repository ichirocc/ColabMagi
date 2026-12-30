"""サーバーを立てずに、vLLM をプログラムの中から直接呼ぶ係（Kaggle のまとめ訳用）。python3 bigtr/test_offline.py
先行の例（Kaggle のコンペで 32B の AWQ を T4 の 2 枚に載せたノートブック）の設定をそのまま使う:
  2 枚にまたがる / 半精度 / GPU の記憶の 9 割 / 起動時の作り込みを省く（enforce_eager）。
モデルは落とさない。CPU の段でしまってある物（engine_vllm.stored）だけを使う = GPU の時間を落とすのに使わない。
受け口（ポート）は開かない。渡された文を訳して返すだけ。

重みの読み方（vLLM 0.36.0 の中身を読んで決めた。どれが速いかは GPU の機械でまだ測っていない）:
  prefetch  … 既定。vLLM 自身が、重みのファイルを何本も並べて先にメモリへ読む（1 回読むだけで済む）
  threads   … 重みのファイルを並べて読み込む（enable_multithread_load）
  streamer  … Run:ai の読み方（GPU ごとに全部を読むので、保管場所が遅いと不利になりうる）
  plain     … 何も足さない
MAGI_LOADER で選ぶ。選んだ読み方が使えなければ plain に戻す（記憶不足は別扱いで、段を下げて載せ直す）。"""
import os, sys, time
import engine_vllm
from engine_vllm import plamo_prompt, chat_prompt, hymt_prompt, clean, rules_of, need_tokens

# disable_custom_all_reduce: 2 枚の GPU の間のやり取りを、vLLM 独自の速い道でなく、標準の道（NCCL）にする。
#   vLLM 0.36.0 は、独自の道が使えるかを自分では確かめず、ドライバーの申告を信じる（VLLM_SKIP_P2P_CHECK の既定が 1）。
#   Kaggle の T4 の 2 枚は GPU どうしを直接つなげない機械なので、申告が外れると立ち上げで止まる。先行の例も切っている。
KAGGLE_T4 = dict(gpu_memory_utilization=0.90, dtype='half', enforce_eager=True, disable_log_stats=True, disable_custom_all_reduce=True)

LADDER = [dict(max_model_len=1024), dict(max_model_len=768, gpu_memory_utilization=0.95), dict(max_model_len=512, gpu_memory_utilization=0.97)]

LOADERS = {
    'prefetch': dict(safetensors_load_strategy='prefetch', safetensors_prefetch_num_threads=16),
    'threads': dict(model_loader_extra_config={'enable_multithread_load': True, 'num_threads': 8}),
    'streamer': dict(load_format='runai_streamer', model_loader_extra_config={'concurrency': 16, 'memory_limit': 4 << 30}),
    'plain': {},
}
MIN_OUT = 64          # 訳に残す最小の長さ（トークン）。これも残らない長い文は断る
# 記憶不足の印になる言葉（vLLM 0.36.0 の中身から）。本物の vLLM は、記憶不足でも呼んだ側には「立ち上げに失敗」
# （Engine core initialization failed）としか返さない。原因は別のプロセスが記録に書くので、記録の、その回に増えた分から見分ける
MEMORY_WORDS = engine_vllm.MEMORY_WORDS


def memory_in_log(path, start=0, most=400000):
    """記録の start バイト目からあとに、記憶不足の言葉があるか（前の回の記録は見ない）。読めなければ False。"""
    try:
        with open(path, 'rb') as f:
            f.seek(max(start, os.path.getsize(path) - most))
            tail = f.read().lower()
        return any(w in tail for w in MEMORY_WORDS)
    except (OSError, TypeError):
        return False


def warm(path, threads=16, chunk=128 << 20, info=None):
    """しまった重みを先に読んでおく（エンジンの立ち上がりと並べて進める）。何本も並べて読む。失敗しても何もしない。
    info に、読んだ大きさ（GB）とかかった秒数を入れる（保管場所から読む速さの実測になる）。"""
    import queue, threading
    info = {} if info is None else info
    q, t0, total = queue.Queue(), time.time(), 0
    try:
        for f in sorted(os.listdir(path)):
            if f.endswith('.safetensors'):
                size = os.path.getsize(os.path.join(path, f))
                total += size
                for off in range(0, size, chunk):
                    q.put((os.path.join(path, f), off))
    except Exception:
        return []
    left = [threads]
    lock = threading.Lock()

    def go():
        while True:
            try:
                f, off = q.get_nowait()
            except queue.Empty:
                break
            try:
                fd = os.open(f, os.O_RDONLY)
                try:
                    n = 0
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
            left[0] -= 1
            if left[0] == 0:
                info.update(gb=round(total / 1e9, 2), seconds=round(time.time() - t0, 1))
    ts = [threading.Thread(target=go, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    return ts


def make_llm(path, spec, gpus, step=None, loader='plain'):
    import vllm
    extra = dict(spec.get('vllm') or {})
    kw = dict(KAGGLE_T4, model=path, tensor_parallel_size=max(1, gpus), seed=0,
              trust_remote_code=bool(extra.get('trust_remote_code', False)))
    kw.update(step or LADDER[0])
    kw.update(LOADERS.get(loader) or {})
    return vllm.LLM(**kw)


class OfflineEngine:
    def __init__(self, specs, gpus=1, make=None, max_tokens=400, store=None):
        self.specs, self.gpus, self.make, self.max_tokens, self.store = specs, gpus, make or make_llm, max_tokens, store
        self.path, self.llm, self.model = {}, None, None
        self.loader = os.environ.get('MAGI_LOADER') or 'prefetch'
        if self.loader not in LOADERS:
            self.loader = 'plain'
        self.warm, self.step, self.max_len = {}, 0, LADDER[0]['max_model_len']
        self.log = os.environ.get('MAGI_LOG') or None    # このプロセスの記録（エンジンの別プロセスも同じ所へ書く）

    def _log_size(self):
        try:
            return os.path.getsize(self.log)
        except (OSError, TypeError):
            return 0

    def _is_memory(self, e, start):
        return isinstance(e, MemoryError) or 'memory' in str(e).lower() or memory_in_log(self.log, start)

    @property
    def fast(self):
        return self.loader != 'plain'

    def download(self, model, progress):
        d = engine_vllm.stored(model, self.store)
        if not d:
            raise RuntimeError('not stored')         # しまっていないモデルは使わない（ここでは落とさない）
        self.path[model] = d
        if os.environ.get('MAGI_WARM', '1') == '1':
            warm(d, info=self.warm)

    def load(self, model, progress):
        if self.model == model and self.llm is not None:
            return
        self.unload()
        err = None
        for n, step in enumerate(LADDER):            # 記憶が足りないときは、文の長さの上限を下げて載せ直す（3 段まで）
            start = self._log_size()
            try:
                try:
                    if self.loader == 'plain':
                        raise LookupError
                    self.llm = self.make(self.path[model], self.specs[model], self.gpus, step, self.loader)
                except Exception as e:
                    if self._is_memory(e, start):
                        raise
                    self.unload(); self.loader = 'plain'     # 選んだ読み方が使えなければ、何も足さない読み方に戻す
                    start = self._log_size()
                    self.llm = self.make(self.path[model], self.specs[model], self.gpus, step, 'plain')
                self.step, self.max_len, err = n, step['max_model_len'], None
                break
            except Exception as e:
                err = e
                self.unload()
                if not self._is_memory(e, start):
                    raise
        if err is not None:
            raise MemoryError()
        self.model = model

    def _prompt(self, item, hist=()):
        src, tgt, text, extra = item
        spec = self.specs[self.model]
        style = spec.get('prompt', 'chat')
        if style == 'plamo':
            return plamo_prompt(tgt, text, src)
        rules = rules_of(spec, extra if isinstance(extra, dict) else {})
        content = (chat_prompt(src, tgt, text, hist, rules) if style == 'chat' else hymt_prompt(tgt, text, hist, rules) if style == 'hymt'
                   else f'<<<source>>>{src}<<<target>>>{tgt}<<<text>>>{text}')
        tok, msg = self.llm.get_tokenizer(), [{'role': 'user', 'content': content}]
        try:
            return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def _room(self, prompt):
        """この文に残る訳の長さ（トークン）。入らない長さなら 0。数えられないときは、上限いっぱいを返す。"""
        try:
            n = len(self.llm.get_tokenizer().encode(prompt))
        except Exception:
            return self.max_tokens
        room = self.max_len - n - 8
        return 0 if room < MIN_OUT else min(self.max_tokens, room)

    def _fit(self, item):
        """指示と、訳に残る長さ。前の文（参考。会話の形のモデルだけ）は、訳の分が残るだけ新しい方から付ける（文そのものは断らない）。"""
        src, _, text, extra = item
        hist = []
        if self.specs[self.model].get('prompt', 'chat') in ('chat', 'hymt') and isinstance(extra, dict):
            hist = [h for h in (extra.get('history') or []) if isinstance(h, dict)]
        need = need_tokens(src, text, self.max_tokens)
        while True:
            prompt = self._prompt(item, hist)
            room = self._room(prompt)
            if hist and room < need:
                hist = hist[1:]
                continue
            return prompt, room

    def translate_batch(self, items):
        """訳の並びを返す。長すぎて入らない文の所は None（ほかの文はそのまま訳す）。枠の終わりで切れた訳も None（途中までの訳を渡さない）。"""
        import vllm
        plamo = self.specs[self.model].get('prompt') == 'plamo'
        fits = [self._fit(i) for i in items]
        prompts, rooms = [f[0] for f in fits], [f[1] for f in fits]
        keep = [k for k, r in enumerate(rooms) if r > 0]
        out = [None] * len(items)
        if keep:
            sps = [vllm.SamplingParams(temperature=0, max_tokens=rooms[k], seed=0,
                                       stop=['<|plamo:tag|>', '<|plamo:bos|>'] if plamo else None) for k in keep]
            outs = self.llm.generate([prompts[k] for k in keep], sps, use_tqdm=False)
            for k, o in zip(keep, outs):
                if getattr(o.outputs[0], 'finish_reason', None) != 'length':
                    out[k] = clean(items[k][1], o.outputs[0].text)
        return out

    def unload(self):
        self.llm, self.model = None, None
        try:
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass


def model_of(req_file):
    """用件のファイルの中の prepare から、利用者が決めたモデルの id を読む。無ければ None。"""
    import json
    try:
        for ln in open(req_file, encoding='utf-8'):
            if ln.strip():
                b = (json.loads(ln).get('body') or {})
                if b.get('cmd') == 'prepare':
                    return (b.get('args') or {}).get('model')
    except Exception:
        pass
    return None


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == 'warm':
    # エンジンをつないでいる間に、重みを先にメモリへ読んでおく（別のプロセスで並べて進める）:
    #   python engine_offline.py warm <用件.jsonl> [読んだ量と秒数を書くファイル]
    import json
    d = engine_vllm.stored(model_of(sys.argv[2]) or '')
    info = {'found': bool(d), 't_start': int(time.time())}
    for t in (warm(d, info=info) if d else []):
        t.join()
    if len(sys.argv) > 3:
        try:
            json.dump(info, open(sys.argv[3], 'w'))
        except Exception:
            pass
