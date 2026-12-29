"""サーバーを立てずに、vLLM をプログラムの中から直接呼ぶ係（Kaggle のまとめ訳用）。python3 bigtr/test_offline.py
先行の例（Kaggle のコンペで 32B の AWQ を T4 の 2 枚に載せたノートブック）の設定をそのまま使う:
  2 枚にまたがる / 半精度 / GPU の記憶の 9 割 / 起動時の作り込みを省く（enforce_eager）。
モデルは落とさない。CPU の段でしまってある物（engine_vllm.stored）だけを使う = GPU の時間を落とすのに使わない。
受け口（ポート）は開かない。渡された文を訳して返すだけ。"""
import os
import engine_vllm
from engine_vllm import plamo_prompt, chat_prompt, clean

KAGGLE_T4 = dict(gpu_memory_utilization=0.90, dtype='half', enforce_eager=True, disable_log_stats=True)


LADDER = [dict(max_model_len=1024), dict(max_model_len=768, gpu_memory_utilization=0.95), dict(max_model_len=512, gpu_memory_utilization=0.97)]


FAST = dict(load_format='runai_streamer', model_loader_extra_config={'concurrency': 16, 'memory_limit': 4 << 30})   # 重みを並べて読む（NVIDIA の測定で 48 秒 → 14 秒、15 GB のモデル）


def warm(path, threads=16, chunk=128 << 20, info=None):
    """しまった重みを先に読んでおく（エンジンの立ち上がりと並べて進める）。何本も並べて読む。失敗しても何もしない。
    info に、読んだ大きさ（GB）とかかった秒数を入れる（保管場所から読む速さの実測になる）。"""
    import queue, threading, time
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


def make_llm(path, spec, gpus, step=None, fast=False):
    import vllm
    extra = dict(spec.get('vllm') or {})
    kw = dict(KAGGLE_T4, model=path, tensor_parallel_size=max(1, gpus), seed=0,
              trust_remote_code=bool(extra.get('trust_remote_code', False)))
    kw.update(step or LADDER[0])
    if fast:
        kw.update(FAST)
    return vllm.LLM(**kw)


class OfflineEngine:
    def __init__(self, specs, gpus=1, make=None, max_tokens=400, store=None):
        self.specs, self.gpus, self.make, self.max_tokens, self.store = specs, gpus, make or make_llm, max_tokens, store
        self.path, self.llm, self.model = {}, None, None
        self.fast = os.environ.get('MAGI_FAST', '1') == '1'
        self.warm = {}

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
            try:
                try:
                    if not self.fast:
                        raise LookupError
                    self.llm = self.make(self.path[model], self.specs[model], self.gpus, step, True)
                except MemoryError:
                    raise
                except Exception as e:
                    if 'memory' in str(e).lower():
                        raise
                    self.unload(); self.fast = False     # 速い読み方が使えなければ、ふつうの読み方に戻す
                    self.llm = self.make(self.path[model], self.specs[model], self.gpus, step)
                self.step, err = n, None
                break
            except Exception as e:
                err = e
                self.unload()
                if 'memory' not in str(e).lower():
                    raise
        if err is not None:
            raise MemoryError()
        self.model = model

    def _prompt(self, item):
        src, tgt, text, _ = item
        style = self.specs[self.model].get('prompt', 'chat')
        if style == 'plamo':
            return plamo_prompt(tgt, text)
        content = chat_prompt(src, tgt, text) if style == 'chat' else f'<<<source>>>{src}<<<target>>>{tgt}<<<text>>>{text}'
        tok, msg = self.llm.get_tokenizer(), [{'role': 'user', 'content': content}]
        try:
            return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def translate_batch(self, items):
        import vllm
        plamo = self.specs[self.model].get('prompt') == 'plamo'
        sp = vllm.SamplingParams(temperature=0, max_tokens=self.max_tokens, seed=0,
                                 stop=['<|plamo:tag|>', '<|plamo:bos|>'] if plamo else None)
        outs = self.llm.generate([self._prompt(i) for i in items], sp, use_tqdm=False)
        return [clean(i[1], o.outputs[0].text) for i, o in zip(items, outs)]

    def unload(self):
        self.llm, self.model = None, None
        try:
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
