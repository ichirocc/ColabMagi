"""仲立ち（middle.py）の「訳す係」の本物: Colab の GPU で vLLM を別のプロセスとして動かし、同じ機械の中だけで呼ぶ。

別のプロセスにする理由: ノートブックの受け口（register_callback）と同じプロセスで重い読み込みをすると、受け口が止まる。
外向けの入口は作らない（127.0.0.1 だけ）。文はログに出さない。モデルの一覧と設定は bigtr/models.json。
実機の Colab ではまだ動かしていない（2026-12-29）。偽のサーバーを相手にした試験は bigtr/test_engine.py。
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# 記憶不足の印になる言葉（vLLM 0.36.0 の中身から: GPU の記憶切れ、文の長さの分の控えが入らない 2 通り）
MEMORY_WORDS = (b'out of memory', b'no available memory for the cache blocks', b'available kv cache memory')
WHY = re.compile(r'\b[A-Z]\w*(Error|Exception)\b: ')   # 例外の名前で始まる説明の行（「RuntimeError: …」）。起動の記録に会話の文は出ない
NE_DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')
NAMES = {'ja': 'Japanese', 'ne': 'Nepali', 'vi': 'Vietnamese'}
PATTERNS = ['*.json', '*.safetensors', '*.jinja', '*.model', '*.txt', 'tokenizer*', '*.py']


def pf(text) -> str:
    """PFML3 の段の中へ入れる文。印（<|plamo:…|>）と同じ形の字が混じっていたら、印に見えない形へ崩す（文が指示の区切りを壊さない）。"""
    return str(text).strip().replace('<|plamo:', '<| plamo:')


def plamo_prompt(tgt: str, text: str, src: str = '', history=(), context: str = '', glossary=(), style: str = '') -> str:
    """PLaMo 3 Translate の指示（PFML3）。書き方と並びは配布元の説明のとおり: 場面の説明 → 前の文と訳の組 → 用語 → 訳す文 → 訳先の言語。
    元の言語（src）は、分かっていればいつも書く。書かないとモデルが文から当てるので、短いネパール語をヒンディー語として読む
    （उहाँ हराउनुभयो「いなくなった」→「負けた」。2026-12-30 に測った）。style（plain / polite）は日本語へ訳すときだけ効く。"""
    lang = '<|plamo:key|>lang<|plamo:val|>'
    out = '<|plamo:tag|>dataset<|plamo:msg|>translation'
    if context:
        out += f'<|plamo:tag|>context<|plamo:msg|>{pf(context)}'
    for h in history or ():
        out += f'<|plamo:tag|>input{lang}{h["src"]}<|plamo:msg|>{pf(h["text"])}<|plamo:tag|>output{lang}{h["tgt"]}<|plamo:msg|>{pf(h["out"])}'
    if glossary:
        out += '<|plamo:tag|>glossary' + ''.join(f'<|plamo:index|>{pf(a)}<|plamo:item|>{pf(b)}' for a, b in glossary)
    out += f'<|plamo:tag|>input{lang + src if src else ""}<|plamo:msg|>{pf(text)}'
    form = f'<|plamo:key|>form<|plamo:val|>{style}' if tgt == 'ja' and style in STYLES else ''
    return out + f'<|plamo:tag|>output{lang}{tgt}{form}<|plamo:msg|>'


STYLES = ('plain', 'polite')      # 取り決めの options.style の値。PLaMo の form と同じ言葉
CONTEXT_CHARS = 200               # 場面の説明の上限（字）


def same_way(history, src: str, tgt: str) -> list:
    """前の文の組を、いま訳す向きにそろえる（PLaMo の決まり: 訳先を決めて頼むときは、前の組も同じ向き）。
    逆向きの組は原文と訳を入れ替える。ほかの言語の組は外す。"""
    out = []
    for h in history or ():
        if (h.get('src'), h.get('tgt')) == (src, tgt):
            out.append(h)
        elif (h.get('tgt'), h.get('src')) == (src, tgt):
            out.append({'src': src, 'tgt': tgt, 'text': h['out'], 'out': h['text']})
    return out


def option(spec: dict, extra: dict, name: str, src: str = ''):
    """要求の options にあればその値、無ければモデルの一覧の値。一覧の値は、元の言語ごとの表でもよい（{"ja": …}）。"""
    o = extra.get('options')
    if isinstance(o, dict) and isinstance(o.get(name), str):
        return o[name]
    v = spec.get(name) or ''
    return (v.get(src) or '') if isinstance(v, dict) else str(v)


def pairs(glossary) -> list:
    """用語の並びを (元の語, 訳) の組にする。形の合わない物は捨てる。"""
    out = []
    for g in glossary or ():
        a, b = (g.get('src'), g.get('tgt')) if isinstance(g, dict) else (g[0], g[1]) if isinstance(g, (list, tuple)) and len(g) > 1 else (None, None)
        if isinstance(a, str) and isinstance(b, str) and a.strip() and b.strip():
            out.append((a, b))
    return out


# 指示に足せる決まり（名前 -> 1 行）。既定はモデルの一覧（models.json の rules）。要求の options.rules（名前の並び）で、その文だけ替えられる
# 訳す言語ごとに決まりの文が違うものは、表（言語 -> 文）で持つ。その言語でなければ足さない
RULES = {
    'no_add': 'Do not add a subject, a person or any information that is not in the source text. '
              'If the subject is ambiguous in the source text, keep it ambiguous in the translation.',
    'no_you': {'ja': 'In the Japanese translation, leave out the second-person pronoun (あなた) as natural Japanese does, '
                     'unless the sentence cannot be understood without it.'},
}


def rule_line(name: str, tgt: str) -> str:
    r = RULES.get(name)
    if isinstance(r, dict):
        r = r.get(tgt)
    return r + '\n' if r else ''


def one_line(text: str) -> str:
    return ' '.join(str(text).split())


def history_block(history) -> str:
    """前の文（参考）の段。訳すのは最後の文だけだと分かるように、頼みの文より前に置く。行は「言語の名前: 文」で、元の文とその訳を続けて並べる。"""
    rows = []
    for h in history or ():
        rows += [f'{NAMES[h["src"]]}: {one_line(h["text"])}', f'{NAMES[h["tgt"]]}: {one_line(h["out"])}']
    if not rows:
        return ''
    return ('Earlier lines of this conversation are given below only as reference for context. '
            'Do not translate them and do not repeat them.\n' + '\n'.join(rows) + '\n')


def chat_prompt(src: str, tgt: str, text: str, history=(), rules=()) -> str:
    """指示の文。history（前の文）も rules（足す決まり）も無ければ、TranslateGemma と同じ指示文そのまま。"""
    s, t = NAMES[src], NAMES[tgt]
    more = ''.join(rule_line(r, tgt) for r in rules) + history_block(history)
    return (f'You are a professional {s} ({src}) to {t} ({tgt}) translator. Your goal is to accurately convey the meaning and '
            f'nuances of the original {s} text while adhering to {t} grammar, vocabulary, and cultural sensitivities.\n{more}'
            f'Produce only the {t} translation, without any additional explanations or commentary. '
            f'Please translate the following {s} text into {t}:\n\n\n{text.strip()}')


def hymt_prompt(tgt: str, text: str, history=(), rules=()) -> str:
    """Hy-MT3 の指示文（配布元の説明にある形そのまま。訳す先の言語は英語の名前で書く。元の言語は書かない）。
    前の文（参考）があれば「背景つき」の形、足す決まりだけなら「好みつき」の形、どちらも無ければ既定の形。"""
    t, text = NAMES[tgt], text.strip()
    tasks = [x for x in (rule_line(r, tgt).strip() for r in rules) if x]
    rows = []
    for h in history or ():
        rows += [f'{NAMES[h["src"]]}: {one_line(h["text"])}', f'{NAMES[h["tgt"]]}: {one_line(h["out"])}']
    if rows:
        back = ('Earlier lines of this conversation and their translations (reference only; do not translate or repeat them):\n'
                + '\n'.join(rows) + ''.join('\n' + x for x in tasks))
        return (f'[Background Information]\n{back}\n\nPlease translate the following text into {t}, '
                f'taking the provided background information into consideration.\n\n[Source Text]\n{text}')
    if tasks:
        return (f'[Source Text]\n{text}\n\n[Translation Tasks]\n' + ''.join(f'{i}. {x}\n' for i, x in enumerate(tasks, 1))
                + f'{len(tasks) + 1}. Translate the [Source Text] into {t}.')
    return (f'Translate the following text into {t}. Note that you should only output the translated result '
            f'without any additional explanation:\n\n{text}')


def rules_of(spec: dict, extra: dict) -> tuple:
    """この文の指示に足す決まりの名前。要求の options.rules（並び）があればそれ、無ければモデルの一覧の rules。知らない名前は捨てる。"""
    r = (extra.get('options') or {}).get('rules') if isinstance(extra.get('options'), dict) else None
    if not isinstance(r, list):
        r = spec.get('rules') or []
    return tuple(k for k in r if k in RULES)


def need_tokens(src: str, text: str, most: int) -> int:
    """訳に要りそうな長さの見積もり（トークン。多めに見る）。前の文（参考）を付けても訳の分が残るかを決めるのに使う。
    日本語は 1 字が訳で数トークンになる（ネパール語・ベトナム語）。ほかの向きは、元の字数の 2 倍で足りる。"""
    return min(most, (4 if src == 'ja' else 2) * len(text) + 16)


def clean(tgt: str, text: str) -> str:
    text = re.sub(r'<think>.*?(</think>|$)', '', text, flags=re.S)
    text = re.split(r'<\|plamo:', text)[0].strip()
    if len(text) > 1 and text[0] + text[-1] in ('""', '「」', '“”'):
        text = text[1:-1].strip()
    return text.translate(NE_DIGITS) if tgt == 'ne' else text


def deeper(pat):
    """置き場の深さが 1〜2 段ちがっても見つかるように、深い型も足す（Kaggle がつなぐ場所の形は変わることがある）。"""
    return [pat] + ([pat.replace('/*/', '/*/*/', 1), pat.replace('/*/', '/*/*/*/', 1)] if '/*/' in pat else [])


def stored(model, pattern=None):
    """しまってあるモデルの置き場を返す。無ければ None。MAGI_STORE = 置き場の型（{id} がモデルの id）。"""
    import glob
    pattern = pattern or os.environ.get('MAGI_STORE', '')
    for pat in [y for x in pattern.split(':') if x for y in deeper(x)]:
        for d in sorted(glob.glob(pat.replace('{id}', model))):
            if os.path.exists(os.path.join(d, 'STORED_OK')) and (os.path.exists(os.path.join(d, 'config.json')) or glob.glob(os.path.join(d, '*.gguf'))):
                return d                            # 印があり、設定のファイル（vLLM の形）か GGUF（llama.cpp の形）がある
    return None


def flag(key, value) -> list:
    """models.json の設定 1 つを、vLLM の起動の引数にする。
    表や並びは JSON で渡す（vLLM 0.36 は json.loads で読む。Python の書き方 {'image': 0} のままだと、起動の前に引数の誤りで止まる）。
    真偽は --名前 / --no-名前（0.36 の BooleanOptionalAction）。None は付けない。"""
    name = key.replace('_', '-')
    if value is None:
        return []
    if isinstance(value, bool):
        return ['--' + name if value else '--no-' + name]
    if isinstance(value, (dict, list)):
        return ['--' + name, json.dumps(value, ensure_ascii=False)]
    return ['--' + name, str(value)]


STAMP = re.compile(r'\b\d\d-\d\d (\d\d):(\d\d):(\d\d)\b')   # vLLM の記録の時刻（月-日 時:分:秒）
TOOK = re.compile(r'\b(took|takes|finished in|Using .* backend|cudagraph|CUDA graph|Compiling|from the cache)\b', re.I)   # 時間と、選ばれた形が分かる行
ENV_WORDS = ('ModuleNotFoundError: ', 'ImportError: ')   # 道具の置き場の部品が食い違って起きなかったときの印


def make_env(work: str, spec='vllm==0.36.0', budget_s=900, run=subprocess.run, which=None) -> dict:
    """訳す道具を、別の置き場（work/venv）に入れる。機械に元からある物と混ざらないので、受け口のプロセスが動いている間
    （モデルを落としている間）に入れても、動いている側の部品を入れ替えてしまわない。
    uv があれば uv で（速い）、無ければ venv + pip。返り: ok, how, seconds, py（その置き場の python。係に渡すと vLLM をそこから動かす）。
    入れ終わったら印（venv/.magi_ok に入れた物の名前）を書く。同じ物が入っていれば、入れ直さない。"""
    import shutil
    env = f'{work}/venv'
    py, mark = f'{env}/bin/python', f'{env}/.magi_ok'
    t0 = time.time()
    out = {'how': 'uv' if (which or shutil.which)('uv') else 'pip', 'ok': False}
    try:
        with open(mark, encoding='utf-8') as f:
            if f.read() == spec:
                return dict(out, how='kept', ok=True, py=py, seconds=0.0)
    except OSError:
        pass
    try:
        with open(f'{work}/venv.log', 'ab') as log:
            if out['how'] == 'uv':
                steps = [['uv', 'venv', '--allow-existing', '--python', sys.executable, env], ['uv', 'pip', 'install', '--python', py, spec]]
            else:
                steps = [[sys.executable, '-m', 'venv', env], [py, '-m', 'pip', 'install', '-q', spec]]
            for c in steps:
                rc = run(c, stdout=log, stderr=subprocess.STDOUT, timeout=max(30, budget_s - (time.time() - t0))).returncode
                if rc:
                    out.update(rc=rc, at=' '.join(c[:3]))
                    break
            else:
                with open(mark, 'w', encoding='utf-8') as f:
                    f.write(spec)
                out.update(ok=True, py=py)
    except Exception as e:  # noqa: BLE001
        out['kind'] = type(e).__name__
    out['seconds'] = round(time.time() - t0, 1)
    return out


def _running(pid: int) -> bool:
    try:
        with open(f'/proc/{pid}/stat', 'rb') as f:
            return f.read().rsplit(b')', 1)[-1].split()[0] != b'Z'
    except (OSError, IndexError):
        return False


class VllmEngine:
    def __init__(self, specs: dict, work='/content/bigtr', port=8211, start=None, post=None, fetch=None, max_tokens=400):
        self.specs, self.work, self.port, self.max_tokens = specs, work, port, max_tokens
        self.base = f'http://127.0.0.1:{port}'
        self.proc, self.model, self.path = None, None, {}
        self._start = start or self._spawn        # 試験では差し替える
        self._post = post or self._http
        self._fetch = fetch or self._snapshot
        self.pool = ThreadPoolExecutor(8)

    # ---- 落とす ----
    def _snapshot(self, repo: str, progress) -> str:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo, cache_dir=f'{self.work}/hf', allow_patterns=PATTERNS)

    def download(self, model: str, progress) -> None:
        if model in self.path:
            return
        kept = stored(model)                        # 先にしまってあれば（CPU の段で落とした物）、落とさずにそれを使う
        if kept:
            self.path[model] = kept
            return
        total = self.specs[model].get('size_gb', 0) * 1e9
        stop = [False]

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
        w = self.pool.submit(watch)
        try:
            self.path[model] = self._fetch(self.specs[model]['repo'], progress)
        finally:
            stop[0] = True
            w.result()

    # ---- 読み込む ----
    def _spawn(self, model: str, path: str):
        extra = dict(self.specs[model].get('vllm') or {})
        cmd = [getattr(self, 'py', None) or sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', path, '--served-model-name', model,
               '--host', '127.0.0.1', '--port', str(self.port), '--max-model-len', '1024',
               '--max-num-seqs', '8', '--seed', '0']   # GPU の割合は指定しない（0.36 の既定に任せる）。8 = 仲立ちが 1 度に送る数
        #    # 要求の中身は既定で記録されない（0.36 で確認。--enable-log-requests を付けない）
        extra.update(getattr(self, 'opts', None) or {})   # 係に付けた起動の設定（下ごしらえの軽い形など）。モデルごとの設定より後に効く
        if getattr(self, 'gpus', 1) > 1 and 'tensor_parallel_size' not in extra:
            extra['tensor_parallel_size'] = self.gpus   # GPU が 2 枚以上なら、またがって載せる
        if extra.pop('trust_remote_code', False):
            cmd.append('--trust-remote-code')
        for k, v in extra.items():
            cmd += flag(k, v)
        log = open(f'{self.work}/vllm.log', 'ab')   # 起動の記録だけ（要求の中身は出さない設定）
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',   # 使い方の統計を外へ送らない
                                         **(getattr(self, 'env', None) or {})))

    def unload(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except Exception:
                self.proc.kill()
        self.proc, self.model = None, None

    def _alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + '/health', timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    server_words = ('vllm.entrypoints',)            # 自分が起こすサーバーの、起動の言葉にある目印

    def strays(self) -> list:
        """前の回に起こしたまま残ったサーバーの pid（同じ道具で、同じ受け口の番号のもの。受け口のプログラムだけが入れ替わったあとに残る）。
        いまの係が持っているものと、自分自身は入れない。"""
        mine = (os.getpid(), getattr(self.proc, 'pid', None))
        out = []
        try:
            names = [x for x in os.listdir('/proc') if x.isdigit() and int(x) not in mine]
        except OSError:
            return out
        for name in names:
            try:
                with open(f'/proc/{name}/cmdline', 'rb') as f:
                    a = f.read().decode('utf-8', 'replace').split('\0')
            except OSError:
                continue
            if '--port' in a[:-1] and a[a.index('--port') + 1] == str(self.port) and any(w in x for x in a for w in self.server_words):
                out.append(int(name))
        return out

    def sweep(self, wait_s=15) -> int:
        """残ったサーバーを止めて、GPU の記憶と受け口の番号を空ける。返り = 止めた数。"""
        pids = self.strays()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in pids:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            t0 = time.time()
            while time.time() - t0 < wait_s and any(os.path.exists(f'/proc/{pid}') and _running(pid) for pid in pids):
                time.sleep(0.2)
            if not any(os.path.exists(f'/proc/{pid}') and _running(pid) for pid in pids):
                break
        return len(pids)

    def load_guess(self) -> int:
        """読み込みの目安の長さ（秒）。準備の進みと、残りの時間の目安に使う。"""
        return 240

    def load(self, model: str, progress, wait_s=900, alive=None) -> None:
        if self.model == model and self.proc is not None and self.proc.poll() is None:
            return
        self.unload()                               # GPU は 1 つ: 前のモデルを先に降ろす
        self.swept = self.sweep()                   # 前の回の残りが同じ番号で答えると、それを新しいモデルと取り違える
        if self._alive():                           # 止められない別のプログラムが、同じ番号で答えている
            raise RuntimeError('port busy')
        try:
            self.log_from = os.path.getsize(f'{self.work}/vllm.log')   # 記録は足し書き。この回に増えた分だけを見るための目印
        except OSError:
            self.log_from = 0
        self.load_at = time.time()
        self.proc = self._start(model, self.path[model])
        alive = alive or self._alive
        t0, guess = time.time(), self.load_guess()
        while not alive():
            code = self.proc.poll()
            if code is not None:                    # 起動に失敗。記憶が足りないかどうかは記録の言葉で見分ける
                self.proc = None
                raise MemoryError() if self._oom() else RuntimeError('vllm exited')
            if time.time() - t0 > wait_s:
                self.unload()
                raise RuntimeError('vllm load timeout')
            progress('load', min(99, int(100 * (time.time() - t0) / guess)))
            time.sleep(1)
        if self.proc.poll() is not None:            # 答えたのは別のプログラム（起こしたサーバーは、受け口の番号を取れずに終わった）
            self.proc = None
            raise RuntimeError('port busy')
        self.model = model

    def _oom(self) -> bool:
        """記憶が足りなくて止まったのか。この回の起動で増えた記録だけを見る（前に別のモデルで記憶不足になった記録を、今回の理由と取り違えない）。"""
        try:
            with open(f'{self.work}/vllm.log', 'rb') as f:
                f.seek(max(getattr(self, 'log_from', 0), os.path.getsize(f.name) - 400000))
                tail = f.read().lower()
            return any(w in tail for w in getattr(self, 'memory_words', MEMORY_WORDS))
        except OSError:
            return False

    def marks(self, gap_s=3, keep=40) -> list:
        """読み込みのどこで時間がかかったか。この回の起動の記録から、gap_s 秒以上あいた所の前後の行だけを [起動を頼んでからの秒, 行の先頭] で返す
        （起動の記録に会話の文は出ない）。最初の行までの秒 = 部品を読み込んでいた時間。"""
        try:
            with open(f'{self.work}/vllm.log', 'rb') as f:
                f.seek(getattr(self, 'log_from', 0))
                lines = f.read().decode('utf-8', 'replace').splitlines()
        except OSError:
            return []
        lt = time.localtime(getattr(self, 'load_at', 0))
        base = lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec
        rows = []
        for ln in lines:
            m = STAMP.search(ln)
            if m:
                at = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                rows.append([(at - base) % 86400, ln[m.end():].strip()[:110]])
        out = rows[:1]
        for a, b in zip(rows, rows[1:]):
            if b[0] - a[0] >= gap_s:
                out += [r for r in (a, b) if r is not out[-1]]
        if rows and rows[-1] is not out[-1]:
            out.append(rows[-1])
        return out[:keep]

    def took(self, keep=30) -> list:
        """この回の起動の記録から、vLLM が自分で書く「何秒かかった」の行だけを [起動を頼んでからの秒, 行の先頭] で返す
        （重みの読み込み、compile、グラフの取り込み、初期化の合計など。起動の記録に会話の文は出ない）。"""
        try:
            with open(f'{self.work}/vllm.log', 'rb') as f:
                f.seek(getattr(self, 'log_from', 0))
                lines = f.read().decode('utf-8', 'replace').splitlines()
        except OSError:
            return []
        lt = time.localtime(getattr(self, 'load_at', 0))
        base = lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec
        out = []
        for ln in lines:
            m = STAMP.search(ln)
            if m and TOOK.search(ln) and ln.isascii():
                at = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                text = re.sub(r'^\s*\[[^\]]*\]\s*', '', ln[m.end():].strip())
                out.append([(at - base) % 86400, text[:140]])
        return out[:keep]

    def diag(self, n=1500) -> dict:
        """思わぬ失敗の手がかり: 起動と取り込みの記録の末尾（要求の中身は記録されない設定）と、置き場の空き。"""
        out = {}
        for name in ('vllm.log', 'pip.log'):
            try:
                with open(f'{self.work}/{name}', 'rb') as f:
                    f.seek(max(0, os.path.getsize(f.name) - n))
                    out[name] = f.read().decode('utf-8', 'replace')
            except OSError:
                pass
        try:                                        # 末尾は呼び出し元の積み重ねだけのことがある: この回の起動で出た、例外の名前の行を別に拾う
            with open(f'{self.work}/vllm.log', 'rb') as f:
                f.seek(max(getattr(self, 'log_from', 0), os.path.getsize(f.name) - 400000))
                why = [ln.strip()[-300:] for ln in f.read().decode('utf-8', 'replace').splitlines() if WHY.search(ln)]
            if why:
                out['why'] = list(dict.fromkeys(why))[:8]
        except OSError:
            pass
        try:
            import shutil
            out['free_gb'] = int(shutil.disk_usage(self.work).free / 1e9)
        except OSError:
            pass
        if getattr(self, 'swept', 0):
            out['swept'] = self.swept               # 起こす前に止めた、前の回の残りのサーバーの数
        return out

    # ---- 訳す ----
    def _http(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base + path, json.dumps(body).encode('utf-8'), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=getattr(self, 'http_timeout', 120)) as r:
            return json.loads(r.read().decode('utf-8'))

    def _ask(self, path: str, body: dict):
        """1 回頼む。返り: 訳の入った choices[0]。None = 長すぎて入らない（指示だけで枠を超えた = 400、または訳が枠の終わりで切れた）。
        切れた訳は渡さない（途中までの訳を、訳し終えた文として見せない）。"""
        import urllib.error
        try:
            ch = self._post(path, body)['choices'][0]
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return None
            raise
        return None if ch.get('finish_reason') == 'length' else ch

    def _room(self, messages: list, kwargs: dict):
        """この指示のあとに残る長さ（トークン）。数えられないときは None。"""
        try:
            o = self._post('/tokenize', dict({'model': self.model, 'messages': messages}, **({'chat_template_kwargs': kwargs} if kwargs else {})))
            return int(o['max_model_len']) - int(o['count'])
        except Exception:
            return None

    def _room_text(self, prompt: str):
        """この指示（文字列）のあとに残る長さ（トークン）。数えられないときは None。"""
        try:
            o = self._post('/tokenize', {'model': self.model, 'prompt': prompt, 'add_special_tokens': True})
            return int(o['max_model_len']) - int(o['count'])
        except Exception:
            return None

    def _one(self, item):
        """1 文を訳す。返り: 訳。None = 長すぎて入らない（仲立ちが too_long で断る）。"""
        src, tgt, text, extra = item
        extra = extra if isinstance(extra, dict) else {}
        spec = self.specs[self.model]
        style = spec.get('prompt', 'chat')
        if style == 'plamo':
            hist = same_way([h for h in (extra.get('history') or []) if isinstance(h, dict)], src, tgt)
            context, form = option(spec, extra, 'context', src)[:CONTEXT_CHARS], option(spec, extra, 'style')
            words, need = pairs(extra.get('glossary')), need_tokens(src, text, self.max_tokens)
            while True:
                prompt = plamo_prompt(tgt, text, src, hist, context, words, form)
                if hist:                            # 前の文（参考）を付けても訳の分が残るか。残らなければ、古い方から外す（文そのものは断らない）
                    room = self._room_text(prompt)
                    if room is not None and room < need:
                        hist = hist[1:]
                        continue
                ch = self._ask('/v1/completions', {'model': self.model, 'prompt': prompt, 'temperature': 0,
                                                   'max_tokens': self.max_tokens, 'stop': ['<|plamo:tag|>', '<|plamo:bos|>'],
                                                   'add_special_tokens': True})   # 配布元の説明どおり: 先頭の印は vLLM に足させる
                if ch is None and (hist or context or words):      # 入らなかった: 添え物をすべて外して、もう 1 回だけ
                    hist, context, words = [], '', []
                    continue
                return None if ch is None else clean(tgt, ch['text'])
        if style not in ('chat', 'hymt'):
            ch = self._ask('/v1/chat/completions', {'model': self.model, 'temperature': 0, 'max_tokens': self.max_tokens, 'messages': [
                {'role': 'user', 'content': f'<<<source>>>{src}<<<target>>>{tgt}<<<text>>>{text}'}]})
            return None if ch is None else clean(tgt, ch['message']['content'] or '')
        hymt = style == 'hymt'                      # Hy-MT3: 配布元の指示文。考える形は、モデルの持つ型の既定（考えない）のまま
        kwargs, rules = ({} if hymt else {'enable_thinking': False}), rules_of(spec, extra)
        hist = [h for h in (extra.get('history') or []) if isinstance(h, dict)]
        need = need_tokens(src, text, self.max_tokens)
        while True:
            msg = [{'role': 'user', 'content': hymt_prompt(tgt, text, hist, rules) if hymt else chat_prompt(src, tgt, text, hist, rules)}]
            if hist:                                # 前の文（参考）を付けても訳の分が残るか。残らなければ、古い方から外す（文そのものは断らない）
                room = self._room(msg, kwargs)
                if room is not None and room < need:
                    hist = hist[1:]
                    continue
            ch = self._ask('/v1/chat/completions', dict({'model': self.model, 'messages': msg, 'temperature': 0, 'max_tokens': self.max_tokens},
                                                        **(spec.get('sampling') or {}), **({'chat_template_kwargs': kwargs} if kwargs else {})))
            if ch is None and hist:                 # 見積もりより長い訳だった: 参考を外してもう 1 回だけ
                hist = []
                continue
            return None if ch is None else clean(tgt, ch['message']['content'] or '')

    overlap = True          # 仲立ちへの知らせ: 別プロセスのサーバーなので、文を重ねて頼める（前の文の訳が終わるのを待たせなくてよい）

    def translate_batch(self, items: list) -> list:
        return list(self.pool.map(self._one, items))   # 同時に送る: vLLM が中でまとめて計算する


class ColabEngine(VllmEngine):
    """Colab のノートブックで使う係: 訳す道具（vLLM）を自分で入れる。
    fast = False（いまの標準）: 準備を頼まれてから、機械の Python へ pip で入れ、そのあとモデルを落とす。
    fast = True: warm() で、別の置き場（work/venv）へ裏で入れ始める（▶ の直後、モデルが決まる前から呼べる。モデルは落とさない）。
        download() は、入れている間にモデルを落とす。別の置き場へ入れられなかったら、機械の Python へ入れる（元の入れ方）。
        load() は、別の置き場の道具が部品の食い違いで起きなかったときだけ、機械の Python へ入れ直して 1 回やり直す。
    how = 道具がどこから動いたか（venv / system / given。記録用）。"""

    def __init__(self, specs: dict, work='/content/bigtr', spec=None, fast=None, env=None, pip=None, has=None, **kw):
        super().__init__(specs, work=work, **kw)
        self.spec = spec or os.environ.get('MAGI_VLLM', 'vllm==0.36.0')
        self.fast = (os.environ.get('MAGI_FAST') == '1') if fast is None else fast
        self._make_env, self._pip, self._has = env or make_env, pip or self._pip_system, has or self._has_vllm
        self._box, self._env_t, self.how = {}, None, None

    def _has_vllm(self) -> bool:
        import importlib.util                       # 読み込まずに確かめる（読み込むと数十秒かかり、受け口のプロセスが重くなる）
        return importlib.util.find_spec('vllm') is not None

    def _pip_system(self) -> None:
        with open(f'{self.work}/pip.log', 'ab') as log:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', self.spec, 'numba', 'huggingface_hub'], check=True,
                           stdout=log, stderr=subprocess.STDOUT)

    def _given(self) -> bool:
        if getattr(self, 'py', None):
            return True
        if self._has():
            self.how = self.how or 'given'
            return True
        return False

    def warm(self):
        """道具を、別の置き場へ裏で入れ始める（1 つの係で 1 回だけ）。返り = その仕事（始めないときは None）。"""
        if not self.fast or self._given():
            return None
        if self._env_t is None:
            import threading
            box = self._box
            self._env_t = threading.Thread(target=lambda: box.update(self._make_env(self.work, self.spec)), daemon=True)
            self._env_t.start()
        return self._env_t

    def download(self, model: str, progress) -> None:
        if self._given():
            return super().download(model, progress)
        t = self.warm()
        if t is not None and (t.is_alive() or self._box.get('ok')):
            super().download(model, progress)       # 道具を入れている間に、モデルを落とす
            while t.is_alive():                     # モデルが先に落ち終わった: 残りは道具を待つ
                progress('install', 0)
                t.join(2)
            if self._box.get('ok'):
                self.py, self.how = self._box['py'], 'venv'
                return
        progress('install', 0)                      # 元の入れ方: 機械の Python へ（数分）。段の名前を知らせる（古い版のアプリは無視する）
        self._pip()
        self.how = 'system'
        super().download(model, progress)

    def load(self, model: str, progress, wait_s=900, alive=None) -> None:
        try:
            return super().load(model, progress, wait_s, alive)
        except MemoryError:
            raise
        except RuntimeError:
            if self.how != 'venv' or not any(w in ln for ln in (self.diag().get('why') or []) for w in ENV_WORDS):
                raise
        progress('install', 0)                      # 別の置き場の道具が、部品の食い違いで起きなかった: 元の入れ方で入れ直して 1 回だけやり直す
        self._pip()
        self.py, self.how = None, 'system'
        return super().load(model, progress, wait_s, alive)
