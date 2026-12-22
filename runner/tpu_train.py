"""Kaggle の TPU（8 チップ）で、条件の違う学習を 8 本同時に走らせる。runner/tpu_boot.py が最新のコードを取ってから呼ぶ。

流れ: TPU と部品の確認 → 保管場所（読むだけ）から材料を取り出す → 字幕ふうの悪い対訳を外したデータを作る →
      8 本を 1 歩ずつそろえて学習（Phase 1 → Phase 2）→ 開発用の問題（判定には入れていない）を訳して採点 → 重みと点を残す。
何を試すかは tools/tpu_train.json の runs。run ごとに別のプロセスで動かすので、1 つが失敗しても次へ進む。run が全部終わると
GitHub の今の計画を読み直し、足された run があれば続ける（失敗した run も、n を増やして push すればやり直す）。なければ idle_min 分で終わる。
記録には点だけを出し、問題文や訳は出さない。本番にも保管場所にも書き込まない。

  python runner/tpu_train.py             全体（親。JAX は読み込まない）
  python runner/tpu_train.py run <id>    1 つの run（子）
"""
import collections
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'pipeline')]
OUT = os.environ.get('TPU_OUT', '/kaggle/working')
TMP = os.environ.get('TPU_TMP', '/tmp/tpu')
WORK, BUILD, HF = os.path.join(TMP, 'work'), os.path.join(TMP, 'build'), os.path.join(TMP, 'hf')
MODEL, REV = 'pfnet/plamo-3-translate-0.8b', '81cf269eda669a128657aae7337fe6518eda772a'
GGUF_REV = '7de4409f'
LANES, LENGTH = 8, 384  # 1 歩で見る量 = 8 列 × 384 語 ≒ 32 文（GPU の学習の実効バッチと同じ）
BUCKETS = (96, 160, 256, 448)  # 訳すときの入力の長さ（決まった長さにそろえるほどコンパイルが少ない）
DEFAULT = {'init': 'new', 'scale': 1.0, 'form': 'mix', 'general': 'human', 'ctx': 0.0, 'base': 'bf16', 'seed': 1,
           'p1': {'epochs': 2, 'lr': 1.2e-4, 'ratio': 4.0, 'warm': 0.06, 'wd': 0.03, 'drop': 0.05, 'neft': 5.0, 'clip': 1.0},
           'p2': {'epochs': 2, 'lr': 2e-5, 'ratio': 2.0, 'warm': 0.1, 'wd': 0.03, 'drop': 0.05, 'neft': 0.0, 'clip': 0.5}}
VIEWS = (('train', 'bf16'), ('app', 'q4'))  # 採点のしかた: 判定と同じ形、スマホと同じ形（アプリの書き方 ＋ 4 ビットの重み）


def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime(time.time() + 9 * 3600)), *a, flush=True)


# ---------------------------------------------------------------- 親: 部品の確認と run の順番

def pip(*pkgs) -> bool:
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], capture_output=True, text=True)
    if r.returncode:
        log('pip に失敗', pkgs, (r.stderr or '')[-400:])
    return r.returncode == 0


def tpu_env() -> dict | None:
    """8 台の TPU が見える環境変数を返す。最初から入っている JAX で見えなければ、合う部品を入れ直して試す。"""
    code = 'import jax; d = jax.devices(); print("OK", d[0].platform, len(d), jax.__version__)'
    env = {k: v for k, v in os.environ.items() if k not in ('PJRT_DEVICE', 'JAX_PLATFORMS')}
    clean = {k: v for k, v in env.items() if k != 'TPU_LIBRARY_PATH'}
    for pkg, e in ((None, env), (None, clean), ('jax[tpu]==0.11.0', clean), ('jax[tpu]', clean)):
        if pkg and not pip('-U', pkg):
            continue
        try:
            r = subprocess.run([sys.executable, '-c', code], env=e, capture_output=True, text=True, timeout=400)
        except subprocess.TimeoutExpired:
            log('TPU の確認が時間切れ', pkg)
            continue
        log('TPU の確認', pkg or 'そのまま', (r.stdout.strip() or r.stderr.strip()[-500:]))
        if 'OK tpu' in r.stdout:
            return e
    return None


def read_plan(root: str = ROOT) -> dict:
    with open(os.path.join(root, 'tools', 'tpu_train.json'), encoding='utf-8') as f:
        return json.load(f)


def supervise() -> int:
    import tpu_boot
    t0 = time.time()
    limit = float(os.environ.get('TPU_LIMIT_H', '7.6')) * 3600
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    pip('gguf', 'sacrebleu', 'sentencepiece', 'safetensors', 'numba')
    env = {**os.environ, 'JAX_PLATFORMS': 'cpu'} if os.environ.get('TPU_FAKE') else tpu_env()
    if env is None:
        log('TPU が使えないので終わります')
        return 1
    env['TPU_T_END'] = str(t0 + limit)
    root, state, idle = ROOT, {'done': [], 'failed': {}}, time.time()
    while time.time() - t0 < limit - 600:
        plan = read_plan(root)
        todo = [r for r in plan.get('runs', []) if r['id'] not in state['done'] and state['failed'].get(r['id']) != plan.get('n')]
        if todo:
            rid = todo[0]['id']
            log(f'===== run {rid} を始めます')
            with open(os.path.join(OUT, f'log_{rid}.txt'), 'a', encoding='utf-8') as lf:
                p = subprocess.Popen([sys.executable, '-u', os.path.join(root, 'runner', 'tpu_train.py'), 'run', rid], env=env, cwd=root,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for ln in p.stdout:
                    lf.write(ln)
                    if '\r' not in ln:
                        print(ln, end='', flush=True)
                rc = p.wait()
            log(f'===== run {rid} 終了コード {rc}')
            if rc == 0:
                state['done'].append(rid)
            else:
                state['failed'][rid] = plan.get('n')
            with open(os.path.join(OUT, 'state.json'), 'w', encoding='utf-8') as f:
                json.dump(state, f)
            idle = time.time()
            if len(todo) > 1:
                continue
        elif time.time() - idle > 60 * float(plan.get('idle_min', 20)):
            log('次の計画がないので終わります')
            break
        else:
            time.sleep(60)
        if not os.environ.get('TPU_FAKE') and tpu_boot.fetch(TMP + '/cm'):  # 動いている間に足された計画と直されたコードを取る
            root = TMP + '/cm'
        elif os.environ.get('TPU_FAKE'):
            break
    log('終わり', json.dumps(state))
    return 0


# ---------------------------------------------------------------- 子: 材料の用意

def download(url: str, dst: str) -> str:
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for i in range(5):
            try:
                urllib.request.urlretrieve(url, dst + '.part')
                os.replace(dst + '.part', dst)
                break
            except Exception as e:  # noqa: BLE001
                log(f'ダウンロードをやり直します {os.path.basename(dst)}: {type(e).__name__}')
                time.sleep(10 * (i + 1))
    return dst


def clean_rules(cfg: dict) -> dict:
    """学び直し用のデータの決まり（README「学習データの書き方」）: 人の一般文を混ぜ、字幕ふう・機械翻訳の対訳を使わない。"""
    prep = cfg['data_prep']
    prep['human_general']['enabled'] = True
    prep['opus_filter']['clean_style'] = True
    prep['opus_sources']['ja_ne'] = [s for s in prep['opus_sources']['ja_ne'] if s['name'].startswith('TED')]
    return cfg


def prepare() -> None:
    """保管場所の材料とモデルをそろえ、学習データを作る（1 回だけ。2 つ目の run からは使い回す）。"""
    mark = os.path.join(TMP, 'prepared')
    if os.path.exists(mark):
        return
    t0 = time.time()
    if not os.path.isdir(WORK):
        packs = glob.glob('/kaggle/input/**/store.pack', recursive=True)
        assert packs, '保管場所の store.pack が見つかりません'
        os.makedirs(WORK + '.new', exist_ok=True)
        with tarfile.open(packs[0]) as t:
            for m in t:
                if m.isfile() and not re.search(r'\.gguf$|^build/|backup|_cache', m.name):
                    t.extract(m, WORK + '.new', filter='data')
        os.replace(WORK + '.new', WORK)
    with open(os.path.join(ROOT, 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8') as f:
        cfg = clean_rules(json.load(f))
    with open(os.path.join(WORK, 'reboot_v2_rules.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False)
    base = f'https://huggingface.co/{MODEL}/resolve/{REV}/'
    for fn in ('config.json', 'generation_config.json', 'modeling_plamo.py', 'special_tokens_map.json', 'tokenization_plamo.py', 'tokenizer.jsonl',
               'tokenizer_config.json', 'model.safetensors'):
        download(base + fn, os.path.join(HF, fn))
    download(f'https://huggingface.co/{MODEL}-GGUF/resolve/{GGUF_REV}/plamo-3-translate-0.8b-Q4_K_M.gguf', os.path.join(HF, 'q4km.gguf'))
    log(f'材料とモデルをそろえました {time.time() - t0:.0f} 秒')
    import reboot_v2_pipeline as P
    if not os.path.exists(os.path.join(BUILD, cfg['pipeline']['val_jsonl_name'])):
        P.prepare_reboot_v1_data(WORK, os.path.join(TMP, 'x'), BUILD)
    open(mark, 'w').close()
    log(f'学習データを作りました {time.time() - t0:.0f} 秒')


def read_jsonl(p: str) -> list:
    with open(p, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- 子: 文を語の番号の列にする

def is_general(r: dict) -> bool:
    return str(r.get('domain') or '').startswith('opus')


def polite(t: str) -> bool:
    """訳がていねいな文か（アプリは日本語への訳に必ず form=polite を付けるので、ていねいでない訳にはその印を付けずに見せる）。"""
    return bool(re.search(r'(です|ます|ません|ました|でした|ください|下さい|でしょう|ましょう|ございます|いただけ|くださ|ますか|ですか|ですね|ますね|ですよ|ますよ|ませ)[。！？!?」』）)\s]*$', t.strip())
                or re.search(r'(です|ます|ません|ました|でした|ください|下さい)[。、かねよが]', t))


class Encoder:
    """学習の行 → (語の番号, プロンプトの長さ)。形は train（判定の形）・app（アプリの形）。同じ文字列は 1 度だけ変換する。"""

    def __init__(self, P, tok, rows: list):
        self.P, self.tok, self.memo = P, tok, {}
        self.bank = None
        pool = {}
        for r in rows:
            if 'vi' not in (r['src_lang'], r['tgt_lang']) and len(r['source']) <= 40 and len(r['target']) <= 80:
                pool.setdefault((r['src_lang'], r['tgt_lang']), []).append((r['source'], r['target']))
        self.pool = pool

    def ids(self, text: str, special: bool) -> list:
        k = (text, special)
        if k not in self.memo:
            self.memo[k] = self.tok(text, add_special_tokens=special).input_ids
        return self.memo[k]

    def prefix(self, r: dict, form: str, drop: bool, turns=()) -> str:
        self.P._PROMPT['form'] = form
        p = self.P._build_pfml3_prefix({**r, 'history': list(turns)}, drop_glossary=drop)
        if form == 'app' and r['tgt_lang'] == 'ja' and not polite(r['target']):
            p = p.replace('<|plamo:key|>form<|plamo:val|>polite<|plamo:msg|>', '<|plamo:msg|>')
        return p

    def row(self, r: dict, form: str, parity: int | None, turns=()) -> tuple | None:
        # 用語あり・なしの両方で学ぶ（パイプラインと同じ分け方。parity が None なら用語を落とさない = 検証用）
        drop = parity is not None and int(hashlib.md5(r['source'].encode('utf-8')).hexdigest()[:8], 16) % 2 == parity % 2
        t = self.ids(r['target'] + '<|plamo:tag|>', False)
        for tr in (turns, ()) if turns else ((),):
            p = self.ids(self.prefix(r, form, drop, tr), True)
            if len(p) + len(t) <= LENGTH:
                return p + t, len(p)
        return None  # 長すぎる行は途中で切らずに外す

    def epoch(self, rows: list, form: str, parity: int, ep: int, ctx: float, seed: int) -> list:
        """1 周ぶん。mix は行ごとに 2 つの形を半々にし、次の周で入れ替える。ctx = 日ネの行のうち、前の会話や似た例文を付ける割合（アプリの形だけ）。"""
        rng, out = random.Random(seed * 1000 + ep), []
        for r in rows:
            f = form
            if form == 'mix':
                f = 'app' if (int(hashlib.md5(('f' + r['source']).encode('utf-8')).hexdigest()[:8], 16) + ep) % 2 else 'train'
            turns = ()
            if ctx and f == 'app' and 'vi' not in (r['src_lang'], r['tgt_lang']) and rng.random() < ctx:
                turns = self.context(r, rng)
            e = self.row(r, f, parity + ep, turns)
            if e:
                out.append(e)
        return out

    def context(self, r: dict, rng) -> list:
        """前の会話 0〜2 組 ＋（日→ネなら）いちばん似た例文 1 件。並びはアプリと同じで、例文が後ろ。"""
        ps = self.pool.get((r['src_lang'], r['tgt_lang'])) or []
        hist = [x for x in rng.sample(ps, min(len(ps), rng.randint(0, 2))) if x[0] != r['source']]
        ex = []
        if r['src_lang'] == 'ja' and ps:
            if self.bank is None:
                self.bank = Bank(self.pool[('ja', 'ne')])
            ex = self.bank.best(r['source'])
        return hist + ex


class Bank:
    """アプリの ExampleBank と同じ選び方: 文字 2 つ組の Dice 係数が 0.3 以上で、いちばん似た例文（同じ文は除く）。"""

    def __init__(self, pairs: list):
        self.pairs, self.idx = [], collections.defaultdict(list)
        for s, t in dict(pairs).items():
            k = self.key(s)
            if len(k) >= 8:
                g = {k[i:i + 2] for i in range(len(k) - 1)}
                for x in g:
                    self.idx[x].append(len(self.pairs))
                self.pairs.append((k, g, s, t))
        self.cap = len(self.pairs) / 4 + 50

    @staticmethod
    def key(s: str) -> str:
        import unicodedata
        return ''.join(c for c in unicodedata.normalize('NFKC', s).lower() if unicodedata.category(c)[0] not in 'PZSC')

    def best(self, src: str, lo: float = 0.3) -> list:
        k = self.key(src)
        if len(k) < 8:
            return []
        g, hit = {k[i:i + 2] for i in range(len(k) - 1)}, collections.Counter()
        for x in g:
            if len(self.idx.get(x, ())) <= self.cap:
                hit.update(self.idx.get(x, ()))
        best = max(((2 * len(g & self.pairs[i][1]) / (len(g) + len(self.pairs[i][1])), -i) for i, _ in hit.most_common(40) if self.pairs[i][0] != k), default=(0, 0))
        return [self.pairs[-best[1]][2:4]] if best[0] >= lo else []


# ---------------------------------------------------------------- 子: 8 台を 1 歩ずつそろえて動かす

class Chips:
    """先頭の軸が「台」の配列どうしを、1 台ずつ別々に計算する。1 台に 1 つの条件を割り当てる。"""

    def __init__(self):
        import jax
        import jax.numpy as jnp
        import jax_plamo as M
        self.jax, self.jnp, self.M = jax, jnp, M
        if os.environ.get('TPU_TINY'):  # 試験用の小さなモデル
            M.configure(**json.loads(os.environ['TPU_TINY']))
        self.devs = jax.devices()
        self.n = len(self.devs)
        self.sh = jax.sharding.NamedSharding(jax.sharding.Mesh(self.devs, ('d',)), jax.sharding.PartitionSpec('d'))
        self.ropes = self.put([M.rope_tables(max(LENGTH, BUCKETS[-1] + 256))] * self.n)
        self.fns = {}

    def put(self, trees: list):
        jax = self.jax
        import numpy as np

        def one(*xs):
            parts = [jax.device_put(np.asarray(x)[None], d) for x, d in zip(xs, self.devs)]
            return jax.make_array_from_single_device_arrays((self.n, *parts[0].shape[1:]), self.sh, parts)
        return jax.tree.map(one, *trees)

    def each(self, name: str, f):
        if name not in self.fns:
            jax = self.jax

            def g(*a):
                return jax.tree.map(lambda x: x[None], f(*jax.tree.map(lambda x: x[0], a)))
            s = jax.sharding.PartitionSpec('d')
            self.fns[name] = jax.jit(jax.shard_map(g, mesh=self.sh.mesh, in_specs=s, out_specs=s, check_vma=False))
        return self.fns[name]

    # ---- 学習の 1 歩
    def step(self, base, lora, opt, b, hp, s):
        jax, jnp, M = self.jax, self.jnp, self.M

        def f(base, lora, opt, ropes, b, hp, s):
            key = jax.random.fold_in(jax.random.key(hp['seed'], impl='rbg'), s)
            n = jnp.maximum(b['w'].sum(), 1.0)
            loss, g = jax.value_and_grad(lambda l: (M.pack_nll(base, l, hp['scale'], ropes, b, key, hp['drop'], hp['neft'], chunk=128) * b['w']).sum() / n)(lora)
            r = M.lr_at(s, hp['total'], hp['warm'])
            lora, opt, gn = M.adamw(lora, g, opt, hp['lr'] * r, hp['lr'] * hp['ratio'] * r, hp['wd'], hp['clip'], on=(s < hp['total']).astype(jnp.float32))
            return lora, opt, loss
        return self.each('step', f)(base, lora, opt, self.ropes, b, hp, s)

    def val(self, base, lora, scale, batches: list) -> list:
        """検証用の束の損失（1 語あたり）を台ごとに。batches[台] = 束のリスト。"""
        M = self.M

        def f(base, lora, scale, ropes, b):
            return (M.pack_nll(base, lora, scale, ropes, b, chunk=128) * b['w']).sum(), b['w'].sum()
        import numpy as np
        tot = np.zeros((self.n, 2))
        zero = {k: np.zeros_like(v) for k, v in batches[0][0].items()}
        outs = [self.each('val', f)(base, lora, scale, self.ropes, self.put([b[i] if i < len(b) else zero for b in batches])) for i in range(max(map(len, batches)))]
        for o in outs:
            tot += np.stack([np.asarray(x) for x in o], 1)
        return [float(a / max(1.0, w)) for a, w in tot]

    def translate(self, base, lora, scale, prompts: list, stops: list, max_new: int = 256, bs: int = 64) -> list:
        """prompts[台] = 語の番号の列のリスト。戻り値[台] = 訳の語の番号のリスト（貪欲）。長さの近いものどうしでまとめる。"""
        import numpy as np
        jnp, M = self.jnp, self.M
        order = [sorted(range(len(p)), key=lambda i: len(p[i])) for p in prompts]
        out = [[None] * len(p) for p in prompts]
        st = np.asarray(sorted(stops), np.int32)
        jobs = []
        for k in range(0, max(map(len, prompts)), bs):
            part = [o[k:k + bs] for o in order]
            long = max((len(prompts[d][i]) for d in range(self.n) for i in part[d]), default=1)
            P_ = next(b for b in BUCKETS if b >= long)
            x = [M.left_pad([prompts[d][i] for i in part[d]] + [[int(st[0])]] * (bs - len(part[d])), P_) for d in range(self.n)]
            fn = self.each(f'gen{P_}_{max_new}_{bs}', lambda base, lora, scale, ropes, ids, n: M.generate(base, lora, scale, ropes, ids, n, jnp.asarray(st), max_new))
            jobs.append((part, fn(base, lora, scale, self.ropes, self.put([a for a, _ in x]), self.put([b for _, b in x]))))
            if len(jobs) > 2:  # 先の束を待たせすぎない
                self._take(jobs.pop(0), out)
        for j in jobs:
            self._take(j, out)
        return out

    @staticmethod
    def _take(job, out):
        import numpy as np
        part, res = job
        res = np.asarray(res)
        for d, ix in enumerate(part):
            for row, i in enumerate(ix):
                out[d][i] = [int(t) for t in res[d][row] if t >= 0]


def text_of(tok, ids: list) -> str:
    return re.split(r'<\|plamo:|\n', tok.decode(ids, skip_special_tokens=True).strip())[0].strip()  # パイプラインと同じ切り方


def merged(v: dict) -> dict:
    out = {**DEFAULT, **v}
    for p in ('p1', 'p2'):
        out[p] = {**DEFAULT[p], **v[p]} if v.get(p) else (DEFAULT[p] if p not in v else None)
    return out


def pick_best(runs: list) -> tuple:
    """終わった run の中で、いちばん点の高い条件。戻り値 (run の id, 条件の中身)。何も終わっていなければ (None, {})。"""
    cands = []
    for rid in runs:
        p = os.path.join(OUT, rid, 'result.json')
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                x = json.load(f)
            last = x['result'][list(x['result'])[-1]]
            cands += [(last[v['name']]['score'], rid, v) for v in x['run']['variants'] if v['name'] in last]
    if not cands:
        return None, {}
    s, rid, v = max(cands, key=lambda c: c[0])
    log(f"いちばん良かった条件: {rid}/{v['name']}（総合 {s:+.2f}）")
    return rid, v


def resolve(run: dict) -> dict:
    """from_best = 前の run でいちばん良かった条件の設定に、この run の条件を上書きする。init が @best なら、その重みから始める。"""
    if not run.get('from_best'):
        return run
    rid, best = pick_best(run['from_best'])
    out = []
    for v in run['variants']:
        x = {**best, **v, **{p: ({**(best.get(p) or {}), **v[p]} if v.get(p) else v[p]) for p in ('p1', 'p2') if p in v}}
        if x.get('init') == '@best':
            x['init'] = f"{rid}/{best['name']}" if rid else 'production'
        out.append(x)
    return {**run, 'variants': out, 'best': [rid, best.get('name')]}


def average(snaps: list, d: int, top: int = 3):
    """台 d の途中の重みのうち、検証損失が小さい top 個の平均（損失の逆数で重みづけ。パイプラインと同じ）。"""
    best = sorted(snaps, key=lambda s: s['val'][d])[:top]
    w = [1 / max(1e-4, s['val'][d]) for s in best]
    pick = lambda s: {m: tuple(x[d] for x in ab) for m, ab in s['lora'].items()}
    trees = [pick(s) for s in best]
    avg = {m: tuple(sum(t[m][j] * (x / sum(w)) for t, x in zip(trees, w)) for j in (0, 1)) for m in trees[0]}
    return trees[0], avg, best[0]['val'][d]


class Session:
    def __init__(self, run: dict):
        import numpy as np
        import reboot_v2_pipeline as P
        import lora_strength as LS
        from transformers import AutoTokenizer
        self.np, self.P, self.LS, self.run = np, P, LS, run
        self.dir = os.path.join(OUT, run['id'])
        os.makedirs(self.dir, exist_ok=True)
        self.cfg = P._load_rules_cfg(WORK)
        self.pipe = self.cfg['pipeline']
        self.tok = AutoTokenizer.from_pretrained(HF, trust_remote_code=True)
        self.stops = sorted({self.tok.eos_token_id, self.tok.convert_tokens_to_ids('<|plamo:tag|>')} - {None})
        self.rows = {k: read_jsonl(os.path.join(BUILD, self.pipe[f])) for k, f in (('p1', 'train_phase1_jsonl'), ('p2', 'train_phase2_jsonl'), ('val', 'val_jsonl_name'))}
        self.enc = Encoder(P, self.tok, self.rows['p1'])
        self.dev = LS.dev_items(P, WORK, BUILD, self.pipe, {**LS.DEFAULTS, **((self.cfg['training']).get('lora_strength') or {})})
        if run.get('dev_max'):  # 手元の試験では問題を減らす
            self.dev = self.dev[::max(1, len(self.dev) // run['dev_max'])]
        self.max_new = int(run.get('max_new', 256))
        self.c = Chips()
        self.M = self.c.M
        self.vs = [merged(v) for v in run['variants']]
        assert len(self.vs) <= self.c.n, '条件の数が TPU の台数を超えています'
        self.pad = self.vs + [self.vs[0]] * (self.c.n - len(self.vs))  # 台が余るときは 1 つ目と同じものを計算させ、使わない
        jnp = self.c.jnp
        self.host = {'bf16': self.M.load_base(os.path.join(HF, 'model.safetensors'), jnp.bfloat16)}
        if any(v['base'] == 'q4' for v in self.vs) or any(b == 'q4' for _, b in VIEWS):
            self.host['q4'] = self.M.load_base_gguf(os.path.join(HF, 'q4km.gguf'), jnp.bfloat16)
        self.base = {k: self.c.put([b] * self.c.n) for k, b in self.host.items()}
        log(f'{self.c.n} 台 | 開発用の問題', dict(collections.Counter(x['set'] for x in self.dev)), '| 学習', {k: len(v) for k, v in self.rows.items()})

    # ---- 開発用の問題
    def dev_prompts(self, form: str) -> list:
        P = self.P
        ps = P._app_preprocess_fn((self.cfg.get('stat_eval') or {}).get('blind_promotion_gate') or {})
        P._PROMPT['form'] = form
        return [self.enc.ids(P._build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': ps(x['sl'], x['src']), 'glossary': x.get('glossary')}), True) for x in self.dev]

    def score(self, names: list, loras: list, scales: list, tag: str) -> dict:
        """names[台] の重みで開発用の問題を訳し、本番との差（chrF++、方向の平均）と、数字落ち・禁止の反転の数を出す。"""
        sb, res, preds = self.P._import_sacrebleu(), {}, {}
        inv = self.cfg.get('audit_inversion_rules', [])
        lora, scale = self.c.put(loras), self.c.put([self.np.float32(s) for s in scales])
        for form, bname in VIEWS:
            t = time.time()
            p = self.dev_prompts(form)
            gen = self.c.translate(self.base[bname], lora, scale, [p] * self.c.n, self.stops, self.max_new)
            for d, n in enumerate(names):
                if n is None:
                    continue
                pr = [text_of(self.tok, g) for g in gen[d]]
                row = self.LS.table_row(sb, self.dev, pr)
                fatal = sum(bool(self.P._faithfulness_issue(x['sl'], x['tl'], x['src'], y, inv)) for x, y in zip(self.dev, pr))
                res.setdefault(n, {})[form] = {'table': row, 'mean': {s: round(sum(v.values()) / len(v), 3) for s, v in row.items()}, 'fatal': fatal}
                preds.setdefault(n, {})[form] = pr
            log(f'採点 {tag} {form}/{bname} {time.time() - t:.0f} 秒')
        with open(os.path.join(self.dir, f'preds_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump(preds, f, ensure_ascii=False)
        return res

    def show(self, res: dict, ref: dict) -> dict:
        """本番（ref）との差を 1 行ずつ。総合 = 2 つの見方 × 3 つのセットの平均。"""
        out = {}
        for n, r in res.items():
            d = {f: {s: round(r[f]['mean'][s] - ref[f]['mean'][s], 2) for s in r[f]['mean']} for f in r}
            out[n] = {'diff': d, 'score': round(sum(x for v in d.values() for x in v.values()) / sum(map(len, d.values())), 3), 'fatal': {f: r[f]['fatal'] for f in r}}
            log(f"  {n:22} 総合 {out[n]['score']:+.2f} | " + ' | '.join(f'{f} ' + ' '.join(f'{s} {x:+.2f}' for s, x in v.items()) + f" 致命 {r[f]['fatal']}" for f, v in d.items()))
        return out

    # ---- 学習
    def general_rows(self, rows: list, mode: str, own: dict) -> list:
        """一般文（TED）の扱い: human = 人の訳のまま / self = 元のモデル自身の訳に置き換え / none = 使わない / both = 両方。"""
        if mode == 'human':
            return rows
        out = []
        for r in rows:
            if not is_general(r):
                out.append(r)
                continue
            if mode == 'both':
                out.append(r)
            y = own.get((r['src_lang'], r['tgt_lang'], r['source']))
            if mode in ('self', 'both') and y:
                out.append({**r, 'target': y})
        return out

    def own_targets(self) -> dict:
        """一般文を、追加学習なしの元のモデルに訳させる（8 台で手分け）。壊れた訳は使わない。"""
        P, path = self.P, os.path.join(TMP, 'own.json')
        if os.path.exists(path):
            return {tuple(k): v for k, v in json.load(open(path, encoding='utf-8'))}
        src = list({(r['src_lang'], r['tgt_lang'], r['source']) for k in ('p1', 'p2') for r in self.rows[k] if is_general(r)})
        src.sort()
        P._PROMPT['form'] = 'app'
        ids = [self.enc.ids(P._build_pfml3_prefix({'src_lang': a, 'tgt_lang': b, 'source': s}), True) for a, b, s in src]
        zero, t = self.M.lora_init(0), time.time()
        gen = self.c.translate(self.base['bf16'], self.c.put([zero] * self.c.n), self.c.put([self.np.float32(0)] * self.c.n), [ids[d::self.c.n] for d in range(self.c.n)], self.stops, self.max_new)
        inv, own, bad = self.cfg.get('audit_inversion_rules', []), {}, 0
        for d in range(self.c.n):
            for k, g in zip(src[d::self.c.n], gen[d]):
                y = text_of(self.tok, g)
                if not y or len(g) >= self.max_new or P._has_repetition_loop(y) or P._messy_target(k[1], y) or P._faithfulness_issue(k[0], k[1], k[2], y, inv) or y == k[2]:
                    bad += 1
                else:
                    own[k] = y
        json.dump([[list(k), v] for k, v in own.items()], open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        log(f'元のモデル自身の訳 {len(own)} 文（使わない {bad}）{time.time() - t:.0f} 秒')
        return own

    def pack(self, enc: list, seed: int) -> list:
        return self.M.pack(enc, LENGTH, LANES, random.Random(seed) if seed is not None else None)

    def phase(self, ph: str, loras: list, own: dict) -> list:
        """1 つの段階を 8 本同時に学習する。戻り値 = 台ごとの重み（検証損失が良い 3 つの平均、または最良の 1 つ）。"""
        np, c, M = self.np, self.c, self.M
        t0, parity = time.time(), {'p1': 0, 'p2': 1}[ph]
        batches, vals = [], []
        for v in self.pad:
            h = v[ph]
            if h is None:
                batches.append([])
            else:
                rows = self.general_rows(self.rows[ph], v['general'], own)
                bs = []
                for ep in range(int(h['epochs'])):
                    bs += self.pack(self.enc.epoch(rows, v['form'], parity, ep, v['ctx'], v['seed']), v['seed'] * 100 + ep)
                batches.append(bs)
            val = [e for i, r in enumerate(self.rows['val']) for e in [self.enc.row(r, ('app', 'train')[i % 2] if v['form'] == 'mix' else v['form'], None)] if e]
            vals.append(self.pack(val, None))
        total = [len(b) for b in batches]
        longest = max(total)
        fill = np.mean([(b['seg'] > 0).mean() for bs in batches for b in bs[:50]])
        log(f'[{ph}] 束 {total} | 詰まり具合 {fill:.2f} | 用意 {time.time() - t0:.0f} 秒')
        hs = [v[ph] or {**DEFAULT[ph], 'lr': 0.0} for v in self.pad]
        hp = c.put([{**{k: np.float32(h[k]) for k in ('lr', 'ratio', 'wd', 'drop', 'neft', 'clip')}, 'seed': np.int32(v['seed'] * 10 + parity), 'scale': np.float32(2),
                     'total': np.int32(n), 'warm': np.float32(max(1, round(n * h['warm'])))} for v, h, n in zip(self.pad, hs, total)])
        bases = {k: self.base[k] for k in {v['base'] for v in self.vs}}
        base = next(iter(bases.values())) if len(bases) == 1 else c.put([self.host[v['base']] for v in self.pad])
        lora = c.put(loras)
        opt = c.put([M.adamw_init(l) for l in loras])
        scale = c.put([np.float32(2)] * c.n)
        first = c.val(base, lora, scale, vals)
        snaps, zero, losses, t1 = [], {k: np.zeros_like(x) for k, x in next(b for b in batches if b)[0].items()}, [], time.time()
        every = max(10, longest // 8)
        for s in range(longest):
            lora, opt, loss = c.step(base, lora, opt, c.put([b[s] if s < len(b) else zero for b in batches]), hp, c.put([np.int32(s)] * c.n))
            losses.append(loss)
            if s in (0, 20):
                np.asarray(loss)
                log(f'[{ph}] {s + 1} 歩目まで {time.time() - t1:.0f} 秒')
            if (s + 1) % every == 0 or s + 1 == longest:
                val = c.val(base, lora, scale, vals)
                snaps.append({'step': s + 1, 'val': val, 'lora': c.jax.device_get(lora)})
                tr = np.stack([np.asarray(x) for x in losses])
                live = np.arange(s + 1 - len(losses), s + 1)[:, None] < np.array(total)[None]  # 先に終わった条件の 0 は数えない
                tr, losses = (tr * live).sum(0) / np.maximum(live.sum(0), 1), []
                left = (time.time() - t1) / (s + 1) * (longest - s - 1)
                log(f'[{ph}] {s + 1}/{longest} 残り {left / 60:.1f} 分 | 学習', ' '.join(f'{x:.3f}' for x in tr[:len(self.vs)]), '| 検証', ' '.join(f'{x:.4f}' for x in val[:len(self.vs)]))
        best, avg, low = zip(*[average(snaps, d) for d in range(c.n)])
        after = c.val(base, c.put(list(avg)), scale, vals)
        out = [a if x <= l + 0.001 else b for a, b, x, l in zip(avg, best, after, low)]
        out = [o if v[ph] else l for o, v, l in zip(out, self.pad, loras)]
        log(f'[{ph}] 検証損失 前', ' '.join(f'{x:.4f}' for x in first[:len(self.vs)]), '→ 最良', ' '.join(f'{x:.4f}' for x in low[:len(self.vs)]), '→ 平均', ' '.join(f'{x:.4f}' for x in after[:len(self.vs)]),
            f'| {time.time() - t0:.0f} 秒')
        return out

    def start_lora(self, v: dict) -> dict:
        if v['init'] == 'new':
            return self.M.lora_init(v['seed'])
        d = {'production': os.path.join(WORK, 'adapter_production_current')}.get(v['init']) or os.path.join(OUT, v['init'])
        x = self.M.lora_load(os.path.join(d, 'adapter_model.safetensors'))
        return {m: (a, b * self.np.float32(v['scale'])) for m, (a, b) in x.items()}

    def go(self) -> None:
        c = self.c
        prod = self.M.lora_load(os.path.join(WORK, 'adapter_production_current', 'adapter_model.safetensors'))
        path = os.path.join(TMP, 'ref.json')
        if os.path.exists(path):
            ref = json.load(open(path, encoding='utf-8'))
        else:  # 物差し: 本番・元のモデル・本番を弱めたもの・前回の Phase 1（GPU で学習したもの）
            old = os.path.join(WORK, 'adapter_reboot_v2_phase1', 'adapter_model.safetensors')
            cand = [('production', prod, 2.0), ('元のモデル', prod, 0.0), ('本番x0.8', prod, 1.6)] + ([('GPUのPhase1', self.M.lora_load(old), 2.0)] if os.path.exists(old) else [])
            cand += [(None, prod, 2.0)] * (c.n - len(cand))
            ref = self.score(*map(list, zip(*cand[:c.n])), 'ref')
            json.dump(ref, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        self.show(ref, ref['production'])
        own = self.own_targets() if any(v['general'] in ('self', 'both') for v in self.vs) else {}
        loras = [self.start_lora(v) for v in self.pad]
        names = [v['name'] for v in self.vs] + [None] * (c.n - len(self.vs))
        res = {}
        for ph in ('p1', 'p2'):
            if not any(v[ph] for v in self.vs):
                continue
            loras = self.phase(ph, loras, own)
            res[ph] = self.show(self.score(names, loras, [2.0] * c.n, ph), ref['production'])
            for v, l in zip(self.vs, loras):
                self.M.lora_save(l, os.path.join(self.dir, v['name']), os.path.join(WORK, 'adapter_production_current', 'adapter_config.json'))
            with open(os.path.join(self.dir, 'result.json'), 'w', encoding='utf-8') as f:
                json.dump({'run': self.run, 'result': res, 'ref': ref}, f, ensure_ascii=False, indent=1)


def main(argv: list) -> int:
    if not argv:
        return supervise()
    global LANES, LENGTH
    run = next(r for r in read_plan()['runs'] if r['id'] == argv[1])
    LANES, LENGTH = int(run.get('lanes', LANES)), int(run.get('length', LENGTH))
    prepare()
    Session(resolve(run)).go()
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
