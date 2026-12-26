"""スマホで動く形（4 ビット圧縮の GGUF・アプリが送るプロンプト）と、学習・判定で使う形との差を CPU で測る。
学習と判定は「圧縮なしのモデル ＋ 学習用のプロンプト」、アプリは「Q4_K_M ＋ アプリのプロンプト」なので、判定の点がそのまま
スマホの点とは限らない。同じ計算エンジン（llama.cpp）・同じ問題・同じ採点で 2 つの違いを別々に測る。

  訳す:   python tools/phone_gap_cpu.py gen <作業フォルダ> <モデル.gguf> <追加学習.gguf | none> <train | app | app_hist> <出力.jsonl> [flores=300 blind=600 ...] [分割 i/n]
  意味の近さの点を足す: python tools/phone_gap_cpu.py mx <作業フォルダ> <出力.jsonl> <採点モデルの置き場> [gen と同じ問題数]
  draw の一部だけ: part=名前 を足すと、draw_sources.jsonl の part がその名前の行だけを使う
  何通りも訳す: gen に n=8 を足すと、1 問につき貪欲 1 つと抽選 8 通りを書き出す（同じ訳は 1 つにまとめる。先頭が貪欲）
  訳し戻す: draw_sources.jsonl の行に "back": true があれば、訳を元の言語へもう一度訳した文も書き出す（元の言葉が戻らない文 = 知らない言葉の候補）
  比べる: python tools/phone_gap_cpu.py report <作業フォルダ> 基準=<出力.jsonl> 名前=<出力.jsonl> ...   （同じ名前を何度も書くと分割ぶんを合わせる）
<追加学習.gguf> は「a.gguf@0.7」で強さ、「a.gguf@0.5+b.gguf@0.5」で 2 つの混ぜ合わせ
プロンプトの形: train = 学習と判定、app = アプリ（会話の履歴なし）、app_hist = アプリ（前の会話 3 組つき。アプリが履歴を付ける日本語↔ネパール語だけ）

GitHub の実行ログは公開なので、問題文と訳は表示しない（点と問題番号だけ）。出力.jsonl を外へ出すときは必ず暗号化する。"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline'))

DIRS = ['ja->ne', 'ne->ja', 'ja->vi', 'vi->ja']
SETS = {'flores': 300, 'care_ref': 10 ** 6, 'field_reg': 10 ** 6, 'weak': 10 ** 6, 'glossary': 10 ** 6, 'fresh': 10 ** 6, 'blind': 600,
        'dev': 0, 'care_new': 0, 'field': 0, 'draw': 0, 'words': 0, 'ask': 0, 'newq': 0}  # newq = 主な判定の新しい問題（new_gate_questions.py で採点する）/ dev = 判定に入れていない開発用の問題（追加学習の強さ選びと同じもの。lora_strength.dev_items）/ care_new = そのうち新しく書いた介護の文だけ /
                                              # field = 現場の誤りの型（学習に使わない対。lora_strength.field_held）/ draw = 学習用の文（draw_sources.jsonl。自分の訳を何通りも作って、強化学習の対にする）
                                              # words = 学習の材料に無かった介護の言葉（dev_words_claude.jsonl。学習に使わない）/ ask = 弱点を探すために訳させる文（保管場所の ask_words.jsonl）。どちらも鍵の語が訳に出たかを数える
CHRF_SETS = ('flores', 'care_ref', 'fresh', 'dev', 'care_new', 'field')  # 正解訳との近さで測るセット（fresh = アプリの会話集などから抜いた、まっさらな問題）
DRAW = {'temp': 0.6, 'top_p': 0.95, 'top_k': 64}  # n=8 のときの抽選のしかた（runner/tpu_train.py の RANK と同じ値）
TAG = '<|plamo:tag|>'


def load_items(work: str, sizes: dict) -> list:
    """評価問題を 1 つの一覧にする。id は「セット:番号」。原文には判定と同じ前処理（ネパール語の数詞→数字）を通す。"""
    import reboot_v2_pipeline as P
    cfg = P._load_rules_cfg(work)
    pipe = cfg['pipeline']
    ps = P._app_preprocess_fn((cfg.get('stat_eval') or {}).get('blind_promotion_gate') or {})
    out = []

    def add(name, rows):
        for i, r in enumerate(rows[:sizes.get(name, 0)] if name not in ('flores', 'blind') else rows):
            g = [[x.get('src', ''), x.get('tgt', '')] if isinstance(x, dict) else list(x) for x in (r.get('glossary') or [])]
            out.append({'id': f'{name}:{i}', 'set': name, 'sl': r['sl'], 'tl': r['tl'], 'src': r['src'], 'in': ps(r['sl'], r['src']),
                        'glossary': g, 'row': r})

    if sizes.get('flores'):
        path, _ = P._find_flores_file(work, work, pipe.get('external_flores_gz', 'external_bench_flores200_devtest_4dir.jsonl.gz'))
        if path:
            add('flores', P._load_flores_items(path, DIRS, sizes['flores'])[0])
    if sizes.get('care_ref'):
        add('care_ref', P._care_ref_rows(work))
    if sizes.get('field_reg'):
        add('field_reg', P._field_reg_rows(work, pipe))
    if sizes.get('weak'):
        add('weak', P._weak_area_rows(work, pipe))
    if sizes.get('glossary'):
        add('glossary', P._glossary50_rows(work, pipe))
    if sizes.get('fresh'):
        add('fresh', [r for r in P._fresh_judge_rows(work) if r.get('ref')])
    for name in ('dev', 'care_new'):
        if sizes.get(name):
            import lora_strength as LS
            rows = LS.dev_items(P, work, work, pipe, {**LS.DEFAULTS, **((cfg.get('training') or {}).get('lora_strength') or {})})
            add(name, [r for r in rows if name == 'dev' or r['set'] == name])
    if sizes.get('field'):
        import lora_strength as LS
        add('field', LS.field_held(LS._read([os.path.join(work, 'distill_cpo_claude.jsonl')])))
    if sizes.get('draw'):
        with open(os.path.join(work, 'draw_sources.jsonl'), encoding='utf-8') as f:
            # part = 1 つのファイルに何種類かの文を入れて、別々の条件で訳させるとき（part=名前 か part=名前,名前 の行だけ使う）
            part = [x for x in str(sizes.get('part') or '').split(',') if x]
            # gloss = アプリの規則が付けた用語のヒント（アプリと同じ形で訳させて、まちがいを探すとき）
            add('draw', [{'sl': r['src_lang'], 'tl': r['tgt_lang'], 'src': r['source'], 'ref': r.get('target'), 'glossary': r.get('gloss'), 'pair': r.get('pair'), 'check': r.get('check'), 'back': r.get('back')}
                         for r in map(json.loads, f) if not part or r.get('part') in part])
    for name, path in (('words', os.path.join(os.path.dirname(P.__file__), 'dev_words_claude.jsonl')), ('ask', os.path.join(work, 'ask_words.jsonl'))):
        if sizes.get(name):
            with open(path, encoding='utf-8') as f:
                rows = [json.loads(l) for l in f if l.strip()]
            # gloss = アプリの用語のヒントを付けて訳させるとき（方向ごとの [[元の語, 訳], …]）
            add(name, [{'sl': d[:2], 'tl': d[-2:], 'src': r[d[:2]], 'ref': r[d[-2:]], 'key': r['key'][d[-2:]], 'glossary': (r.get('gloss') or {}).get(d)} for d in DIRS for r in rows])
    if sizes.get('newq'):  # 番号は問題のものをそのまま使う
        out += [{'id': r['id'], 'set': 'newq', 'sl': r['sl'], 'tl': r['tl'], 'src': r['src'], 'in': ps(r['sl'], r['src']), 'glossary': [], 'row': r}
                for r in P._new_main_rows(work)[:sizes['newq']]]
    if sizes.get('blind'):
        with open(os.path.join(work, 'eval_benchmark_2000.json'), encoding='utf-8') as f:
            rows = json.load(f)['items']
        dev = set(cfg['stat_eval']['dev_categories'])
        rows = [r for r in rows if r['category'] not in dev]
        step = max(1, len(rows) // sizes['blind'])  # 分野が偏らないよう等間隔に取る
        add('blind', rows[::step][:sizes['blind']])
    return out


def history_turns(work: str, items: list, n: int = 3) -> list:
    """前の会話の代わりに、学習用の介護文（評価には入っていない）から同じ方向の n 組を問題ごとに決まった選び方で取る。"""
    import hashlib
    pool = {}
    with open(os.path.join(work, 'reboot_v2_care_core.jsonl'), encoding='utf-8') as f:
        for r in map(json.loads, f):
            if len(r['source']) <= 60:
                pool.setdefault((r['src_lang'], r['tgt_lang']), []).append((r['source'], r['target']))
    out = []
    for x in items:
        ps = pool[(x['sl'], x['tl'])]
        h = int(hashlib.md5(x['id'].encode()).hexdigest(), 16)
        out.append([ps[(h >> (32 * j)) % len(ps)] for j in range(n)])
    return out


class Llama:
    """llama.cpp で複数の文をまとめて貪欲に訳す。止める印と 1 行目だけ使う点は判定と同じ。"""

    def __init__(self, model: str, lora: str | None, seqs: int = 8, ctx_per_seq: int = 1024, threads: int | None = None, lora_scale: float = 1.0, shared: bool = False):
        import llama_cpp as L
        self.L, self.seqs, self.ctx_per_seq = L, seqs, ctx_per_seq
        self._quiet = L.llama_log_callback(lambda level, text, ud: None)
        L.llama_log_set(self._quiet, ctypes.c_void_p(0))
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.model = L.llama_model_load_from_file(model.encode(), mp)
        assert self.model, f'モデルを読めません: {model}'
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        cp = L.llama_context_default_params()
        cp.n_seq_max, cp.n_ctx, cp.n_batch, cp.n_ubatch = seqs, seqs * ctx_per_seq, 2048, 512
        cp.n_threads = cp.n_threads_batch = threads or os.cpu_count() or 4
        cp.kv_unified = shared  # 同じプロンプトから何通りも訳すとき、プロンプトの計算を 1 度で済ませる
        self.ctx = L.llama_init_from_model(self.model, cp)
        assert self.ctx, 'コンテキストを作れません'
        if lora:  # 「a.gguf@0.5+b.gguf@0.5」= 2 つの追加学習を割合で足す（重みの混ぜ合わせと同じ計算になる）
            parts = [(f, float(w or 1.0) * lora_scale) for f, _, w in (x.partition('@') for x in lora.split('+'))]
            ads = [L.llama_adapter_lora_init(self.model, f.encode()) for f, _ in parts]
            assert all(ads), f'追加学習を読めません: {lora}'
            n = len(parts)
            rc = L.llama_set_adapters_lora(self.ctx, (L.llama_adapter_lora_p_ctypes * n)(*ads), n, (ctypes.c_float * n)(*(w for _, w in parts)))
            assert rc == 0, f'追加学習を適用できません: {rc}'
        self.batch = L.llama_batch_init(2048, 0, 1)
        self.stop = {self.tokenize(TAG, False)[0], L.llama_vocab_eos(self.vocab), L.llama_vocab_bos(self.vocab)}

    def tokenize(self, text: str, special: bool = True) -> list:
        b = text.encode('utf-8')
        n = -self.L.llama_tokenize(self.vocab, b, len(b), None, 0, special, True)
        buf = (self.L.llama_token * max(n, 1))()
        got = self.L.llama_tokenize(self.vocab, b, len(b), buf, n, special, True)
        assert got == n, 'トークン化に失敗'
        return list(buf[:n])

    def detok(self, ids: list) -> str:
        out = b''
        for t in ids:
            buf = ctypes.create_string_buffer(256)
            n = self.L.llama_token_to_piece(self.vocab, t, buf, 256, 0, False)
            out += buf.raw[:max(n, 0)]
        return out.decode('utf-8', 'ignore')

    def pick(self, logits, rng) -> int:
        """次の語。rng が None なら一番確率の高い語、あれば DRAW の温度と top_p で抽選。"""
        import numpy as np
        if rng is None:
            return int(logits.argmax())
        ix = np.argpartition(logits, -DRAW['top_k'])[-DRAW['top_k']:]
        ix = ix[np.argsort(-logits[ix])]
        p = np.exp((logits[ix] - logits[ix[0]]).astype(np.float64) / DRAW['temp'])
        p /= p.sum()
        p[np.cumsum(p) - p >= DRAW['top_p']] = 0
        return int(rng.choice(ix, p=p / p.sum()))

    def translate(self, prompts: list, max_new: list, log=None, draw: int = 0) -> list:
        """draw = 0 なら 1 問に 1 つの訳。1 以上なら 1 問に [貪欲, 抽選 1, ..., 抽選 draw] の一覧（プロンプトの計算は使い回す）。"""
        import numpy as np
        L, B = self.L, self.batch
        mem = L.llama_get_memory(self.ctx)
        L.llama_memory_clear(mem, True)
        toks = [self.tokenize(p) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -len(toks[i]))
        outs, slots, done, n_gen, t0 = [[None] * (1 + draw) for _ in prompts], {}, 0, 0, time.time()
        assert self.seqs > draw, '同時に訳す数が足りません'

        def put(tok, pos, sid, want):
            i = B.n_tokens
            B.token[i], B.pos[i], B.n_seq_id[i], B.logits[i] = tok, pos, 1, int(want)
            B.seq_id[i][0] = sid
            B.n_tokens = i + 1
            return i

        free = list(range(self.seqs))
        while order or slots:
            B.n_tokens, want, new = 0, {}, {}
            for sid, s in slots.items():
                want[sid] = put(s['last'], s['pos'], sid, True)
                s['pos'] += 1
            while len(free) > draw and order and B.n_tokens + len(toks[order[0]]) <= 2048:
                i, sids = order.pop(0), [free.pop() for _ in range(1 + draw)]
                p = toks[i]
                for j, t in enumerate(p):
                    ix = put(t, j, sids[0], j == len(p) - 1)
                new[sids[0]] = sids[1:]
                for k, sid in enumerate(sids):
                    want[sid] = ix
                    slots[sid] = {'i': i, 'k': k, 'pos': len(p), 'gen': [], 'cap': min(max_new[i], self.ctx_per_seq - len(p) - 1), 'rng': np.random.default_rng([i, k]) if k else None}
            rc = L.llama_decode(self.ctx, B)
            assert rc == 0, f'llama_decode={rc}'
            for a, more in new.items():
                for b in more:
                    L.llama_memory_seq_cp(mem, a, b, -1, -1)
            for sid, ix in want.items():
                s = slots[sid]
                t = self.pick(np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, ix), shape=(self.n_vocab,)), s['rng'])
                n_gen += 1
                if t not in self.stop:
                    s['gen'].append(t)
                    s['last'] = t
                if t in self.stop or len(s['gen']) >= s['cap']:
                    outs[s['i']][s['k']] = re.split(r'<\|plamo:|\n', self.detok(s['gen']).strip())[0].strip()
                    L.llama_memory_seq_rm(mem, sid, -1, -1)
                    del slots[sid]
                    free.append(sid)
                    done += 1
                    if log and done % (log * (1 + draw)) == 0:
                        dt = time.time() - t0
                        print(f'  {done // (1 + draw)}/{len(prompts)} 問 {dt:.0f} 秒 ({n_gen / dt:.0f} トークン/秒)', flush=True)
        return outs if draw else [o[0] for o in outs]


def _sizes(args: list) -> tuple:
    """「flores=300 blind=600 0/2」→ (問題数, (何番目, 分割数))"""
    sizes, shard = dict(SETS), (0, 1)
    for a in args:
        if a.startswith('n='):
            continue
        if '=' in a:
            k, v = a.split('=')
            if k == 'part':
                sizes[k] = v
                continue
            assert k in SETS, f'セット名が違います: {k}'
            sizes[k] = int(v)
        else:
            shard = tuple(int(x) for x in a.split('/'))
    return sizes, shard


def mx(argv: list) -> int:
    """gen の出力に、意味の近さの点（公開の採点モデル MetricX-24。0 = 誤りなし 〜 25）を足す。正解の訳がある問題だけ。"""
    import subprocess
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runner'))
    import jax
    import jax.numpy as jnp
    import jax_metricx as X
    import numpy as np
    work, path, folder = argv[:3]
    # pair = 英語と人の訳の対を集めるとき（訳は英語 → 日本語）: 人の訳と日本語（mx）、英語と人の訳（mx2）が合っているかを、正解なしの形で採点する
    # check = 正解の訳が原文に合っているか（mx2）も、正解なしの形で採点する（集めた対に、合っていない物が混ざっているとき）
    items = {x['id']: x for x in load_items(work, _sizes(argv[3:])[0]) if x['row'].get('ref') or x['row'].get('pair')}
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(ln) for ln in f]

    def get(url: str, to: str) -> str:
        if not os.path.isfile(to):
            subprocess.run(['curl', '-fsSL', '--retry', '5', '--create-dirs', '-o', to, url], check=True)
        return to
    weights, spm = X.fetch(folder, get)
    with open('/proc/cpuinfo') as f:
        fast = 'amx_bf16' in f.read()
    t0, tok, ask = time.time(), X.Tokens(spm), [r for r in rows if r['id'] in items]
    p, f = jax.tree.map(jnp.asarray, X.load(weights, jnp.bfloat16 if fast else jnp.float32)), jax.jit(X.score)
    def words(x, y):
        z = x['row'].get('pair')
        return tok.sp.encode(X.text_qe(z, y))[:X.BUCKETS[-1]] if z else tok(x['src'], y, x['row']['ref'])
    todo = [(r, 'mx', words(items[r['id']], r['pred'])) for r in ask]
    todo += [(r, 'mx2', tok.sp.encode(X.text_qe(x['src'], z))[:X.BUCKETS[-1]]) for r in ask for x in [items[r['id']]]
             if (z := x['row'].get('pair') or (x['row']['ref'] if x['row'].get('check') else None))]
    for part, ids, n in X.batches([w for _, _, w in todo], 16):
        s = np.asarray(f(p, ids, n))
        for j, i in enumerate(part):
            todo[i][0][todo[i][1]] = round(float(s[j]), 4)
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    print(f'✅ 意味の近さ {len(ask)} 問 {time.time() - t0:.0f} 秒')
    return 0


def gen(argv: list) -> int:
    work, model, lora, form, out = argv[:5]
    sizes, shard = _sizes(argv[5:])
    assert form in ('train', 'app', 'app_hist'), 'プロンプトの形は train・app・app_hist'
    import reboot_v2_pipeline as P
    items = load_items(work, sizes)
    if form == 'app_hist':
        items = [x for x in items if 'vi' not in (x['sl'], x['tl'])]
    items = items[shard[0]::shard[1]]
    if form == 'train':
        P._PROMPT['form'] = 'train'

    def prompt(sl, tl, text, glossary, turns=()):
        if form == 'train':
            return P._build_pfml3_prefix({'source': text, 'src_lang': sl, 'tgt_lang': tl, 'glossary': glossary})
        return P._app_prompt(sl, tl, text, glossary, turns)

    turns = history_turns(work, items) if form == 'app_hist' else [()] * len(items)
    prompts = [prompt(x['sl'], x['tl'], x['in'], x['glossary'], h) for x, h in zip(items, turns)]
    t0, n = time.time(), next((int(a[2:]) for a in argv if a.startswith('n=')), 0)
    eng = Llama(model, None if lora == 'none' else lora, **({'seqs': 2 * (1 + n), 'ctx_per_seq': 512, 'shared': True} if n else {}))  # 「ファイル@0.7」= 追加学習を 0.7 倍の強さで効かせる
    scale = '+'.join(x.partition('@')[2] or '1' for x in lora.split('+'))
    preds = eng.translate(prompts, [256 if x['set'] in ('flores', 'care_ref', 'dev', 'care_new', 'field') or len(x['in']) > 60 else 128 for x in items], log=200, draw=n)
    ps = P._app_preprocess_fn((P._load_rules_cfg(work).get('stat_eval') or {}).get('blind_promotion_gate') or {})
    again = [i for i, (x, y) in enumerate(zip(items, preds)) if x['row'].get('back') and y and not n]
    back = dict(zip(again, eng.translate([prompt(items[i]['tl'], items[i]['sl'], ps(items[i]['tl'], preds[i]), []) for i in again], [128] * len(again), log=200))) if again else {}
    with open(out, 'w', encoding='utf-8') as f:
        for i, (x, p) in enumerate(zip(items, preds)):
            for y in dict.fromkeys(p) if n else [p]:
                f.write(json.dumps({'id': x['id'], 'pred': y, **({'back': back[i]} if i in back else {})}, ensure_ascii=False) + '\n')
    print(f'✅ {len(items)} 問 {time.time() - t0:.0f} 秒 | {os.path.basename(model)} | 追加学習 {"なし" if lora == "none" else "あり（強さ " + scale + "）"} | プロンプト {form}')
    return 0


def score(work: str, items: list, runs: dict) -> dict:
    """runs = {名前: {id: 訳}}。最初の名前を基準に、訳の近さ（chrF++ と対応ありブートストラップ）と合格数を比べる。点だけを返す。"""
    import reboot_v2_pipeline as P
    sb = P._import_sacrebleu()
    cfg = P._load_rules_cfg(work)
    names = list(runs)
    base, out = names[0], {}
    for st in SETS:
        xs = [x for x in items if x['set'] == st and all(x['id'] in runs[n] for n in names)]
        if not xs:
            continue
        rows, res = [x['row'] for x in xs], {}
        keys = [f"{x['sl']}->{x['tl']}" for x in xs]
        for n in names:
            pr = [runs[n][x['id']] for x in xs]
            r = {'n': len(xs), 'same_as_base': sum(a == runs[base][x['id']] for a, x in zip(pr, xs))}
            if st in CHRF_SETS:
                refs = [x['ref'] for x in rows]
                ch = lambda ix: round(sb.corpus_chrf([pr[i] for i in ix], [[refs[i] for i in ix]], word_order=2).score, 2)
                r['chrf'] = {'all': ch(range(len(xs))), **{d: ch([i for i, k in enumerate(keys) if k == d]) for d in DIRS if d in keys}}
                if n != base:
                    bs = P._bootstrap_by_dir(sb, keys, pr, [runs[base][x['id']] for x in xs], refs, [d for d in DIRS if d in keys])
                    r['diff'] = {k: {'delta': v['delta'], 'ci95': v['ci95'], 'p': v['p_two_sided']} for k, v in bs.items() if v}
            elif st in ('field_reg', 'weak'):
                s = P._field_reg_score(rows, pr, None, 0.0, False, False)
                r.update(hits=s['hits'], by_dir=s['by_dir'], by_category=s['by_category'], failed=[f['id'] for f in s['failures']])
            elif st == 'glossary':
                s = P._glossary50_score(rows, pr, None, 0.0)
                r.update(hits=s['hits'], by_dir=s['by_dir'])
            elif st in ('words', 'ask'):
                ok = [bool(re.search(x['key'], y + ' ', re.I)) for x, y in zip(rows, pr)]
                r.update(hits=sum(ok), by_dir={d: f'{sum(o for o, k in zip(ok, keys) if k == d)}/{keys.count(d)}' for d in DIRS})
            else:
                s = P._score_gate_outputs(rows, pr, cfg)
                r.update(hits=sum(s['per_pass']), errors={**s['error_counts'], **s['semantic_domain_counts']},
                         by_dir={d: f"{sum(o for o, k in zip(s['per_pass'], keys) if k == d)}/{keys.count(d)}" for d in DIRS})
            res[n] = r
        out[st] = res
    return out


def report(argv: list) -> int:
    work = argv[0]
    runs = {}
    for a in argv[1:]:
        n, p = a.split('=', 1)
        with open(p, encoding='utf-8') as f:
            runs.setdefault(n, {}).update({r['id']: r['pred'] for r in map(json.loads, f)})
    out = score(work, load_items(work, {**SETS, 'flores': int(os.environ.get('FLORES', SETS['flores'])),
                                        'blind': int(os.environ.get('BLIND', SETS['blind']))}), runs)
    for st, res in out.items():
        print(f'=== {st}')
        for n, r in res.items():
            print(f'  {n}: ' + json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit({'gen': gen, 'mx': mx, 'report': report}[sys.argv[1]](sys.argv[2:]))
