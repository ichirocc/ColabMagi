"""昇格の判定で使う判定役 LLM（Qwen2.5-7B）を CPU で動かし、2 つの訳のどちらが良いかを採点する。GPU の枠は使わない。
質問文・A/B を入れ替えて 2 回聞くこと・勝ち負けの決め方は判定（pipeline/semantic_eval.py）と同じ関数を使う。
違うのは計算の仕方だけ（判定 = GPU の半精度、ここ = llama.cpp の Q4_K_M）。

  採点:   python tools/judge_cpu.py gen <組.jsonl> <Qwen の gguf> <出力.jsonl> [分割 i/n]
  まとめ: python tools/judge_cpu.py report <組.jsonl> <出力.jsonl> ...
組の 1 行 = {"cmp": 比較の名前, "id", "set", "sl", "tl", "src", "ref", "cand", "base", "rule_cand", "rule_base"}
出力には確率だけを書く（文は書かない）。まとめも集計だけを表示する。"""
from __future__ import annotations

import ctypes
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline'))
import semantic_eval as SE  # noqa: E402

SYSTEM = 'You are a careful professional translation evaluator for elderly-care communication.'


class LlamaJudge:
    """semantic_eval.Judge と同じ prob_first / prob_yes を持つ CPU 版。同じ書き出しの部分は計算し直さない。"""

    def __init__(self, model: str, ctx: int = 4096, threads: int | None = None):
        import llama_cpp as L
        self.L = L
        self._quiet = L.llama_log_callback(lambda level, text, ud: None)
        L.llama_log_set(self._quiet, ctypes.c_void_p(0))
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.model = L.llama_model_load_from_file(model.encode(), mp)
        assert self.model, f'判定役のモデルを読めません: {model}'
        self.vocab = L.llama_model_get_vocab(self.model)
        cp = L.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch, cp.n_seq_max = ctx, 512, 512, 1
        cp.n_threads = cp.n_threads_batch = threads or os.cpu_count() or 4
        self.ctx = L.llama_init_from_model(self.model, cp)
        assert self.ctx, 'コンテキストを作れません'
        self.n_ctx, self.past, self.memo, self.n_eval = ctx, [], {}, 0

    def tokenize(self, text: str) -> list:
        b = text.encode('utf-8')
        n = -self.L.llama_tokenize(self.vocab, b, len(b), None, 0, False, True)
        buf = (self.L.llama_token * max(n, 1))()
        assert self.L.llama_tokenize(self.vocab, b, len(b), buf, n, False, True) == n, 'トークン化に失敗'
        return list(buf[:n])

    def _two(self, prompt: str, first: int, second: int) -> float:
        """次の 1 文字が first である確率（first / second の 2 択に正規化）。"""
        import math
        L = self.L
        toks = self.tokenize(f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n')
        assert len(toks) < self.n_ctx, f'質問が長すぎます: {len(toks)}'
        k = 0
        while k < min(len(toks) - 1, len(self.past)) and toks[k] == self.past[k]:
            k += 1
        L.llama_memory_seq_rm(L.llama_get_memory(self.ctx), 0, k, -1)
        for s in range(k, len(toks), 512):
            part = (L.llama_token * len(toks[s:s + 512]))(*toks[s:s + 512])  # 変数に持っておく（batch は場所だけを覚える）
            rc = L.llama_decode(self.ctx, L.llama_batch_get_one(part, len(part)))
            assert rc == 0, f'llama_decode={rc}'
        self.past = toks
        self.n_eval += len(toks) - k
        lg = L.llama_get_logits_ith(self.ctx, -1)
        return 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, lg[second] - lg[first]))))

    def _run(self, prompts: list, words: tuple) -> list:
        ids = [self.tokenize(w)[0] for w in words]
        for p in sorted({p for p in prompts if (words, p) not in self.memo}):  # 並べ替え = 書き出しが同じ質問を続ける
            self.memo[(words, p)] = self._two(p, *ids)
        return [self.memo[(words, p)] for p in prompts]

    def prob_first(self, prompts: list, bs: int = 0) -> list:
        return self._run(prompts, ('A', 'B'))

    def prob_yes(self, prompts: list, bs: int = 0) -> list:
        return self._run(prompts, ('Yes', 'No'))


def read_jsonl(path: str) -> list:
    with open(path, encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def gen(argv: list) -> int:
    pairs, model, out = argv[:3]
    i, n = (int(x) for x in (argv[3] if len(argv) > 3 else '0/1').split('/'))
    items = read_jsonl(pairs)
    keys = sorted({(x['set'], x['id']) for x in items})
    random.Random(20261222).shuffle(keys)  # 途中で切れても、書けた分が偏りのない標本になるように
    groups = {k: [] for k in keys[i::n]}  # 同じ問題の比較は続けて採点する（書き出しが同じなので速い）
    for x in items:
        if (x['set'], x['id']) in groups:
            groups[(x['set'], x['id'])].append(x)
    j, t0, done, ks = LlamaJudge(model), time.time(), 0, list(groups)
    with open(out, 'w', encoding='utf-8') as f:
        for s in range(0, len(ks), 10):
            xs = [x for k in ks[s:s + 10] for x in groups[k]]
            j.prob_first([p for x in xs for p in (SE.judge_prompt(x, x['cand'], x['base']), SE.judge_prompt(x, x['base'], x['cand']))])
            per = SE._judge_items(j, xs, 0.1)[1]
            SE._judge_meaning(j, xs, per)
            for x, r in zip(xs, per):
                f.write(json.dumps({'cmp': x['cmp'], 'set': x['set'], 'id': x['id'], **{k: r[k] for k in ('p_cand', 'verdict', 'err_cand', 'err_base') if k in r}}) + '\n')
            f.flush()
            j.memo.clear()
            done += len(xs)
            print(f'  {done}/{sum(map(len, groups.values()))} 組 {time.time() - t0:.0f} 秒 ({j.n_eval / (time.time() - t0):.0f} トークン/秒)', flush=True)
    return 0


def summarize(items: list, res: dict) -> dict:
    """{比較: {セット（all を含む）: 集計}}。集計の数え方は判定と同じ（引き分けを除いた両側符号検定）。"""
    out = {}
    for x in items:
        r = res.get((x['cmp'], x['set'], x['id']))
        if r is None:
            continue
        v = r['verdict']
        m = SE.meaning_verdict(r['err_cand'], r['err_base']) if 'err_cand' in r else 0
        for s in ('all', x['set']):
            for d in ('all', f"{x['sl']}->{x['tl']}"):
                c = out.setdefault(x['cmp'], {}).setdefault(s, {}).setdefault(d, dict.fromkeys(('wins', 'losses', 'ties', 'm_wins', 'm_losses', 'agree', 'disagree'), 0))
                c['wins' if v > 0 else 'losses' if v < 0 else 'ties'] += 1
                c['m_wins'] += m > 0
                c['m_losses'] += m < 0
                if x.get('rule_cand') is not None and x['rule_cand'] != x.get('rule_base') and v:
                    c['agree' if (v > 0) == bool(x['rule_cand']) else 'disagree'] += 1
    for a in out.values():
        for b in a.values():
            for c in b.values():
                c.update(p=SE.sign_test(c['wins'], c['losses']), m_p=SE.sign_test(c['m_wins'], c['m_losses']))
    return out


def report(argv: list) -> int:
    res = {(r['cmp'], r['set'], r['id']): r for p in argv[1:] for r in read_jsonl(p)}
    items = read_jsonl(argv[0])
    print(f'{len(res)}/{len(items)} 組')
    for cmp, a in sorted(summarize(items, res).items()):
        print(f'=== {cmp}')
        for s, b in a.items():
            for d, c in b.items():
                print(f"  {s:9s} {d:7s} 勝ち {c['wins']} / 負け {c['losses']} / 引き分け {c['ties']} p={c['p']:.3f} | 意味の誤りだけ: 勝ち {c['m_wins']} / 負け {c['m_losses']} "
                      f"p={c['m_p']:.3f}" + (f" | ルールと一致 {c['agree']}/{c['agree'] + c['disagree']}" if c['agree'] + c['disagree'] else ''))
    return 0


if __name__ == '__main__':
    sys.exit({'gen': gen, 'report': report}[sys.argv[1]](sys.argv[2:]))
