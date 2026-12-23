"""意味の近さで候補と本番を比べる（昇格ゲート用。ユーザー 2026-12-20 の選択: COMET と判定役 LLM の両方を昇格の条件にする）。

- COMET: Unbabel/wmt22-comet-da（Apache-2.0・登録不要）。参照訳つきの問題（一般文 FLORES/NTREX・CareRef-200・Blind の ref つき）で、
  文ごとの点を候補と本番で比べ、対応ありブートストラップで「本番より有意に下がったか」を見る。
  公式パッケージ unbabel-comet は transformers<5 / numpy<2 を要求して実行環境と衝突するため、同じ重み・同じ計算式
  （XLM-R large の全 25 層を sparsemax 重みで混ぜる → 平均プーリング → [mt, ref, mt*ref, |mt-ref|, mt*src, |mt-src|] → 前向き網）
  をここで組み直している。公式実装との一致は CPU で確認済み（tests/test_semantic_eval.py の数値と同じ式）。
- 判定役 LLM: Qwen/Qwen2.5-7B-Instruct（Apache-2.0・登録不要）。学習の先生には使わず、判定だけ。
  Blind・CareRef で候補と本番の訳が違う問題について、A/B の順番を入れ替えて 2 回聞き、次の 1 文字（A/B）の確率で勝ち負けを決める。
  勝ち・負けの数を符号検定（両側）にかけ、本番が有意に勝てば昇格しない。
  ルール判定（Blind の合否）と片方だけ合格の問題では、判定役がルールと同じ側を選んだ割合も出す（判定役の当たり具合の目安）。

ゲート本体（reboot_v2_pipeline.py）からは子プロセスとして起動する（親は GPU 1 枚しか見えないため、子には 2 枚とも見せる）。
  python semantic_eval.py spec.json  → spec['out'] に結果 JSON
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

COMET_REPO = 'Unbabel/wmt22-comet-da'
COMET_ENCODER = 'FacebookAI/xlm-roberta-large'
JUDGE_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
LANG_NAMES = {'ja': 'Japanese', 'ne': 'Nepali', 'vi': 'Vietnamese', 'en': 'English'}


# ---------------------------------------------------------------- 統計（CPU だけで動く・テスト対象）
def paired_bootstrap_mean(c: list, b: list, n_boot: int = 1000, seed: int = 20261220) -> dict:
    """文ごとの点の平均差（候補−本番）と 95%CI・両側 p。"""
    n = len(c)
    if n == 0:
        return {'n': 0, 'delta': 0.0, 'ci95': [0.0, 0.0], 'p_two_sided': 1.0}
    d = [float(x) - float(y) for x, y in zip(c, b)]
    mean = sum(d) / n
    rng = random.Random(seed)
    sims = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        sims.append(s / n)
    sims.sort()
    lo, hi = sims[int(0.025 * n_boot)], sims[min(n_boot - 1, int(0.975 * n_boot))]
    le = sum(1 for x in sims if x <= 0) / n_boot
    ge = sum(1 for x in sims if x >= 0) / n_boot
    p = min(1.0, 2 * min(le, ge))
    return {'n': n, 'delta': round(mean, 5), 'ci95': [round(lo, 5), round(hi, 5)], 'p_two_sided': round(p, 4),
            'candidate': round(sum(map(float, c)) / n, 5), 'baseline': round(sum(map(float, b)) / n, 5)}


def sign_test(wins: int, losses: int) -> float:
    """引き分けを除いた勝ち・負けの両側符号検定（正確二項）。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2 * p), 6)


def judge_verdict(p_cand_first: float, p_cand_second: float, margin: float = 0.1) -> int:
    """2 回（順番を入れ替え）の「候補が良い」確率の平均で、+1=候補の勝ち / -1=本番の勝ち / 0=引き分け。"""
    p = (float(p_cand_first) + float(p_cand_second)) / 2.0
    if p > 0.5 + margin:
        return 1
    if p < 0.5 - margin:
        return -1
    return 0


def comet_guard(summary: dict, alpha: float = 0.05, min_drop: float = 0.0) -> bool:
    """COMET が本番より有意に下がったら False。"""
    if not summary or not summary.get('n'):
        return True
    return not (summary['delta'] < -float(min_drop) and summary['p_two_sided'] < alpha)


def judge_guard(summary: dict, alpha: float = 0.05) -> bool:
    """判定役 LLM で本番が有意に勝ったら False。"""
    if not summary or not (summary.get('wins', 0) + summary.get('losses', 0)):
        return True
    return not (summary['losses'] > summary['wins'] and summary['p_sign'] < alpha)


def judge_pairs(items: list, cand: list, base: list, max_items: int, seed: int = 20261220) -> list:
    """候補と本番の訳が違う問題だけを選ぶ（空白の違いは同じとみなす）。多すぎるときは決まった乱数で間引く。"""
    out = []
    for i, it in enumerate(items):
        c, b = (cand[i] or '').strip(), (base[i] or '').strip()
        if not c or not b or ' '.join(c.split()) == ' '.join(b.split()):
            continue
        out.append(dict(it, cand=c, base=b))
    if len(out) > max_items:
        rng = random.Random(seed)
        out = sorted(rng.sample(out, max_items), key=lambda x: x.get('_i', 0))
    return out


def judge_prompt(it: dict, first: str, second: str) -> str:
    sl, tl = LANG_NAMES.get(it['sl'], it['sl']), LANG_NAMES.get(it['tl'], it['tl'])
    ref = f"Reference translation ({tl}, may be one of several valid ways): {it['ref']}\n" if it.get('ref') else ''
    return (f"Source ({sl}): {it['src']}\n{ref}"
            f"Translation A ({tl}): {first}\nTranslation B ({tl}): {second}\n\n"
            f"Which translation conveys the meaning of the source more accurately and naturally in {tl}? "
            "Check negation and prohibitions, numbers, times and amounts, omissions and additions first. "
            "Answer with a single letter: A or B.")


def error_prompt(it: dict, hyp: str) -> str:
    """訳 1 つに「意味の誤り」があるかを聞く（言い回しの好みと分けるため。参考表示だけに使う）。"""
    sl, tl = LANG_NAMES.get(it['sl'], it['sl']), LANG_NAMES.get(it['tl'], it['tl'])
    ref = f"Reference translation ({tl}, may be one of several valid ways): {it['ref']}\n" if it.get('ref') else ''
    return (f"Source ({sl}): {it['src']}\n{ref}Translation ({tl}): {hyp}\n\n"
            "Does the translation change the meaning of the source? Answer Yes if something is omitted or added, a negation or "
            "prohibition is wrong, a number, time, day or amount is wrong, the person who acts is wrong, or a word means something else. "
            "Answer No if only the wording, politeness or style is different. Answer with a single word: Yes or No.")


def meaning_verdict(err_cand: float, err_base: float, thr: float = 0.5) -> int:
    """片方だけに意味の誤りがあるときの勝ち負け。+1 = 本番だけが誤り（候補の勝ち）、-1 = 候補だけが誤り、0 = 両方正しい・両方誤り。"""
    c, b = err_cand >= thr, err_base >= thr
    return 0 if c == b else (-1 if c else 1)


# ---------------------------------------------------------------- COMET（wmt22-comet-da を組み直したもの）
def _sparsemax(z):
    import torch
    zs, _ = torch.sort(z, descending=True)
    k = torch.arange(1, z.numel() + 1, dtype=z.dtype, device=z.device)
    cs = torch.cumsum(zs, 0)
    sup = (1 + k * zs) > cs
    kz = int(sup.nonzero().max().item()) + 1
    tau = (cs[kz - 1] - 1) / kz
    return torch.clamp(z - tau, min=0)


class CometScorer:
    def __init__(self, device: str = 'cpu', dtype=None, ckpt_path: str | None = None):
        import torch
        from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel
        if ckpt_path is None:
            from huggingface_hub import hf_hub_download
            ckpt_path = hf_hub_download(COMET_REPO, 'checkpoints/model.ckpt')
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = sd.get('state_dict', sd)
        self.tok = AutoTokenizer.from_pretrained(COMET_ENCODER)
        cfg = XLMRobertaConfig.from_pretrained(COMET_ENCODER)
        enc = XLMRobertaModel(cfg, add_pooling_layer=False)
        enc_sd = {k[len('encoder.model.'):]: v for k, v in sd.items() if k.startswith('encoder.model.')}
        missing, _unexp = enc.load_state_dict(enc_sd, strict=False)
        missing = [m for m in missing if 'position_ids' not in m and not m.startswith('pooler')]
        assert not missing, f'COMET encoder weights missing: {missing[:5]}'
        n_layers = cfg.num_hidden_layers + 1
        self.scalars = torch.stack([sd[f'layerwise_attention.scalar_parameters.{i}'].reshape(()) for i in range(n_layers)]).float()
        self.gamma = sd['layerwise_attention.gamma'].reshape(()).float()
        lin = sorted({int(k.split('.')[2]) for k in sd if k.startswith('estimator.ff.') and k.endswith('.weight')})
        self.ff = [(sd[f'estimator.ff.{j}.weight'].float(), sd[f'estimator.ff.{j}.bias'].float()) for j in lin]
        self.device = device
        self.dtype = dtype or torch.float32
        self.enc = enc.to(device=device, dtype=self.dtype).eval()
        self.w = (_sparsemax(self.scalars) * self.gamma).to(device)
        self.ff = [(w.to(device), b.to(device)) for w, b in self.ff]

    def embed(self, texts: list, bs: int = 32, max_len: int = 512):
        import torch
        out = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i] or ''))
        with torch.no_grad():
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                b = self.tok([texts[i] or '' for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(self.device)
                hs = self.enc(**b, output_hidden_states=True).hidden_states
                mix = sum(self.w[j] * hs[j].float() for j in range(len(hs)))
                m = b['attention_mask'].unsqueeze(-1).float()
                emb = (mix * m).sum(1) / m.sum(1)
                for k, i in enumerate(idx):
                    out[i] = emb[k]
        return torch.stack(out) if out else None

    def score(self, src: list, mt: list, ref: list, bs: int = 32) -> list:
        import torch
        if not mt:
            return []
        uniq = list(dict.fromkeys(list(src) + list(mt) + list(ref)))
        pos = {t: i for i, t in enumerate(uniq)}
        E = self.embed(uniq, bs=bs)
        s = E[[pos[t] for t in src]]
        h = E[[pos[t] for t in mt]]
        r = E[[pos[t] for t in ref]]
        x = torch.cat([h, r, h * r, (h - r).abs(), h * s, (h - s).abs()], dim=1)
        for j, (w, b) in enumerate(self.ff):
            x = x @ w.T + b
            if j < len(self.ff) - 1:
                x = torch.tanh(x)
        return [round(float(v), 5) for v in x.squeeze(-1).tolist()]


# ---------------------------------------------------------------- 判定役 LLM
JUDGE_MIN_GIB = 17  # Qwen2.5-7B fp16（約 15.2GiB）＋作業分


class Judge:
    def __init__(self, model_id: str = JUDGE_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        n = torch.cuda.device_count()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = 'left'
        if n == 0:  # テスト用（小さいモデルで CPU）
            self.m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
            self.a = self.tok.encode('A', add_special_tokens=False)[0]
            self.b = self.tok.encode('B', add_special_tokens=False)[0]
            self.max_memory = {'cpu': 'all'}
            return
        mm = {}
        for d in range(n):
            free, _tot = torch.cuda.mem_get_info(d)
            mm[d] = f'{max(1, int(free / 2**30 - 1.5))}GiB'
        mm['cpu'] = '0GiB'
        _tot = sum(int(v[:-3]) for v in mm.values())
        if _tot < JUDGE_MIN_GIB and 'qwen2.5-7b' in model_id.lower():
            # 7B の fp16 は約 15GiB。足りないときは 15GB のダウンロードを始める前にやめる（Colab の T4 1 枚など）→ 未測定
            raise RuntimeError(f'判定役 LLM に GPU メモリが足りません（空き合計 {_tot}GiB < {JUDGE_MIN_GIB}GiB）')
        self.m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map='auto', max_memory=mm).eval()
        self.a = self.tok.encode('A', add_special_tokens=False)[0]
        self.b = self.tok.encode('B', add_special_tokens=False)[0]
        self.max_memory = mm

    def prob_first(self, prompts: list, bs: int = 8) -> list:
        """各プロンプトで「A」と答える確率（A/B の 2 択に正規化）。"""
        return self._prob_two(prompts, self.a, self.b, bs)

    def prob_yes(self, prompts: list, bs: int = 8) -> list:
        """各プロンプトで「Yes」と答える確率（Yes/No の 2 択に正規化）。"""
        y, n = (self.tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', 'No'))
        return self._prob_two(prompts, y, n, bs)

    def _prob_two(self, prompts: list, first: int, second: int, bs: int) -> list:
        import torch
        msgs = [self.tok.apply_chat_template([{'role': 'system', 'content': 'You are a careful professional translation evaluator for elderly-care communication.'},
                                              {'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        out = []
        with torch.no_grad():
            for s in range(0, len(msgs), bs):
                b = self.tok(msgs[s:s + bs], return_tensors='pt', padding=True).to(self.m.device)
                # 最後の位置だけ語彙に通す（全位置の logits は 8 文 × 長いプロンプト × 語彙 15 万で数 GiB になり、L4 の残りに響く）
                try:
                    hs = self.m.base_model(**b).last_hidden_state[:, -1, :]
                    lg = self.m.get_output_embeddings()(hs.to(self.m.get_output_embeddings().weight.device)).float()
                except (AttributeError, TypeError):
                    lg = self.m(**b).logits[:, -1, :].float()
                two = torch.stack([lg[:, first], lg[:, second]], dim=1)
                two = torch.nan_to_num(two, nan=0.0, posinf=1e4, neginf=-1e4)
                out.extend(torch.softmax(two, dim=1)[:, 0].tolist())
        return out


def table_key(first: str, prompt: str) -> str:
    """採点の表の鍵。first = 2 択の 1 つめ（'A' か 'Yes'）。"""
    import hashlib
    return hashlib.sha256(f'{first}|{prompt}'.encode('utf-8')).hexdigest()[:32]


class TableJudge:
    """先に分けて採点した表を引く判定役（GPU なしで判定を動かすとき。tools/gate_cpu.py）。表に無い質問があれば KeyError → 未測定になる。"""
    max_memory = {'cpu': 'table'}

    def __init__(self, path: str):
        with open(path, encoding='utf-8') as f:
            self.t = {r['h']: r['p'] for r in map(json.loads, f)}

    def prob_first(self, prompts: list, bs: int = 0) -> list:
        return [self.t[table_key('A', p)] for p in prompts]

    def prob_yes(self, prompts: list, bs: int = 0) -> list:
        return [self.t[table_key('Yes', p)] for p in prompts]


def comet_key(src: str, mt: str, ref: str) -> str:
    import hashlib
    return hashlib.sha256(json.dumps([src, mt, ref], ensure_ascii=False).encode('utf-8')).hexdigest()[:32]


class TableComet:
    """先に分けて計算した COMET の点の表を引く（TableJudge と同じ使い方）。"""

    def __init__(self, path: str):
        with open(path, encoding='utf-8') as f:
            self.t = {r['h']: r['s'] for r in map(json.loads, f)}

    def score(self, src: list, mt: list, ref: list, bs: int = 0) -> list:
        return [self.t[comet_key(*x)] for x in zip(src, mt, ref)]


def _score_comet_sets(sc, sets: dict, n_boot: int) -> dict:
    out = {}
    for name, s in (sets or {}).items():
        if not s.get('src'):
            continue
        c = sc.score(s['src'], s['cand'], s['ref'])
        b = sc.score(s['src'], s['base'], s['ref'])
        summ = paired_bootstrap_mean(c, b, n_boot=n_boot)
        dirs = s.get('dirs') or []
        by_dir = {}
        for d in sorted(set(dirs)):
            ix = [i for i, x in enumerate(dirs) if x == d]
            by_dir[d] = paired_bootstrap_mean([c[i] for i in ix], [b[i] for i in ix], n_boot=n_boot)
        summ['by_dir'] = by_dir
        out[name] = summ
        print(f"🧠 [COMET {name}] 候補 {summ['candidate']:.4f} / 本番 {summ['baseline']:.4f} 差 {summ['delta']:+.4f} "
              f"(95%CI {summ['ci95'][0]:+.4f}〜{summ['ci95'][1]:+.4f}, p={summ['p_two_sided']}, n={summ['n']})", flush=True)
    return out


def _judge_items(j, items: list, margin: float) -> tuple:
    """A/B の順を入れ替えて 2 回聞き、勝ち負けを数える。戻り値 (集計, 問題ごとの結果)。"""
    p1 = j.prob_first([judge_prompt(x, x['cand'], x['base']) for x in items])   # A=候補
    p2 = j.prob_first([judge_prompt(x, x['base'], x['cand']) for x in items])   # A=本番
    wins = losses = ties = 0
    agree = disagree = 0
    by_dir, per = {}, []
    for x, a, b in zip(items, p1, p2):
        v = judge_verdict(a, 1.0 - b, margin)
        wins += v > 0
        losses += v < 0
        ties += v == 0
        d = by_dir.setdefault(f"{x['sl']}->{x['tl']}", {'wins': 0, 'losses': 0, 'ties': 0})
        d['wins' if v > 0 else ('losses' if v < 0 else 'ties')] += 1
        if x.get('rule_cand') is not None and x.get('rule_cand') != x.get('rule_base') and v != 0:
            agree += (v > 0) == bool(x['rule_cand'])
            disagree += (v > 0) != bool(x['rule_cand'])
        per.append({'id': x.get('id'), 'set': x.get('set'), 'dir': f"{x['sl']}->{x['tl']}", 'src': x['src'],
                    'cand': x['cand'], 'base': x['base'], 'p_cand': round((a + 1.0 - b) / 2, 4), 'verdict': v})
    for d in by_dir.values():
        d['p_sign'] = sign_test(d['wins'], d['losses'])
    return ({'n': len(items), 'wins': wins, 'losses': losses, 'ties': ties, 'p_sign': sign_test(wins, losses), 'by_dir': by_dir,
             'rule_agreement': ({'agree': agree, 'disagree': disagree,
                                 'rate': round(agree / (agree + disagree), 4) if agree + disagree else None})}, per)


def _judge_meaning(j, items: list, per: list) -> dict:
    """勝ち負けがついた問題のうち、意味の誤りが片方だけにあるものを数える（参考表示。言い回しの好みによる勝ち負けを除いて見るため）。"""
    ix = [i for i, r in enumerate(per) if r['verdict'] != 0]
    if not ix:
        return {'n': 0, 'wins': 0, 'losses': 0, 'both_wrong': 0, 'both_right': 0, 'p_sign': 1.0, 'by_dir': {}}
    ec = j.prob_yes([error_prompt(items[i], items[i]['cand']) for i in ix])
    eb = j.prob_yes([error_prompt(items[i], items[i]['base']) for i in ix])
    out = {'n': len(ix), 'wins': 0, 'losses': 0, 'both_wrong': 0, 'both_right': 0}
    by_dir = {}
    for i, c, b in zip(ix, ec, eb):
        v = meaning_verdict(c, b)
        k = 'wins' if v > 0 else ('losses' if v < 0 else ('both_wrong' if c >= 0.5 else 'both_right'))
        out[k] += 1
        d = by_dir.setdefault(per[i]['dir'], {'wins': 0, 'losses': 0, 'both_wrong': 0, 'both_right': 0})
        d[k] += 1
        per[i]['err_cand'], per[i]['err_base'] = round(c, 4), round(b, 4)
    for d in list(by_dir.values()) + [out]:
        d['p_sign'] = sign_test(d['wins'], d['losses'])
    out['by_dir'] = by_dir
    return out


def run(spec: dict) -> dict:
    """spec の comet_sets / judge_items が合否に使う本体。comet_sets_ref / judge_items_ref は参考表示だけ（res['ref'] に入れ、合否と errors には混ぜない）。
    judge_items_ref は集計だけを返し、文は結果に残さない（対訳を作る側が読むと、まっさらな問題でなくなるため）。"""
    import time
    import torch
    res = {'comet': None, 'judge': None, 'errors': []}
    ref = {'comet': None, 'judge': None, 'errors': []}
    has_ref = bool(spec.get('comet_sets_ref') or spec.get('judge_items_ref') or spec.get('judge_meaning'))
    if has_ref:
        res['ref'] = ref
    n_boot = int(spec.get('n_boot', 1000))
    cuda = torch.cuda.is_available()
    # --- COMET ---
    t0 = time.time()
    try:
        table = os.environ.get('MAGI_COMET_TABLE')
        sc = TableComet(table) if table else CometScorer(device='cuda:0' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.float32)
        res['comet'] = _score_comet_sets(sc, spec.get('comet_sets'), n_boot)
        if spec.get('comet_sets_ref'):
            try:
                ref['comet'] = _score_comet_sets(sc, spec['comet_sets_ref'], n_boot)
            except Exception as e:  # noqa: BLE001
                ref['errors'].append(f'COMET: {type(e).__name__}: {str(e)[:300]}')
                print(f'ℹ️ 参考の COMET は省略: {e}', flush=True)
        del sc
        if cuda:
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        res['errors'].append(f'COMET: {type(e).__name__}: {str(e)[:300]}')
        print(f'⚠️ COMET を測れませんでした: {e}', flush=True)
    res['comet_sec'] = round(time.time() - t0, 1)
    # --- 判定役 LLM ---
    t1 = time.time()
    j, margin = None, float(spec.get('judge_margin', 0.1))
    try:
        items = spec.get('judge_items') or []
        if items or spec.get('judge_items_ref'):
            table = os.environ.get('MAGI_JUDGE_TABLE')
            j = TableJudge(table) if table else Judge(spec.get('judge_model') or JUDGE_MODEL)
        if items:
            summ, per = _judge_items(j, items, margin)
            res['judge'] = {'model': spec.get('judge_model') or JUDGE_MODEL, **summ,
                            'max_memory': {str(k): v for k, v in j.max_memory.items()}, 'items': per}
            ra = summ['rule_agreement']
            print(f"⚖️ [判定役 {res['judge']['model']}] {len(items)}問（訳が違う問題）: 候補の勝ち {summ['wins']} / 本番の勝ち {summ['losses']} / 引き分け {summ['ties']} "
                  f"p={summ['p_sign']} | ルール判定との一致 {ra['agree']}/{ra['agree'] + ra['disagree']}", flush=True)
    except Exception as e:  # noqa: BLE001
        res['errors'].append(f'judge: {type(e).__name__}: {str(e)[:300]}')
        print(f'⚠️ 判定役 LLM を動かせませんでした: {e}', flush=True)
    res['judge_sec'] = round(time.time() - t1, 1)
    # --- 参考表示（合否に使わない）。ここで時間切れになっても本体の結果が残るよう、先に書いておく ---
    if j is not None and has_ref:
        if spec.get('out'):
            _write(spec['out'], res)
        t2 = time.time()
        try:
            if spec.get('judge_meaning') and res.get('judge'):
                res['judge']['meaning'] = m = _judge_meaning(j, spec['judge_items'], res['judge']['items'])
                print(f"🧩 [意味の誤りだけ・参考] 勝ち負けがついた {m['n']}問のうち、本番だけが誤り {m['wins']} / 候補だけが誤り {m['losses']} "
                      f"(p={m['p_sign']}) | 両方とも意味は正しい {m['both_right']} / 両方誤り {m['both_wrong']}", flush=True)
            if spec.get('judge_items_ref'):
                summ, per = _judge_items(j, spec['judge_items_ref'], margin)
                if spec.get('judge_meaning'):
                    summ['meaning'] = _judge_meaning(j, spec['judge_items_ref'], per)
                by_set = {}
                for r in per:
                    d = by_set.setdefault(str(r['set']), {'wins': 0, 'losses': 0, 'ties': 0})
                    d['wins' if r['verdict'] > 0 else ('losses' if r['verdict'] < 0 else 'ties')] += 1
                ref['judge'] = dict(summ, by_set=by_set)
                print(f"🆕 [まっさらな問題・参考] 判定役 {summ['n']}問（訳が違う問題）: 候補の勝ち {summ['wins']} / 本番の勝ち {summ['losses']} / "
                      f"引き分け {summ['ties']} p={summ['p_sign']}", flush=True)
        except Exception as e:  # noqa: BLE001
            ref['errors'].append(f'judge: {type(e).__name__}: {str(e)[:300]}')
            print(f'ℹ️ 参考の判定は省略: {e}', flush=True)
        ref['judge_sec'] = round(time.time() - t2, 1)
    return res


def _write(path: str, res: dict) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> int:
    spec = json.load(open(sys.argv[1], encoding='utf-8'))
    _write(spec['out'], run(spec))
    return 0


if __name__ == '__main__':
    sys.exit(main())
