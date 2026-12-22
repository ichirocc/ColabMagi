"""追加学習（LoRA）を効かせる強さを選んで、重みに焼き込む。

元のモデルと追加学習の重みを足す割合を変えるだけなので、学習し直さずに「介護文の改善」と「一般文の力」の釣り合いを取れる
（重みの補間。強さ 0 = 元のモデル、1 = 学習したまま）。2026-12-22 の測定（スマホと同じ 4 ビット・アプリの形・2,216 問）では、
学習したままの本番は一般文（FLORES）の chrF++ が元のモデルより 2.6 低く、強さ 0.5 でほぼ元の力に戻った。
学習の採否（CPO・仕上げ・改善ループ）はどれも介護文の検証損失で決めていて、一般文の低下が見えていなかった。

選ぶのに使うのは、学習にも判定にも入れていない開発用の問題だけ:
  general = FLORES の dev（判定は devtest と NTREX）/ app = アプリの会話集から分けた human_phrases_dev_*.jsonl /
  care = 検証用に取り分けた人訳（val）のうち、原文も訳も学習データに出てこないもの（val の半分ほどは、逆方向などで学習データにもある）/
  care_new = 新しく書いた介護の場面の文（dev_care_claude.jsonl。日本語・ネパール語・ベトナム語の 117 組を 4 方向で使う）。
             val は学習データとよく似た文が多く、2026-12-22 の候補が判定の介護文（CareRef-200）で下がったことに気づけなかったため足した。
             判定の問題・学習データと似た文が無いことを確かめてある。学習にも判定にも入れない
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata

DEFAULTS = {'enabled': False, 'grid': [1.0, 0.9, 0.8, 0.7, 0.6, 0.5], 'general_per_dir': 100, 'care_per_dir': 100, 'min_per_dir': 15, 'app_file': 'human_phrases_dev_ja_ne.jsonl',
            'care_new_file': 'dev_care_claude.jsonl', 'general_file': 'external_bench_flores200_dev_4dir.jsonl.gz', 'weights': {'general': 1.0, 'app': 1.0, 'care': 1.0},
            'max_drop': {'app': 0.5, 'care': 0.5}, 'min_gain': 0.2}


def scale_weights(sd: dict, s: float) -> dict:
    """LoRA の効きを s 倍にする（A・B の積なので B だけに掛ける）。"""
    return {k: (v * s if 'lora_B' in k or 'lora_embedding_B' in k else v) for k, v in sd.items()}


def _norm(t: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()


def _read(paths: list) -> list:
    p = next((q for q in paths if os.path.isfile(q)), None)
    if not p:
        return []
    with open(p, encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def dev_items(P, work_dir: str, out_dir: str, pipe: dict, sc: dict) -> list:
    roots = (out_dir, os.path.join(work_dir, 'build'), work_dir)
    dirs = [f'{a}->{b}' for a, b in (('ja', 'ne'), ('ne', 'ja'), ('ja', 'vi'), ('vi', 'ja'))]
    out, n = [], int(sc['general_per_dir'])
    path, _ = P._find_flores_file(work_dir, out_dir, sc['general_file'])
    if n and path:
        out += [{'set': 'general', 'sl': x['sl'], 'tl': x['tl'], 'src': x['src'], 'ref': x['ref']} for x in P._load_flores_items(path, dirs, n)[0]]
    out += [{'set': 'app', 'sl': r['src_lang'], 'tl': r['tgt_lang'], 'src': r['source'], 'ref': r['target'], 'glossary': r.get('glossary')}
            for r in _read([os.path.join(work_dir, sc['app_file'])])]
    # 学習データにある文（どちらの側でも）と、参考表示用の「まっさらな問題」は外す
    used = {_norm(r.get(k)) for fn in ('train_phase1_jsonl', 'train_phase2_jsonl') if pipe.get(fn)
            for r in _read([os.path.join(d, pipe[fn]) for d in roots]) for k in ('source', 'target')}
    used |= {_norm(r.get('src')) for r in (P._fresh_judge_rows(work_dir) if hasattr(P, '_fresh_judge_rows') else [])}
    care = {}
    for r in _read([os.path.join(d, pipe.get('val_jsonl_name') or '-') for d in roots]):
        g = care.setdefault((r.get('src_lang'), r.get('tgt_lang')), [])
        if r.get('source') and r.get('target') and len(g) < int(sc['care_per_dir']) and not {_norm(r['source']), _norm(r['target'])} & used:
            g.append({'set': 'care', 'sl': r['src_lang'], 'tl': r['tgt_lang'], 'src': r['source'], 'ref': r['target'], 'glossary': r.get('glossary')})
    out += [x for g in care.values() if len(g) >= int(sc['min_per_dir']) for x in g]  # 数問しかない方向は点がぶれるので使わない
    new = _read([os.path.join(os.path.dirname(os.path.abspath(__file__)), sc.get('care_new_file') or '-')])
    return out + [{'set': 'care_new', 'sl': d[:2], 'tl': d[-2:], 'src': r[d[:2]], 'ref': r[d[-2:]]} for d in dirs for r in new]


LATE = r'claude_r[4-9]_'  # 12-22 に昇格した本番の学習より後に作った対の型


def field_held(pairs: list, per_dir: int = 60) -> list:
    """現場の誤りの型の問題。今の本番が学習に使っていない Claude の対（LATE の型）を、型が偏らないよう方向ごとに取り分け、正しい訳を正解・誤った訳を bad にする。
    ここに入れた文は強化学習に使わない（本番も新しい候補も、同じように初めて見る文で比べる）。どの型も 3 分の 2 は学習に残す。"""
    by = {}
    for r in pairs:
        if re.match(LATE, r.get('domain') or '') and r.get('chosen') and r.get('rejected'):
            by.setdefault((r['src_lang'], r['tgt_lang']), {}).setdefault(r['domain'], []).append(r)
    out = []
    for _, kinds in sorted(by.items()):
        qs = [sorted(v, key=lambda r: hashlib.md5(r['source'].encode('utf-8')).hexdigest())[:-(-len(v) // 3)] for _, v in sorted(kinds.items())]
        out += [q[j] for j in range(max(map(len, qs))) for q in qs if j < len(q)][:per_dir]
    return [{'set': 'field', 'sl': r['src_lang'], 'tl': r['tgt_lang'], 'src': r['source'], 'ref': r['chosen'], 'bad': r['rejected']} for r in out]


def table_row(sacrebleu, items: list, preds: list) -> dict:
    """{セット: {方向: chrF++}}"""
    groups = {}
    for x, p in zip(items, preds):
        g = groups.setdefault(x['set'], {}).setdefault(f"{x['sl']}->{x['tl']}", ([], []))
        g[0].append(p or '')
        g[1].append(x['ref'])
    return {s: {d: round(sacrebleu.corpus_chrf(h, [r], word_order=2).score, 3) for d, (h, r) in v.items()} for s, v in groups.items()}


def choose(table: dict, sc: dict) -> tuple:
    """table = {強さ: table_row}。強さ 1（学習したまま）との差をセットごとに方向の平均で出し、重みつき平均がいちばん大きい強さを選ぶ。
    max_drop を超えて下がるセットがある強さは選ばない。差が min_gain に届かなければ 1 のまま。戻り値 (強さ, 強さごとの差)。"""
    base, diffs = table[1.0], {}
    for s, row in table.items():
        d = {k: sum(row[k][x] - base[k][x] for x in base[k]) / len(base[k]) for k in base}
        w = {k: float((sc.get('weights') or {}).get(k, 1.0)) for k in d}
        d['score'] = sum(d[k] * w[k] for k in w) / (sum(w.values()) or 1.0)
        d['ok'] = all(d[k] >= -float(v) for k, v in (sc.get('max_drop') or {}).items() if k in d)
        diffs[s] = {k: (round(v, 3) if not isinstance(v, bool) else v) for k, v in d.items()}
    ok = [s for s in diffs if diffs[s]['ok']]
    best = max(ok, key=lambda s: (diffs[s]['score'], s)) if ok else 1.0
    return (best if diffs[best]['score'] >= float(sc.get('min_gain', 0.0)) else 1.0), diffs


def bake(adapter_dir: str, s: float) -> None:
    """アダプターの重みファイルを s 倍の強さに書き換える（設定の lora_alpha は変えない。訳の控えは重みの指紋で区別するため）。"""
    from safetensors.torch import load_file, save_file
    p = os.path.join(adapter_dir, 'adapter_model.safetensors')
    sd = {k: v.clone().contiguous() for k, v in scale_weights(load_file(p), s).items()}
    save_file(sd, p + '.tmp', metadata={'format': 'pt'})
    os.replace(p + '.tmp', p)


def calibrate(P, model, tokenizer, stop_ids, adapter_dir: str, work_dir: str, out_dir: str, cfg: dict, init_bs: int = 24) -> dict:
    """model（adapter_dir を読み込んだもの）で強さごとに開発用の問題を訳し、いちばん良い強さを adapter_dir に焼き込む。戻り値 = 記録。"""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    sc = {**DEFAULTS, **((cfg.get('training') or {}).get('lora_strength') or {})}
    items = dev_items(P, work_dir, out_dir, cfg['pipeline'], sc)
    info = {'strength': 1.0, 'n': {}, 'diffs': {}}
    for x in items:
        info['n'][x['set']] = info['n'].get(x['set'], 0) + 1
    if 'general' not in info['n'] or len(info['n']) < 2:
        info['status'] = 'no_dev_sets'
        print(f"ℹ️ [強さの調整] 開発用の問題がそろわないので省略します: {info['n']}", flush=True)
        return info
    sb = P._import_sacrebleu()
    ps = P._app_preprocess_fn((cfg.get('stat_eval') or {}).get('blind_promotion_gate') or {})
    prompts = [P._build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': ps(x['sl'], x['src']), 'glossary': x.get('glossary')}) for x in items]
    orig = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    table = {}
    for s in sorted({1.0, *map(float, sc['grid'])}, reverse=True):
        set_peft_model_state_dict(model, scale_weights(orig, s))
        table[s] = table_row(sb, items, list(P._translate_batched_safe(model, tokenizer, prompts, stop_ids, init_bs=init_bs, max_new_toks=256, label=f'強さ{s:.2f}')))
    set_peft_model_state_dict(model, orig)
    best, info['diffs'] = choose(table, sc)
    info.update(strength=best, table=table, status='ok')
    for s in sorted(table, reverse=True):
        d = info['diffs'][s]
        print(f"   強さ {s:.2f}: " + ' / '.join(f'{k} {d[k]:+.2f}' for k in ('general', 'app', 'care') if k in d)
              + f" → 総合 {d['score']:+.2f}" + ('' if d['ok'] else '（下がりすぎ）') + (' ★' if s == best else ''), flush=True)
    if best != 1.0:
        bake(adapter_dir, best)
    print(f"🎚️ [強さの調整] {best:.2f} 倍に決めました（{info['n']}、差は学習したままとの chrF++ の差）", flush=True)
    return info


def mix(dst: str, other: str, w: float) -> float:
    """dst の追加学習を「dst × (1 − w) ＋ other × w」に置き換える。それぞれが足す行列を割合どおりに足し、元と同じ大きさの A・B に戻す（特異値分解）。
    戻り値 = 元の大きさに戻したあとに残った割合（1 に近いほど、足した行列そのもの）。"""
    import torch
    from safetensors.torch import load_file, save_file
    cfg = []
    for d in (dst, other):
        with open(os.path.join(d, 'adapter_config.json'), encoding='utf-8') as f:
            c = json.load(f)
        cfg.append([c.get(k) for k in ('r', 'lora_alpha', 'use_rslora', 'use_dora')])
    a, b = (load_file(os.path.join(d, 'adapter_model.safetensors')) for d in (dst, other))
    if cfg[0] != cfg[1] or {k: v.shape for k, v in a.items()} != {k: v.shape for k, v in b.items()}:
        raise ValueError('形の違う追加学習は混ぜられません')
    out, kept, full = {}, 0.0, 0.0
    for ka in (k for k in a if '.lora_A.' in k):
        kb, r = ka.replace('.lora_A.', '.lora_B.'), a[ka].shape[0]
        qa, ra = torch.linalg.qr(torch.cat([a[ka], b[ka]]).double().T)
        qb, rb = torch.linalg.qr(torch.cat([a[kb] * (1.0 - w), b[kb] * w], 1).double())
        u, s, vt = torch.linalg.svd(rb @ ra.T)
        q = s[:r].sqrt()
        out[ka] = ((q[:, None] * vt[:r]) @ qa.T).to(a[ka].dtype).contiguous()
        out[kb] = (qb @ (u[:, :r] * q)).to(a[kb].dtype).contiguous()
        kept, full = kept + float((s[:r] ** 2).sum()), full + float((s ** 2).sum())
    if set(out) != set(a):
        raise ValueError(f'混ぜ方の分からない重みがあります: {sorted(set(a) - set(out))[:3]}')
    p = os.path.join(dst, 'adapter_model.safetensors')
    save_file(out, p + '.tmp', metadata={'format': 'pt'})
    os.replace(p + '.tmp', p)
    return kept / max(full, 1e-30)
