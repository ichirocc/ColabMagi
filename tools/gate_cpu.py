"""昇格の判定（pipeline の run_blind_statistical_gate_2000）を、GPU なしで GitHub の計算機（CPU）だけで動かす。
問題・採点・合格の条件は判定の関数をそのまま使い、計算の重い所だけを「先に分けて計算した表を引く」に差し替える:
  訳   … HF + GPU の代わりに llama.cpp。圧縮なし（f16）のモデル ＋ スマホに入れるのと同じ追加学習ファイル（GGUF）、同じプロンプト、同じ貪欲法
  判定役 … GPU の半精度の代わりに、同じ Qwen2.5-7B の GGUF。質問文と勝ち負けの決め方は同じ
  COMET … 同じコードを CPU で、分けて動かす
表に無い問題が 1 つでもあれば止まる（測れていない条件があるまま合格にしない）。

段取り（.github/workflows/gate-cpu.yml が順に呼ぶ。<判定> = 保管場所の中身を展開したフォルダ）:
  begin <判定>                                     重みの指紋を残し、GPU で計算した訳の控えを外す
  make  <判定> <強さ> <llama.cpp> <元モデルの設定> [元 [割合]]  追加学習を <強さ> 倍にした候補を作る（保管場所の候補をそのまま判定するときは不要）。
                                                  元 = adapter_production_current（本番。省いたとき）か adapter_reboot_v2（保管場所の候補）か
                                                       adapter_tpu（次の tpu か tried で取り出したもの）
                                                  割合 = 0〜1。渡すと、元 × 割合 ＋ 本番 × (1 − 割合) を候補にする（新しい学習の良さと本番の良さの釣り合いを取る）
  tpu   <判定> <top.tar> <run>/<条件>                TPU の学習（runner/tpu_train.py）の結果から、候補の元にする重みを取り出す
  tried <判定> <名前>                               保管場所の adapter_try_<名前>.safetensors（手元で少しだけ学ばせた重み）を候補の元にする
  ask   <判定> <asks.jsonl>                        判定を空回しして、訳す問題を集める
  reuse <asks.jsonl> <依頼> <前の訳のフォルダ> <出力>     前の判定で訳した分を <出力> に移し、残りだけを <asks.jsonl> に残す（依頼 = tools/gate_cpu_run.json の reuse）
  tr    <判定> <asks.jsonl> <f16.gguf> <出力> i/n     訳す
  spec  <判定> <spec.json> <訳の表...>               判定役に聞く組を書き出す
  judge <spec.json> <Qwen の gguf> <出力> i/n        採点する
  comet <spec.json> <出力> i/n                      意味の近さの点（COMET）を計算する
  final <判定> <採点の表> <COMET の表> <訳の表...>       判定を最後まで動かす（報告は <判定> に書かれる）
GitHub の実行ログは公開なので、判定の途中の表示（問題文を含む）は呼び出し側がファイルに落とし、公開してよい集計だけを summary で出す:
  summary <判定>
  save    <判定> <判定のログ> [replace]              保管場所に保存する（合格なら承認待ちに置く。本番には反映しない）
                                                  replace = 承認待ちの別の候補を置き換える（ユーザーがこちらを選んだときだけ）
訳と採点はそのままで、判定だけをやり直すとき（.github/workflows/gate-again.yml）:
  again   <規則> <依頼>                             依頼（tools/gate_again.json）の try の分だけ、規則の写しを書き換える"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'pipeline')]
import semantic_eval as SE  # noqa: E402

with open(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8') as _f:
    _PIPE = json.load(_f)['pipeline']
CAND, PROD, STAGE_GGUF, PROD_GGUF = 'adapter_reboot_v2', 'adapter_production_current', _PIPE['stage_gguf_name'], _PIPE['latest_gguf_name']
FROM_TPU = 'adapter_tpu'


class Stop(BaseException):
    """判定をここで止める合図。判定の中の except Exception に飲み込まれないよう BaseException にする。"""


def read_jsonl(path: str) -> list:
    with open(path, encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl(path: str, rows) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def ask_key(adapter: str, max_new: int, prompt: str) -> str:
    return hashlib.sha256(f'{adapter}|{int(max_new)}|{prompt}'.encode('utf-8')).hexdigest()[:32]


def clean_caches(work: str) -> None:
    """GPU で計算した訳の控えを外す（候補だけ CPU・本番だけ GPU、のように計算の仕方が混ざらないように）。累積の比較相手（care_ref_anchor）は残す。"""
    shutil.rmtree(os.path.join(work, 'gen_cache'), ignore_errors=True)
    shutil.rmtree(os.path.join(work, 'tr_memo'), ignore_errors=True)
    for fn in os.listdir(work):
        p = os.path.join(work, fn)
        if fn == 'semantic_cache.json':
            os.remove(p)
        elif fn.endswith('_cache.json') and fn != 'phase1_cache.json':
            with open(p, encoding='utf-8') as f:
                d = json.load(f)
            with open(p, 'w', encoding='utf-8') as f:
                json.dump({k: v for k, v in d.items() if 'float32' not in k}, f, ensure_ascii=False)


def _gate(work: str, translate, semantic=None):
    """判定の関数を、訳す所（と、あれば判定役を呼ぶ所）を差し替えて動かす。重みは読み込まない。"""
    from unittest.mock import MagicMock
    import peft
    import transformers
    import reboot_v2_pipeline as P
    for cls in (transformers.AutoModelForCausalLM, peft.PeftModel):
        cls.from_pretrained = staticmethod(lambda *a, **k: MagicMock())

    def tr(cur_model, tokenizer, prompts, stop_ids, init_bs, max_new_toks=192, pad_cache=None, label='', log_every=0):
        return [translate(label.rsplit(':', 1)[-1], max_new_toks, p) for p in prompts]
    P._translate_batched_safe = tr
    P._install_plamo_kv_fix = lambda *a, **k: None  # HF のモデルの読み込みに手を入れる処理（ここでは読み込まない）
    if semantic is not None:
        P._run_semantic_eval = semantic
    os.environ.update(MAGI_SEMANTIC_CPU='1', MAGI_SEMANTIC_REQUIRED='1')
    out = os.path.join(os.path.dirname(os.path.abspath(work)), 'gate_out')
    os.makedirs(out, exist_ok=True)
    return P.run_blind_statistical_gate_2000(work_dir=work, out_dir=out)


def begin(argv: list) -> int:
    """判定の前の準備: 重みの指紋を残し、GPU で計算した控えを外す。"""
    import reboot_v2_pipeline as P
    work = argv[0]
    with open(os.path.join(work, 'gate_start_sig.json'), 'w', encoding='utf-8') as f:
        json.dump({a: P._adapter_sig(work, a) for a in (PROD, CAND)}, f)
    clean_caches(work)
    return 0


def tpu(argv: list) -> int:
    """TPU の学習の結果（top.tar）から 1 つの条件の重みを取り出して、<判定>/adapter_tpu に置く。"""
    import tarfile
    work, tar, name = argv
    dst = os.path.join(work, FROM_TPU)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    with tarfile.open(tar) as t:
        for fn in ('adapter_model.safetensors', 'adapter_config.json'):
            with t.extractfile(f'{name}/{fn}') as r, open(os.path.join(dst, fn), 'wb') as w:
                shutil.copyfileobj(r, w)
    print(f'📥 TPU の学習の結果 {name} を候補の元にします')
    return 0


def tried(argv: list) -> int:
    """保管場所の adapter_try_<名前>.safetensors を <判定>/adapter_tpu に置く（設定は本番と同じ）。"""
    work, name = argv
    dst = os.path.join(work, FROM_TPU)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    shutil.copy(os.path.join(work, f'adapter_try_{name}.safetensors'), os.path.join(dst, 'adapter_model.safetensors'))
    shutil.copy(os.path.join(work, PROD, 'adapter_config.json'), dst)
    print(f'📥 手元で学ばせた重み {name} を候補の元にします')
    return 0


def make(argv: list) -> int:
    """候補 = 元の追加学習 × 強さ。重みに焼き込み、スマホ用のファイル（GGUF）も作り直す。"""
    import subprocess
    import lora_strength as LS
    work, s, llama, base_cfg, src = argv[0], float(argv[1]), argv[2], argv[3], (argv[4:] or [PROD])[0]
    part = float((argv[5:] or [1])[0])
    assert src in (PROD, CAND, FROM_TPU), f'元にできるのは {PROD}・{CAND}・{FROM_TPU} だけです: {src}'
    dst = os.path.join(work, CAND)
    if src != CAND:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(os.path.join(work, src), dst, copy_function=shutil.copy)  # copy = 更新時刻を今にする
    if part != 1:
        assert 0 < part < 1 and src != PROD, f'混ぜる割合か元が違います: {part} {src}'
        print(f'🥣 本番 × {1 - part:.2f} ＋ {src} × {part:.2f}（元の大きさに戻して残った割合 {LS.mix(dst, os.path.join(work, PROD), 1 - part):.5f}）')
    LS.bake(dst, s)
    env = dict(os.environ, PYTHONPATH=os.path.join(llama, 'gguf-py'))
    subprocess.run([sys.executable, os.path.join(llama, 'convert_lora_to_gguf.py'), dst, '--base', base_cfg, '--outtype', 'f16',
                    '--outfile', os.path.join(work, STAGE_GGUF)], check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(HERE, 'gate_cpu_run.json'), encoding='utf-8') as f:
        src = json.load(f).get('from') or src  # TPU の結果なら、どの条件かも残す
    with open(os.path.join(work, _PIPE['loop_report_file']), 'w', encoding='utf-8') as f:
        json.dump({'best_round': 0, 'history': [], 'lora_strength': {'strength': s, 'status': 'fixed', 'from': src, 'mix': part}}, f, ensure_ascii=False)
    shutil.rmtree(os.path.join(work, FROM_TPU), ignore_errors=True)
    print(f'🎚️ 候補 = {src} × {s:.2f}')
    return 0


def ask(argv: list) -> int:
    work, out = argv
    asked = {}

    def tr(a, n, p):
        k = ask_key(a, n, p)
        asked.setdefault(k, {'k': k, 'a': a, 'n': int(n), 'p': p})
        return ''

    def stop(*_a, **_k):
        raise Stop
    try:
        _gate(work, tr, stop)
        raise SystemExit('❌ 判定が意味の近さの段階まで進みませんでした')
    except Stop:
        pass
    names = sorted({x['a'] for x in asked.values()})
    assert names == sorted((CAND, PROD)), f'比べる相手が想定と違います: {names}'
    rows = sorted(asked.values(), key=lambda x: x['k'])  # 鍵の順 = 分野がばらける
    write_jsonl(out, rows)
    print(f'📝 訳す問題 {len(rows)} 件（候補と本番の合計）')
    return 0


ROLE = {'cand': CAND, 'prod': PROD}
CHECK_N, CHECK_SAME = 40, 0.9  # 前の訳を使うとき、候補と本番それぞれで訳し直して比べる数と、同じになるべき割合


def reuse(argv: list) -> int:
    """前の判定の訳のうち、同じ重み・同じ問題のものを使い回す。reuse = [{"run": 実行番号, "cand": "cand", "prod": "cand"}, ...]
    （左 = 今回の役、右 = その判定での役。例: その判定の候補が本番になったのなら "prod": "cand"）。
    役の書きまちがいに気付けるように、長い問題を少しだけ残して訳し直し、前の訳と比べる（tr が見る）。"""
    asks, req, folder, out = argv
    with open(req, encoding='utf-8') as f:
        plan = json.load(f).get('reuse') or []
    rows, old = read_jsonl(asks), {}
    for p in plan:
        t = {r['k']: r['t'] for r in read_jsonl(os.path.join(folder, f"{int(p['run'])}.jsonl"))}
        for x in rows:
            was = next((ROLE[p[r]] for r, a in ROLE.items() if a == x['a'] and r in p), None)
            if was and (k := ask_key(was, x['n'], x['p'])) in t:
                old.setdefault(x['k'], t[k])
    check = []
    for a in ROLE.values():
        xs = sorted((x for x in rows if x['a'] == a and x['k'] in old), key=lambda x: (-len(x['p']), x['k']))
        xs = xs[:max(CHECK_N, len(xs) // 2)]  # 長い文ほど、重みが違えば訳も違う
        check += [dict(x, old=old[x['k']]) for x in xs[::max(1, len(xs) // CHECK_N)][:CHECK_N]]
    left = [x for x in rows if x['k'] not in old]
    write_jsonl(asks, left + check)
    write_jsonl(out, [{'k': k, 't': t} for k, t in old.items()])
    print(f'♻️ 前の判定の訳を使う {len(old)} 件 / 訳す {len(left)} 件 ＋ 確かめに訳し直す {len(check)} 件')
    return 0


def tr(argv: list) -> int:
    import phone_gap_cpu as G
    work, asks, model, out, shard = argv
    i, n = (int(x) for x in shard.split('/'))
    rows, t0, res = read_jsonl(asks), time.time(), []
    rows = [x for x in rows if 'old' not in x][i::n] + [x for x in rows if 'old' in x and i == 0]  # 確かめは 1 か所にまとめる
    for a, g in ((CAND, STAGE_GGUF), (PROD, PROD_GGUF)):
        xs = [x for x in rows if x['a'] == a]
        if not xs:
            continue
        eng = G.Llama(model, os.path.join(work, g))
        ts = eng.translate([x['p'] for x in xs], [x['n'] for x in xs], log=200)
        res += [{'k': x['k'], 't': t} for x, t in zip(xs, ts) if 'old' not in x]
        same = [t == x['old'] for x, t in zip(xs, ts) if 'old' in x]
        if same:
            print(f'🔁 {a}: 訳し直しても前の訳と同じ {sum(same)}/{len(same)}')
            if sum(same) < CHECK_SAME * len(same):
                raise SystemExit(f'❌ {a} の前の訳は、いまの重みの訳ではないようです。reuse の実行番号と役を確かめてください')
    write_jsonl(out, res)
    print(f'✅ {len(res)} 件 {time.time() - t0:.0f} 秒')
    return 0


def _table(paths: list):
    t = {r['k']: r['t'] for p in paths for r in read_jsonl(p)}

    def look(a, n, p):
        k = ask_key(a, n, p)
        if k not in t:
            raise Stop(f'訳の表に無い問題があります（{a}）')
        return t[k]
    return look


def spec(argv: list) -> int:
    work, out, tables = argv[0], argv[1], argv[2:]

    def dump(_work, sp, *_a, **_k):
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(sp, f, ensure_ascii=False)
        raise Stop('spec')
    try:
        _gate(work, _table(tables), dump)
    except Stop as e:
        if str(e) != 'spec':
            raise SystemExit(f'❌ {e}')
        sp = json.load(open(out, encoding='utf-8'))
        print(f"⚖️ 判定役に聞く組: 合否に使う {len(sp['judge_items'])} / 参考 {len(sp.get('judge_items_ref') or [])}")
        return 0
    raise SystemExit('❌ 判定が意味の近さの段階まで進みませんでした')


def judge(argv: list) -> int:
    import judge_cpu
    path, model, out, shard = argv
    i, n = (int(x) for x in shard.split('/'))
    sp = json.load(open(path, encoding='utf-8'))
    j, t0, margin = judge_cpu.LlamaJudge(model), time.time(), float(sp.get('judge_margin', 0.1))
    items = (sp['judge_items'] + (sp.get('judge_items_ref') or []))[i::n]
    for s in range(0, len(items), 10):
        xs = items[s:s + 10]
        j.prob_first([p for x in xs for p in (SE.judge_prompt(x, x['cand'], x['base']), SE.judge_prompt(x, x['base'], x['cand']))])
        per = SE._judge_items(j, xs, margin)[1]
        if sp.get('judge_meaning'):
            SE._judge_meaning(j, xs, per)
        print(f'  {s + len(xs)}/{len(items)} 組 {time.time() - t0:.0f} 秒', flush=True)
    write_jsonl(out, [{'h': SE.table_key(w[0], p), 'p': v} for (w, p), v in j.memo.items()])
    return 0


def comet(argv: list) -> int:
    path, out, shard = argv
    i, n = (int(x) for x in shard.split('/'))
    sp = json.load(open(path, encoding='utf-8'))
    xs = sorted({(s, m, r) for part in ('comet_sets', 'comet_sets_ref') for v in (sp.get(part) or {}).values()
                 for k in ('cand', 'base') for s, m, r in zip(v['src'], v[k], v['ref'])})[i::n]
    sc, t0 = SE.CometScorer(device='cpu'), time.time()
    write_jsonl(out, [{'h': SE.comet_key(*x), 's': v} for x, v in zip(xs, sc.score(*map(list, zip(*xs))))])
    print(f'✅ COMET {len(xs)} 件 {time.time() - t0:.0f} 秒')
    return 0


def final(argv: list) -> int:
    work, jt, ct, tables = argv[0], argv[1], argv[2], argv[3:]
    os.environ.update(MAGI_JUDGE_TABLE=os.path.abspath(jt), MAGI_COMET_TABLE=os.path.abspath(ct))
    import reboot_v2_pipeline as P
    run = P._run_semantic_eval
    try:
        rep = _gate(work, _table(tables), lambda w, sp, timeout_s=3600: run(w, sp, max(timeout_s, 3 * 3600)))
    except Stop as e:
        raise SystemExit(f'❌ {e}')
    print(json.dumps({'promoted': rep.get('promoted')}))
    return 0


def patch_rules(rules: dict, changes: dict) -> dict:
    """「もし規則をこう変えたら」の分を書き換える。{"pipeline.a.b": 値} は場所を指し、
    {"reason:<名前>": [規則, ...]} は意味の規則（semantic_weakness_rules）のうち、その reason のものを差し替える。"""
    for k, v in changes.items():
        if k.startswith('reason:'):
            rs = rules['semantic_weakness_rules']
            hit = [i for i, x in enumerate(rs) if x.get('reason') == k[len('reason:'):]]
            if not hit:
                raise SystemExit(f'❌ {k} の規則がありません')
            rules['semantic_weakness_rules'] = rs[:hit[0]] + list(v) + [x for i, x in enumerate(rs) if i > hit[0] and i not in hit]
        else:
            *head, last = k.split('.')
            d = rules
            for h in head:
                d = d[h]
            d[last] = v
    return rules


def again(argv: list) -> int:
    path, req = argv
    with open(path, encoding='utf-8') as f:
        rules = json.load(f)
    with open(req, encoding='utf-8') as f:
        changes = json.load(f).get('try') or {}
    if changes:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(patch_rules(rules, changes), f, ensure_ascii=False)
        print(f'🧪 試しの判定: 規則を {len(changes)} か所だけ変えて見ます（保管場所には保存しません）')
    return 0


def public_summary(rep: dict) -> list:
    """公開の実行ログに出してよい集計だけ（問題文・訳は入れない）。"""
    b = lambda k: rep.get(k) or {}
    out = [f"合格: {rep.get('promoted')}", f"理由: {rep.get('promotion_reason')}",
           f"Blind 候補 {b('candidate_blind').get('pass')}/{b('candidate_blind').get('n')} 本番 {b('baseline_blind').get('pass')} "
           f"改善 {b('mcnemar_blind').get('c_improved')} 退行 {b('mcnemar_blind').get('b_regressed')} | 致命 {b('candidate_blind').get('critical_errs')} 対 {b('baseline_blind').get('critical_errs')}"]
    nm = b('new_main')
    if nm:
        out.append(f"新しい主な問題 {nm.get('n')} 問: 直した {nm.get('fixed')}/{nm.get('base_wrong')} 壊した {nm.get('broken')}/{nm.get('base_right')} "
                   f"差 {nm.get('net')} p={nm.get('p')} 方向別 {nm.get('by_dir')} | 意味が逆 {nm.get('reversed')}")
    for k, n in (('flores_200_devtest', '一般文'), ('care_ref_200', '介護 200 問')):
        o = (b(k).get('bootstrap') or {}).get('overall') or {}
        out.append(f"{n} chrF++ 差 {b(k).get('delta_overall')} CI {o.get('ci95')} p={o.get('p_two_sided')} 方向別 {b(k).get('delta_by_dir')}")
    for k, n in (('glossary_50', '用語集'), ('field_regression_48', '現場回帰')):
        out.append(f"{n} 候補 {b(k).get('hits')}/{b(k).get('n')} 本番 {b(k).get('baseline_hits')}")
    sem = b('semantic')
    for k, v in (sem.get('comet') or {}).items():
        out.append(f"COMET {k} 差 {v['delta']:+.4f} p={v['p_two_sided']}")
    j = sem.get('judge') or {}
    out.append(f"判定役 {j.get('n')} 組: 勝ち {j.get('wins')} 負け {j.get('losses')} 引き分け {j.get('ties')} p={j.get('p_sign')} | 意味の誤りだけ "
               + str({k: (j.get('meaning') or {}).get(k) for k in ('wins', 'losses', 'p_sign')}))
    fr = sem.get('fresh') or {}
    fj = (fr.get('semantic') or {}).get('judge') or {}
    out.append(f"まっさらな問題 chrF++ 差 {fr.get('delta_overall')} p={fr.get('p_two_sided')} | 判定役 勝ち {fj.get('wins')} 負け {fj.get('losses')} p={fj.get('p_sign')}")
    return out


REPORTS = ('stat_eval_2000_reboot_v2', 'stat_eval_care_ref_outputs_', 'stat_eval_semantic_', 'stat_eval_weak_area_', 'stat_eval_fresh_')
MADE = (CAND, STAGE_GGUF, _PIPE['loop_report_file'])


def _copy(src: str, dst: str, rel: str) -> None:
    a, b = os.path.join(src, rel), os.path.join(dst, rel)
    if os.path.isdir(a):
        shutil.rmtree(b, ignore_errors=True)
        shutil.copytree(a, b)
    else:
        shutil.copy2(a, b)


def apply_result(work: str, fresh: str, log: str, made: bool, start_sig: dict, sig, best=None, replace: bool = False) -> bool:
    """判定の結果を、取り出し直した保管場所の中身 fresh に写す。戻り値 = 承認待ちに置くか。made = 候補をここで作ったか。
    replace = 承認待ちの別の候補を、この合格で置き換えてよいか（ユーザーがこちらを選んだときだけ、依頼に書く）。
    判定の間に本番が変わっていたら写さない。保管場所の候補が変わっていたときも、判定したのがその候補か、ほかの合格が承認待ちなら写さない。
    ここで作った候補が合格し、承認待ちも無いときは、変わっていても置き換える（保存は学習の札が空いてからなので、置き換えるのは判定まで済んだ候補）。"""
    with open(os.path.join(work, 'stat_eval_2000_reboot_v2.json'), encoding='utf-8') as f:
        rep = json.load(f)
    ok = bool(rep.get('promoted'))
    os.makedirs(os.path.join(fresh, 'logs'), exist_ok=True)
    shutil.copy2(log, os.path.join(fresh, 'logs', time.strftime('%Y%m%d_%H%M', time.gmtime()) + '_gate-cpu.txt'))
    if made and not ok:
        return False  # 作った候補が不合格 → 保管場所の候補と報告はそのまま（記録はログだけ）
    pend = os.path.join(fresh, 'pending_promotion')
    waiting = os.path.isdir(pend) and not replace
    for a in (PROD, CAND):
        if sig(fresh, a) != start_sig[a]:
            if a == PROD or not made or waiting:
                raise SystemExit(f'❌ 判定の間に {a} が変わりました{"（ほかの候補が承認待ちです）" if waiting else ""}。結果は保存しません（やり直してください）')
            print(f'ℹ️ 判定の間に {a} が別の学習の候補に変わっていました。合格したこの候補で置き換えます')
    if replace and ok and os.path.isdir(pend):
        shutil.rmtree(pend)
        print('ℹ️ 承認待ちだった別の候補を、この候補で置き換えます')
    for fn in os.listdir(work):
        if fn.startswith(REPORTS):
            _copy(work, fresh, fn)
    if made:
        for rel in MADE:
            _copy(work, fresh, rel)
    if ok:  # 判定の関数が作業フォルダの本番を書き換えている。保存のときに承認待ち（pending_promotion/）へ回る
        for rel in [PROD, PROD_GGUF] + [f for f in os.listdir(work) if f.startswith('personal_lora_prev_prod_backup_') and not os.path.exists(os.path.join(fresh, f))]:
            _copy(work, fresh, rel)
    if best is not None:
        best(fresh, rep, ok)
    return ok


def save(argv: list) -> int:
    """結果を保管場所に保存する。合格なら承認待ちに置くだけで、本番には反映しない。"""
    import subprocess
    work, log = argv[:2]
    replace = argv[2:] == ['replace']
    run = os.path.join(HERE, '..', 'runner')
    sys.path.insert(0, run)
    import run_stage
    import store
    import reboot_v2_pipeline as P
    with open(os.path.join(HERE, 'gate_cpu_run.json'), encoding='utf-8') as f:
        cfg = json.load(f)
    if not cfg.get('save'):
        print('ℹ️ save が false なので、保管場所には保存しません')
        return 0
    with open(os.path.join(work, 'gate_start_sig.json'), encoding='utf-8') as f:
        start = json.load(f)
    lock = [sys.executable, os.path.join(run, 'colab_lock.py')]
    holder = f"upload-gate-{os.environ.get('GITHUB_RUN_ID', '0')}"
    subprocess.run([*lock, 'wait-free', '120'], check=True)
    subprocess.run([*lock, 'take', holder], check=True)

    def best(fresh, rep, ok):
        rd = run_stage._read_rounds(fresh)
        if ok:  # 次の学習はこの候補から始める（前の「最良」に戻さない）
            shutil.rmtree(os.path.join(fresh, run_stage.BEST_ADAPTER), ignore_errors=True)
            shutil.copytree(os.path.join(fresh, CAND), os.path.join(fresh, run_stage.BEST_ADAPTER))
            rd.update(best={'score': P.gate_round_score(rep), 'round': int(rd.get('rounds', 0)), 'label': '判定に合格した候補'}, no_improve=0, last_is_best=True)
        else:
            run_stage._track_best(fresh, rd, P.gate_round_score(rep), P)
        run_stage._write_rounds(fresh, rd)
    try:
        fresh = '/tmp/fresh_store/work'
        store.pull(fresh)
        ok = apply_result(work, fresh, log, cfg.get('strength') is not None, start, P._adapter_sig, best, replace)
        store.push(fresh, f"gate（CPU）: {'合格' if ok else '見送り'}", pending=ok, drop_prefixes=('pending_promotion/',) if replace and ok else ())
    finally:
        subprocess.run([*lock, 'drop', holder])
    return 0


def summary(argv: list) -> int:
    with open(os.path.join(argv[0], 'stat_eval_2000_reboot_v2.json'), encoding='utf-8') as f:
        print('\n'.join(public_summary(json.load(f))))
    return 0


if __name__ == '__main__':
    sys.exit({f.__name__: f for f in (begin, tpu, tried, make, ask, reuse, tr, spec, judge, comet, final, save, summary, again)}[sys.argv[1]](sys.argv[2:]))
