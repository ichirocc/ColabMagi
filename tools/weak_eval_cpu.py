"""弱点評価（本番の弱い分野）を CPU だけで測る。GPU の学習と並行して、本番（または指定のアダプター）の点を先に知るためのもの。
  python tools/weak_eval_cpu.py <作業フォルダ> [アダプター名]
作業フォルダには eval_benchmark_field_regression_weak.jsonl・reboot_v2_rules.json・アダプターのフォルダを置く。
公開の実行ログに出るので、問題文と訳は表示しない（分野別の点と、落ちた問題の番号だけ）。判定と同じ前処理・同じ採点を使う。
CPU は fp32、判定は GPU の bf16 なので、数問ずれることがある。"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline'))


def main() -> int:
    work = sys.argv[1]
    adp = sys.argv[2] if len(sys.argv) > 2 else 'adapter_production_current'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import reboot_v2_pipeline as P
    cfg = P._load_rules_cfg(work)
    pipe = cfg['pipeline']
    items = P._weak_area_rows(work, pipe)
    if not items:
        print('弱点評価のファイルがありません')
        return 2
    gate = ((cfg.get('stat_eval') or {}).get('blind_promotion_gate') or {})
    ps = P._app_preprocess_fn(gate)
    prompts = [P._build_pfml3_prefix({'source': ps(x['sl'], x['src']), 'tgt_lang': x['tl'], 'glossary': x['glossary']},
                                     drop_glossary=not x['glossary']) for x in items]
    model_id = pipe['model_id']
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tag = tok.convert_tokens_to_ids('<|plamo:tag|>')
    stop = list({t for t in [tok.eos_token_id, tag] if t is not None and t >= 0})
    torch.set_num_threads(os.cpu_count() or 2)
    t0 = time.time()
    bm = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, dtype=torch.float32, device_map='cpu')
    md = PeftModel.from_pretrained(bm, os.path.join(work, adp))
    md.eval()
    preds = list(P._translate_batched_safe(md, tok, prompts, stop, init_bs=8, max_new_toks=128, label=f'WeakAreaCPU:{adp}'))
    s = P._field_reg_score(items, preds, None, 0.0, False, False)
    print(f"🧗 [弱点評価 {s['n']} 問・CPU] {adp}: {s['hits']}/{s['n']} ({s['pass_rate'] * 100:.1f}%) | 分野別 {s['by_category']} | 方向別 {s['by_dir']} | {time.time() - t0:.0f} 秒")
    print('落ちた問題の番号: ' + ' '.join(str(f['id']) for f in s['failures']))
    out = {k: v for k, v in s.items() if k != 'failures'}
    out['failed_ids'] = [f['id'] for f in s['failures']]
    with open(os.path.join(work, f'weak_area_cpu_{adp}.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
