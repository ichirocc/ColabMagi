"""Kaggle の T4x2 で、翻訳（生成）の後半を 2 枚目の GPU で並行して行う子プロセス。
runner/kaggle_patches.py の _translate_batched_safe の差し替えから起動される。親と同じ関数・同じ設定で訳し、JSON で返す。"""
from __future__ import annotations

import importlib
import json
import os
import pickle
import sys


def main() -> int:
    spec = pickle.load(open(sys.argv[1], 'rb'))
    sys.path.insert(0, spec['pipe_dir'])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import kaggle_patches
    P = importlib.import_module(spec['pipe_mod'])
    kaggle_patches.apply(P)
    if hasattr(P, '_install_plamo_kv_fix'):
        P._install_plamo_kv_fix()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available() and not spec.get('cpu')
    tok = AutoTokenizer.from_pretrained(spec['base'], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(spec['base'], dtype=getattr(torch, spec['dtype']),
                                             device_map=({'': 0} if cuda else 'cpu'), trust_remote_code=True)
    m.config.use_cache = False
    if spec.get('adapter'):
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, spec['adapter'], is_trainable=False)
    for fn in ('activation_checkpointing_disable', 'gradient_checkpointing_disable'):
        if hasattr(m, fn):
            try:
                getattr(m, fn)()
            except Exception:  # noqa: BLE001
                pass
            break
    m.eval()
    preds = P._translate_batched_safe(m, tok, spec['prompts'], spec['stop_ids'], init_bs=spec['init_bs'],
                                      max_new_toks=spec['max_new_toks'], label=spec['label'], log_every=spec.get('log_every', 0))
    with open(spec['out'], 'w', encoding='utf-8') as f:
        json.dump(list(preds), f, ensure_ascii=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
