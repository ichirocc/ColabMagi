"""Kaggle の T4x2 で、Trainer の学習だけを 2 枚の GPU（DDP）で行う子プロセス。

runner/kaggle_patches.py の Trainer.train から torchrun 経由で起動される（親は 1 枚目の GPU だけを見ている）。
親が保存した LoRA・データセット・学習設定を読み、同じ設定で学習し、ベストの重みと学習履歴を書き戻す。
実効バッチは親と同じ（1 枚あたりのバッチ × GPU 枚数 × 勾配累積 を揃えるため、勾配累積を枚数で割る）。
終了コード: 0=完了 / 75=時間上限で一時停止（チェックポイントは再開用の置き場に保存済み）/ その他=失敗（親が 1 枚で学習し直す）
"""
from __future__ import annotations

import inspect
import json
import os
import pickle
import sys


def main() -> int:
    spec = pickle.load(open(sys.argv[1], 'rb'))
    sys.path.insert(0, spec['pipe_dir'])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib
    import torch
    import transformers
    import kaggle_patches
    P = importlib.import_module(spec['pipe_mod'])
    kaggle_patches.apply(P)
    if hasattr(P, '_install_plamo_kv_fix'):
        P._install_plamo_kv_fix()
    from datasets import load_from_disk
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback

    local = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    cuda = torch.cuda.is_available() and not spec.get('cpu')
    if cuda:
        torch.cuda.set_device(local)
    tok = AutoTokenizer.from_pretrained(spec['base'], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(spec['base'], dtype=getattr(torch, spec['dtype']),
                                                device_map=({'': local} if cuda else 'cpu'), trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, spec['adapter'], is_trainable=True)
    if spec.get('dropout') is not None:
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Dropout) and 'lora_dropout' in name:
                m.p = float(spec['dropout'])
    if spec.get('grad_ckpt') and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
    tr_ds = load_from_disk(spec['train'])
    ev_ds = load_from_disk(spec['eval']) if spec.get('eval') else None

    kw = dict(spec['args'])
    kw['gradient_accumulation_steps'] = max(1, int(kw.get('gradient_accumulation_steps') or 1) // world)
    kw['dataloader_num_workers'] = max(0, int(kw.get('dataloader_num_workers') or 0) // world)
    if not kw['dataloader_num_workers']:
        kw.pop('dataloader_persistent_workers', None)
        kw.pop('dataloader_prefetch_factor', None)
    kw['ddp_find_unused_parameters'] = False
    # 評価: 1 プロセスあたりの件数を割り切れるバッチにする（割り切れない最後のバッチがあると、DDP の評価 loss が
    # 1 枚のときとずれる＝ベストの選び方・早期終了が変わる。CPU 2 プロセスで 6.25 vs 6.41 を確認）
    if ev_ds is not None and world > 1:
        n_rank = -(-len(ev_ds) // world)
        b0 = int(kw.get('per_device_eval_batch_size') or 8)
        kw['per_device_eval_batch_size'] = max(d for d in range(1, b0 + 1) if n_rank % d == 0)
    if spec.get('cpu'):
        kw['use_cpu'] = True
        kw['optim'] = 'adamw_torch'
        kw['dataloader_pin_memory'] = False
    for k in ('local_rank', 'deepspeed', 'fsdp', 'fsdp_config', 'n_gpu', 'distributed_state'):
        kw.pop(k, None)
    ta_params = set(inspect.signature(transformers.TrainingArguments.__init__).parameters)
    kw = {k: v for k, v in kw.items() if k in ta_params}
    args = transformers.TrainingArguments(**kw)
    cls = P._make_loraplus_trainer_cls(transformers.Trainer, float(spec.get('lr_ratio') or 1.0))
    cbs = [EarlyStoppingCallback(early_stopping_patience=a, early_stopping_threshold=b) for a, b in spec.get('early_stop') or []]
    trainer = cls(model=model, args=args, train_dataset=tr_ds, eval_dataset=ev_ds,
                  data_collator=P._make_pad_collator(tok), callbacks=cbs)
    if trainer.is_world_process_zero():
        print(f"🚀 [MAGI] {world} 枚の GPU で学習（DDP）: 評価バッチ {args.per_device_eval_batch_size} / 1枚あたり {args.per_device_train_batch_size} × 勾配累積 "
              f"{args.gradient_accumulation_steps} × {world} 枚 = 実効 {args.per_device_train_batch_size * args.gradient_accumulation_steps * world}", flush=True)
    try:
        out = trainer.train()
    except kaggle_patches.TimeBudgetExceeded:
        open(spec['result'] + '.paused', 'w').write('1')  # torchrun は子の終了コードを 1 にまとめるので印で伝える
        return 75
    except torch.cuda.OutOfMemoryError:
        open(spec['result'] + '.oom', 'w').write('1')  # 親がバッチを半分にして 2 枚のままやり直す
        return 76
    if trainer.is_world_process_zero():
        res = spec['result']
        os.makedirs(res, exist_ok=True)
        model.save_pretrained(res)
        trainer.state.save_to_json(os.path.join(res, 'trainer_state.json'))
        with open(os.path.join(res, 'result.json'), 'w') as f:
            json.dump({'training_loss': float(out.training_loss), 'global_step': int(out.global_step),
                       'metrics': {k: float(v) for k, v in (out.metrics or {}).items() if isinstance(v, (int, float))}}, f)
    trainer.accelerator.wait_for_everyone()
    return 0


if __name__ == '__main__':
    sys.exit(main())
