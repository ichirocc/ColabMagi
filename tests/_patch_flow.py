"""kaggle_patches の 停止→再開→完了済みスキップ を小さなモデル（CPU）で確かめる。test_kaggle_patches.py から別プロセスで呼ぶ。"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
mode, root = sys.argv[1], sys.argv[2]
os.environ['MAGI_RESUME_DIR'] = os.path.join(root, 'resume')
os.environ['MAGI_DEADLINE'] = str(time.time() + (0.0001 if mode == 'pause' else 1e6))
import torch  # noqa: E402
import transformers  # noqa: E402
import kaggle_patches  # noqa: E402

kaggle_patches.apply(None)
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: E402

torch.manual_seed(0)
m = get_peft_model(transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=50, n_positions=16)),
                   LoraConfig(r=2, target_modules=['c_attn'], task_type='CAUSAL_LM'))
g = torch.Generator().manual_seed(1)
data = []
for _ in range(64):
    x = torch.randint(0, 50, (8,), generator=g)
    data.append({'input_ids': x, 'labels': x.clone()})
out = os.path.join(root, 'out')
args = transformers.TrainingArguments(
    output_dir=out, num_train_epochs=2, per_device_train_batch_size=8, eval_strategy='steps', eval_steps=4,
    save_steps=4, save_strategy='steps', save_total_limit=2, load_best_model_at_end=True, metric_for_best_model='eval_loss',
    greater_is_better=False, report_to='none', disable_tqdm=True, use_cpu=True, learning_rate=1e-2)
from transformers import Trainer  # noqa: E402  パイプラインと同じ取り込み方（transformers 5 の遅延読み込みでも差し替わること）

tr = Trainer(model=m, args=args, train_dataset=data, eval_dataset=data[:8])
try:
    tr.train()
    res = 'done'
except kaggle_patches.TimeBudgetExceeded:
    res = 'paused'
s = float(sum(v.float().sum() for v in get_peft_model_state_dict(m).values()))
print('RESULT', res, tr.state.global_step, round(s, 6))
