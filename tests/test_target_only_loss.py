"""訳文位置だけで lm_head を計算する損失が、通常の損失・勾配と一致すること（CPU・小さい GPT2＋LoRA）。"""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('peft')
transformers = pytest.importorskip('transformers')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import kaggle_patches as KP  # noqa: E402


def _setup(tmp_path):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    m = transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=97, n_positions=64))
    m = get_peft_model(m, LoraConfig(r=4, target_modules=['c_attn'], task_type='CAUSAL_LM'))
    args = transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to='none', per_device_train_batch_size=3)
    m.eval()  # dropout を止めて同じ計算を比べる（勾配は出る）
    tr = transformers.Trainer(model=m, args=args)
    ids = torch.randint(0, 97, (3, 20))
    labels = ids.clone()
    labels[:, :8] = -100           # プロンプト
    labels[1, 15:] = -100          # 詰め物
    labels[2, :12] = -100
    att = torch.ones_like(ids)
    att[1, 15:] = 0
    return tr, m, {'input_ids': ids, 'attention_mask': att, 'labels': labels}


def _grads(m):
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}


@pytest.mark.parametrize('kwargs_mode', [True, False])
def test_same_loss_and_grads(tmp_path, kwargs_mode):
    KP._TL_STATE.update(off=False, said=False)
    tr, m, inp = _setup(tmp_path)
    tr.model_accepts_loss_kwargs = kwargs_mode
    n_items = (inp['labels'][:, 1:] != -100).sum()
    ref = transformers.Trainer.compute_loss(tr, m, dict(inp), num_items_in_batch=n_items)
    ref.backward()
    g_ref = _grads(m)
    m.zero_grad()
    got = KP.target_only_loss(tr, m, dict(inp), n_items)
    assert got is not None
    assert float(got.detach()) == pytest.approx(float(ref.detach()), rel=1e-5, abs=1e-6)
    got.backward()
    g = _grads(m)
    assert g.keys() == g_ref.keys()
    for k in g:
        assert torch.allclose(g[k], g_ref[k], rtol=1e-4, atol=1e-6), k


def test_disabled_by_env(tmp_path):
    KP._TL_STATE.update(off=True, said=False)
    tr, m, inp = _setup(tmp_path)
    assert KP.target_only_loss(tr, m, dict(inp)) is None
    KP._TL_STATE.update(off=False, said=False)
