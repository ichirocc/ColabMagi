"""オンポリシー自己蒸留（OPSD）: 上位 k の KL の算術と、小さいモデル（CPU）で 1 周まわること・見送り時に重みが戻ること。"""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('peft')
pytest.importorskip('transformers')
pytest.importorskip('sacrebleu')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402


def test_topk_kl_zero_when_equal_and_positive_otherwise():
    torch.manual_seed(0)
    lg = torch.randn(1, 3, 5)
    lp = torch.log_softmax(lg, -1)
    v, ix = lp.topk(5, -1)
    m = torch.ones(1, 3)
    assert float(P._opsd_topk_kl(lg, ix, v, m)) == pytest.approx(0.0, abs=1e-6)
    assert float(P._opsd_topk_kl(torch.randn(1, 3, 5), ix, v, m)) > 0


def _tiny():
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from peft import LoraConfig, get_peft_model
    chars = sorted(set('abcdefghijklmnopqrstuvwxyz0123456789 .。あいうえおかきくけこ=>\n-'))
    vocab = {'[UNK]': 0, '[PAD]': 1}
    for c in chars:
        vocab[c] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex('.'), behavior='isolated')
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token='[UNK]', pad_token='[PAD]', eos_token='[PAD]')
    tok.add_special_tokens({'additional_special_tokens': ['<|plamo:tag|>', '<|plamo:msg|>', '<|plamo:key|>', '<|plamo:val|>']})
    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=len(tok), n_positions=256))
    return get_peft_model(m, LoraConfig(r=4, target_modules=['c_attn'], task_type='CAUSAL_LM')), tok


@pytest.mark.parametrize('gain,expect', [(-100.0, True), (100.0, False)])
def test_opsd_runs_and_restores(monkeypatch, gain, expect):
    from peft import get_peft_model_state_dict
    model, tok = _tiny()
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'あいう{i}', 'target': f'abc {i}.'} for i in range(12)] + \
           [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'xyz {i}', 'target': f'かきく{i}。'} for i in range(12)]
    # 生徒の訳: 正解の一部を変えた訳（オンポリシーの誤り）
    monkeypatch.setattr(P, '_translate_batched_safe', lambda m, t, prompts, *a, **k: ['abd 1.' if 'ne' in p[-40:] else 'かきけ1。' for p in prompts])
    before = {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}
    cfg = {'enabled': True, 'n_sources': 10, 'top_k': 4, 'batch_size': 2, 'grad_accum': 2, 'learning_rate': 1e-2,
           'nll_weight': 0.5, 'max_val_loss_increase': 1.0, 'val_chrf_items': 6, 'min_chrf_gain': gain}
    final, adopted, info = P._run_phase3_opsd(model, tok, rows, cfg, 200, lambda: 1.0, 1.0, False, False, [1], 4, rows[:6])
    assert info['items'] == 10 and 0.0 <= info['teacher_top1_agree'] <= 1.0
    assert adopted is expect
    after = get_peft_model_state_dict(model)
    same = all(torch.equal(before[k], after[k]) for k in before)
    assert same is (not expect)  # 見送りなら学習前の重みに戻る


def test_opsd_anchor_uses_production_teacher_and_keeps_student(monkeypatch, tmp_path):
    """錨蒸留: 本番アダプターを先生として一時的に読み、計算後は外して生徒（default）だけが学習される。"""
    from peft import get_peft_model_state_dict
    model, tok = _tiny()
    prod, _ = _tiny()
    for n, p in prod.named_parameters():
        if 'lora_' in n:
            p.data.normal_(0, 0.5)
    prod.save_pretrained(str(tmp_path / 'prod'))
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'あいう{i}', 'target': f'abc {i}.'} for i in range(12)]
    gen = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'xyz {i}', 'target': f'かきく{i}。'} for i in range(20)]
    monkeypatch.setattr(P, '_translate_batched_safe', lambda m, t, prompts, *a, **k: ['abd 1.' if 'ne' in p[-40:] else 'かきけ1。' for p in prompts])
    before = {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}
    cfg = {'enabled': True, 'n_sources': 6, 'top_k': 4, 'batch_size': 2, 'grad_accum': 2, 'learning_rate': 1e-2,
           'nll_weight': 0.5, 'max_val_loss_increase': 1.0, 'val_chrf_items': 4, 'min_chrf_gain': -100.0,
           'anchor': {'enabled': True, 'n_sources': 8, 'val_items': 4, 'max_chrf_drop': 100.0}}
    final, adopted, info = P._run_phase3_opsd(model, tok, rows, cfg, 200, lambda: 1.0, 1.0, False, False, [1], 4, rows[:4],
                                              anchor_rows=gen, anchor_adapter=str(tmp_path / 'prod'))
    assert info['anchor_items'] == 8 and info['items'] == 6 and adopted
    assert list(model.peft_config) == ['default']  # 先生の本番アダプターは外れている
    after = get_peft_model_state_dict(model)
    assert set(after) == set(before) and not all(torch.equal(before[k], after[k]) for k in before)
    assert all(p.requires_grad for n, p in model.named_parameters() if 'lora_' in n)


def test_opsd_anchor_rejects_when_general_chrf_drops(monkeypatch, tmp_path):
    model, tok = _tiny()
    model.save_pretrained(str(tmp_path / 'prod'))
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'あいう{i}', 'target': f'abc {i}.'} for i in range(12)]
    gen = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'xyz {i}', 'target': f'かきく{i}。'} for i in range(20)]
    calls = {'n': 0}

    def fake(m, t, prompts, *a, label='', **k):
        calls['n'] += 1
        if label == 'OPSD:一般文':  # 学習前は正解どおり、学習後は崩れる
            return [x['target'] for x in gen[:len(prompts)]] if calls['n'] < 4 else ['zzz'] * len(prompts)
        return ['abd 1.' if 'ne' in p[-40:] else 'かきけ1。' for p in prompts]
    monkeypatch.setattr(P, '_translate_batched_safe', fake)
    cfg = {'enabled': True, 'n_sources': 6, 'top_k': 4, 'batch_size': 2, 'grad_accum': 2, 'learning_rate': 1e-2,
           'nll_weight': 0.5, 'max_val_loss_increase': 1.0, 'val_chrf_items': 4, 'min_chrf_gain': -100.0,
           'anchor': {'enabled': True, 'n_sources': 4, 'val_items': 4}}
    _, adopted, info = P._run_phase3_opsd(model, tok, rows, cfg, 200, lambda: 1.0, 1.0, False, False, [1], 4, rows[:4],
                                          anchor_rows=gen, anchor_adapter=str(tmp_path / 'prod'))
    assert not adopted and '一般文' in info['reason']


def test_opsd_focus_rows_take_half(monkeypatch):
    model, tok = _tiny()
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'あいう{i}', 'target': f'abc {i}.'} for i in range(12)]
    focus = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'xyz {i}', 'target': f'かきく{i}。'} for i in range(12)]
    seen = []

    def fake(m, t, prompts, *a, label='', **k):
        if label == 'OPSD:生徒':
            seen.extend(prompts)
        return ['abd 1.' if 'ne' in p[-40:] else 'かきけ1。' for p in prompts]
    monkeypatch.setattr(P, '_translate_batched_safe', fake)
    cfg = {'enabled': True, 'n_sources': 8, 'top_k': 4, 'batch_size': 2, 'grad_accum': 2, 'learning_rate': 1e-2,
           'nll_weight': 0.5, 'max_val_loss_increase': 1.0, 'val_chrf_items': 4, 'min_chrf_gain': -100.0, 'focus_share': 0.5}
    P._run_phase3_opsd(model, tok, rows, cfg, 200, lambda: 1.0, 1.0, False, False, [1], 4, rows[:4], focus_rows=focus)
    assert sum('xyz' in p for p in seen) == 4 and len(seen) == 8
