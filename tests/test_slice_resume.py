"""学習の最中に Colab が切れても、次の実行が「切れなかったとき」と同じ結果になることを、小さなモデル（CPU）で確かめる。
本物の _run_phase3_cpo / _run_phase3_opsd / _translate_batched_safe を動かす（2026-12-21: 30〜70 分で切れる Colab への対策）。"""
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402
from test_round_resume_flow import CPO, ROWS, _Cut, _make_store  # noqa: E402


def _model(tmp_path):
    torch = pytest.importorskip('torch')
    import transformers
    from peft import PeftModel
    store = tmp_path / 'store'
    if not store.exists():
        _make_store(tmp_path)
    md = str(tmp_path / 'tiny_model')
    tok = transformers.AutoTokenizer.from_pretrained(md)
    torch.manual_seed(1)
    m = PeftModel.from_pretrained(transformers.GPT2LMHeadModel.from_pretrained(md), str(store / 'adapter_reboot_v2'), is_trainable=True)
    with torch.no_grad():  # LoRA の B は 0 始まり。少し動かして「学習が進む」状態にする
        for n, p in m.named_parameters():
            if 'lora_B' in n:
                p.add_(torch.randn_like(p) * 0.05)
    return m, tok


def _sd(model):
    from peft import get_peft_model_state_dict
    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}


def _same(a, b):
    import torch
    return set(a) == set(b) and all(torch.allclose(a[k], b[k], atol=1e-7, rtol=0) for k in a)


def _cut_after(n, ck_dir, keep):
    """n 回目の途中保存を保管場所へ送った直後に切れる。"""
    box = {'n': 0}

    def push(msg):
        box['n'] += 1
        shutil.rmtree(keep, ignore_errors=True)
        shutil.copytree(ck_dir, keep)
        if box['n'] == n:
            raise _Cut(msg)
    return push


CPO_ROWS = [{'src_lang': a, 'tgt_lang': b, 'source': s + str(i), 'chosen': c, 'rejected': r, 'domain': 'x'}
            for i in range(4) for a, b, s, c, r in CPO]
CPO_CFG = {'enabled': True, 'num_train_epochs': 2, 'batch_size': 2, 'grad_accum': 2, 'learning_rate': 5e-3, 'min_pref_acc': 0.0,
           'max_val_loss_increase': 9.0, 'faith_holdout_frac': 0.0}


def _cpo(model, tok, ck=None, tag='', **cfg):
    return P._run_phase3_cpo(model=model, tokenizer=tok, cpo_rows=[dict(r) for r in CPO_ROWS], cpo_cfg={**CPO_CFG, **cfg}, max_seq_len=96,
                             eval_fn=lambda: 0.5, post_p2_loss=0.5, use_bf16=False, has_cuda=False, require_improvement=False,
                             ckpt=ck, ckpt_tag=tag, keep_rows=KEEP_ROWS)


KEEP_ROWS = [{'src_lang': a, 'tgt_lang': b, 'source': s + 'x', 'target': t} for a, b, s, t in ROWS]
KEEP = {'enabled': True, 'rows': 8, 'batch': 2, 'top': 8, 'weight': 1.0}


def test_only_pairs_not_yet_told_apart_are_learned():
    idx, gaps = [3, 5, 8, 9], [0.2, 1.4, -0.5, 1.0]
    assert P._cpo_unlearned(idx, gaps, {}, 1) == idx                                  # 指定が無ければ全部
    assert P._cpo_unlearned(idx, gaps, {'hard_gap': 1.0}, 1) == [3, 8]
    assert P._cpo_unlearned(idx, gaps, {'hard_gap': 1.0, 'easy_share': 1.0}, 1) == idx  # 残りも全部混ぜる


def test_keep_kl_is_zero_at_start_and_pulls_back():
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    ref = torch.randn(1, 5, 50)
    v, ix = torch.log_softmax(ref[0], -1).topk(8, -1)
    assert float(P._cpo_keep_kl(ref, ix, v)) == pytest.approx(0, abs=1e-5)
    now = (ref + torch.randn_like(ref)).requires_grad_(True)
    opt, first = torch.optim.Adam([now], lr=0.05), None
    for _ in range(200):
        loss = P._cpo_keep_kl(now, ix, v)
        first = first or float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert first > 0.1 and float(loss) < 0.01 * first


def test_nothing_to_learn_leaves_weights(tmp_path):
    m, tok = _model(tmp_path)
    w0 = _sd(m)
    assert _cpo(m, tok, hard_gap=-99.0)[2] is False and _same(w0, _sd(m))


@pytest.mark.parametrize('cut_n,cfg', [(1, {}), (3, {}), (6, {}), (3, {'hard_gap': 0.05, 'easy_share': 0.5, 'keep': KEEP})])
def test_cpo_cut_mid_training_resumes_to_same_weights(tmp_path, monkeypatch, cut_n, cfg):
    m, tok = _model(tmp_path)
    w0 = _sd(m)
    ref = _cpo(m, tok, **cfg)
    assert ref[2] is True and not _same(w0, _sd(m))          # 採用され、重みが動いた
    w_ref = _sd(m)

    work, keep = tmp_path / 'work', tmp_path / 'kept'
    monkeypatch.setattr(P._RoundCkpt, 'SLICE_S', 0.0)        # 区切りごとに保存
    m2, tok = _model(tmp_path)
    ck = P._RoundCkpt(str(work), 'fp', True)
    monkeypatch.setattr(P, '_MID_SAVE', _cut_after(cut_n, ck.dir, str(keep)))
    with pytest.raises(_Cut):
        _cpo(m2, tok, ck, 'cpo1', **cfg)

    work2 = tmp_path / 'work2'                               # 新しい Colab: 保管場所にあるものだけで再開
    shutil.copytree(keep, work2 / P.ROUND_CKPT_DIR)
    m3, tok = _model(tmp_path)
    ck3 = P._RoundCkpt(str(work2), 'fp', True)
    monkeypatch.setattr(P, '_MID_SAVE', lambda msg: None)
    st = ck3.load(m3)
    assert st['partial']['tag'] == 'cpo1' and (st['partial']['ep'], st['partial']['next']) != (0, 0)
    out = _cpo(m3, tok, ck3, 'cpo1', **cfg)
    assert out == pytest.approx(ref) and _same(w_ref, _sd(m3))


def test_cpo_partial_of_other_pairs_restarts_from_pre_weights(tmp_path, monkeypatch):
    m, tok = _model(tmp_path)
    w0 = _sd(m)
    work, keep = tmp_path / 'work', tmp_path / 'kept'
    monkeypatch.setattr(P._RoundCkpt, 'SLICE_S', 0.0)
    ck = P._RoundCkpt(str(work), 'fp', True)
    monkeypatch.setattr(P, '_MID_SAVE', _cut_after(2, ck.dir, str(keep)))
    with pytest.raises(_Cut):
        _cpo(m, tok, ck, 'cpo1')
    work2 = tmp_path / 'work2'
    shutil.copytree(keep, work2 / P.ROUND_CKPT_DIR)
    m3, tok = _model(tmp_path)
    ck3 = P._RoundCkpt(str(work2), 'fp', True)
    monkeypatch.setattr(P, '_MID_SAVE', lambda msg: None)
    ck3.load(m3)
    assert not _same(w0, _sd(m3))                            # 読み込んだのは途中の重み
    seen = {}
    monkeypatch.setattr(P, '_cpo_adoption', lambda *a, **k: (seen.setdefault('ok', True), ''))
    P._run_phase3_cpo(model=m3, tokenizer=tok, cpo_rows=[dict(r) for r in CPO_ROWS[:8]], cpo_cfg=dict(CPO_CFG, num_train_epochs=0),
                      max_seq_len=96, eval_fn=lambda: 0.5, post_p2_loss=0.5, use_bf16=False, has_cuda=False, ckpt=ck3, ckpt_tag='cpo1')
    assert _same(w0, _sd(m3))                                # ペアが違う → 学習前の重みへ戻してやり直し（0 周なので動かない）


def test_translation_memo_skips_done_items_after_cut(tmp_path, monkeypatch):
    m, tok = _model(tmp_path)
    m.eval()
    prompts = [P._build_pfml3_prefix({'src_lang': a, 'tgt_lang': b, 'source': s, 'glossary': []}) for a, b, s, _t in ROWS] * 2
    prompts = [p + str(i % 7) for i, p in enumerate(prompts)]
    stop = [tok.eos_token_id]
    ref = list(P._translate_batched_safe(m, tok, prompts, stop, init_bs=4, max_new_toks=6))

    work = tmp_path / 'work'
    calls, cut = [], [True]
    real = P._translate_batched_safe_impl

    def impl(cur_model, tokenizer, ps, *a, **k):
        calls.append(len(ps))
        if cut[0] and len(calls) == 3:
            raise _Cut('3 つ目の小分けで切断')
        return real(cur_model, tokenizer, ps, *a, **k)
    monkeypatch.setattr(P, '_translate_batched_safe_impl', impl)
    pushed = []
    monkeypatch.setattr(P, '_TR_MEMO', P._TrMemo(str(work), interval_s=0.0, chunk=8, push=pushed.append))
    with pytest.raises(_Cut):
        P._translate_batched_safe(m, tok, prompts, stop, init_bs=4, max_new_toks=6)
    assert calls == [8, 8, 8] and len(pushed) == 2 and tok.padding_side == 'right'

    calls.clear()
    cut[0] = False
    monkeypatch.setattr(P, '_TR_MEMO', P._TrMemo(str(work), interval_s=0.0, chunk=8, push=pushed.append))   # 新しい Colab
    out = P._translate_batched_safe(m, tok, prompts, stop, init_bs=4, max_new_toks=6)
    assert sum(calls) == len(prompts) - 16 and out == ref    # 訳し終えた 16 件は訳し直さない・結果は同じ

    import torch
    with torch.no_grad():                                    # 重みが変われば、古い控えは使わない
        for n, p in m.named_parameters():
            if 'lora_B' in n:
                p.add_(0.3)
    calls.clear()
    P._translate_batched_safe(m, tok, prompts, stop, init_bs=4, max_new_toks=6)
    assert sum(calls) == len(prompts)


OPSD_CFG = {'enabled': True, 'n_sources': 8, 'num_train_epochs': 1, 'batch_size': 2, 'grad_accum': 1, 'learning_rate': 5e-3,
            'max_new_tokens': 6, 'val_chrf_items': 4, 'min_chrf_gain': -1000.0, 'max_val_loss_increase': 9.0, 'top_k': 4}


def _opsd(model, tok, ck=None):
    rows = [{'src_lang': a, 'tgt_lang': b, 'source': s, 'target': t} for a, b, s, t in ROWS]
    return P._run_phase3_opsd(model, tok, rows[:8], OPSD_CFG, 158, lambda: 0.5, 0.5, False, False, [tok.eos_token_id], 4, rows[8:], ckpt=ck)


@pytest.mark.parametrize('cut_n', [1, 3])
def test_opsd_cut_resumes_without_redoing_teacher_and_matches(tmp_path, monkeypatch, cut_n):
    m, tok = _model(tmp_path)
    w0 = _sd(m)
    f_ref, ok_ref, info_ref = _opsd(m, tok)
    if info_ref.get('status') == 'skipped':
        pytest.skip('小さなモデルが空の訳しか出さない')
    w_ref = _sd(m)

    work, keep = tmp_path / 'work', tmp_path / 'kept'
    monkeypatch.setattr(P._RoundCkpt, 'SLICE_S', 0.0)
    m2, tok = _model(tmp_path)
    ck = P._RoundCkpt(str(work), 'fp', True)
    monkeypatch.setattr(P, '_MID_SAVE', _cut_after(cut_n, ck.dir, str(keep)))
    with pytest.raises(_Cut):
        _opsd(m2, tok, ck)

    work2 = tmp_path / 'work2'
    shutil.copytree(keep, work2 / P.ROUND_CKPT_DIR)
    m3, tok = _model(tmp_path)
    ck3 = P._RoundCkpt(str(work2), 'fp', True)
    monkeypatch.setattr(P, '_MID_SAVE', lambda msg: None)
    assert ck3.load(m3)['partial']['tag'] == 'opsd'
    gen_calls = []
    real = P._translate_batched_safe

    def spy(*a, **k):
        gen_calls.append(k.get('label'))
        return real(*a, **k)
    monkeypatch.setattr(P, '_translate_batched_safe', spy)
    f3, ok3, info3 = _opsd(m3, tok, ck3)
    assert 'OPSD:生徒' not in gen_calls                         # 生徒の訳・先生の計算は作り直さない
    assert (ok3, info3['status'], info3['val_chrf'], info3.get('items')) == (ok_ref, info_ref['status'], info_ref['val_chrf'], info_ref.get('items'))
    assert _same(w_ref, _sd(m3)) and (ok_ref is False or not _same(w0, w_ref))
