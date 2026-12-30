"""強化ラウンド（cpo ステージ）の途中保存と再開・Claude 作成ペアの読込・「作った訳」の割合上限。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402


def _tiny():
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    transformers = pytest.importorskip('transformers')
    from peft import LoraConfig, get_peft_model
    cfg = transformers.GPT2Config(vocab_size=64, n_positions=32, n_embd=16, n_layer=1, n_head=2)
    torch.manual_seed(0)
    return get_peft_model(transformers.GPT2LMHeadModel(cfg), LoraConfig(r=4, target_modules=['c_attn'], task_type='CAUSAL_LM'))


def _fp(work, rnd=1, extra=None):
    return P._RoundCkpt.fingerprint(str(work), ['a.jsonl', 'none.jsonl'], dict({'cpo': {'lr': 1}}, **(extra or {})), rnd)


def test_round_ckpt_saves_and_resumes_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from peft import get_peft_model_state_dict
    (tmp_path / 'a.jsonl').write_text('x\n', encoding='utf-8')
    sent = []
    monkeypatch.setattr(P, '_MID_SAVE', lambda msg: sent.append(msg))
    m1 = _tiny()
    with torch.no_grad():
        for n, p in m1.named_parameters():
            if 'lora_' in n:
                p.add_(0.5)   # 「CPO 1 回目で学習した重み」の代わり
    ck = P._RoundCkpt(str(tmp_path), _fp(tmp_path), enabled=True)
    assert ck.load(m1) == {}                                             # まだ途中保存は無い
    assert ck.save(m1, ['cpo1'], cpo_passes=1, cpo_loss=0.71, cpo_pref_acc=0.88, p2_ref_loss=0.70)
    assert sent and 'cpo1' in sent[0]                                    # 保管場所へ送っている
    m2 = _tiny()                                                         # 次の実行（最初の重みで始まる）
    before = {k: v.clone() for k, v in get_peft_model_state_dict(m2).items()}
    st = P._RoundCkpt(str(tmp_path), _fp(tmp_path), enabled=True).load(m2)
    assert st['done'] == ['cpo1'] and st['cpo_passes'] == 1 and st['p2_ref_loss'] == 0.70
    want, got = get_peft_model_state_dict(m1), get_peft_model_state_dict(m2)
    assert all(torch.equal(want[k], got[k]) for k in want)               # 重みは途中保存のものになっている
    assert any(not torch.equal(before[k], got[k]) for k in got)
    # 別のラウンド・別のデータ・別の設定の途中保存は使わない
    m3 = _tiny()
    assert P._RoundCkpt(str(tmp_path), _fp(tmp_path, rnd=2), enabled=True).load(m3) == {}
    assert P._RoundCkpt(str(tmp_path), _fp(tmp_path, extra={'opsd': 1}), enabled=True).load(m3) == {}
    (tmp_path / 'a.jsonl').write_text('y\n', encoding='utf-8')
    assert P._RoundCkpt(str(tmp_path), _fp(tmp_path), enabled=True).load(m3) == {}
    ck.clear()
    assert not os.path.isdir(tmp_path / P.ROUND_CKPT_DIR)


def test_round_ckpt_never_breaks_training(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    m = _tiny()
    ck = P._RoundCkpt(str(tmp_path), 'fp', enabled=True)
    monkeypatch.setattr(P, '_MID_SAVE', None)
    assert ck.save(m, ['cpo']) is False and not os.path.isdir(tmp_path / P.ROUND_CKPT_DIR)   # 送り先が無ければ何もしない（Kaggle 内）

    def boom(msg):
        raise RuntimeError('network')
    monkeypatch.setattr(P, '_MID_SAVE', boom)
    assert ck.save(m, ['cpo']) is False                                  # 送信に失敗しても例外にしない
    os.makedirs(tmp_path / P.ROUND_CKPT_DIR, exist_ok=True)
    (tmp_path / P.ROUND_CKPT_DIR / 'state.json').write_text('{broken', encoding='utf-8')
    (tmp_path / P.ROUND_CKPT_DIR / 'weights.safetensors').write_bytes(b'xx')
    assert P._RoundCkpt(str(tmp_path), 'fp', enabled=True).load(m) == {}  # 壊れた途中保存は使わない
    assert P._RoundCkpt(str(tmp_path), 'fp', enabled=False).load(m) == {}


def _write_bench(work):
    json.dump({'items': [{'sl': 'ja', 'tl': 'ne', 'src': '評価の文です。'}]}, open(work / 'eval_benchmark_2000.json', 'w'), ensure_ascii=False)
    json.dump({'std_tests': [], 'unseen_tests': []}, open(work / 'eval_benchmark_159.json', 'w'))


def test_cpo_loader_reads_claude_pairs_and_keeps_origin(tmp_path, capsys):
    _write_bench(tmp_path)
    pipe = {'cpo_pairs_file': 'reboot_v2_cpo_pairs.jsonl', 'stat_eval_benchmark_file': 'eval_benchmark_2000.json',
            'eval_benchmark_file': 'eval_benchmark_159.json'}
    def w(fn, rows):
        with open(tmp_path / fn, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    base = {'src_lang': 'ja', 'tgt_lang': 'ne', 'chosen': 'ठीक', 'rejected': 'गलत'}
    w('reboot_v2_cpo_pairs.jsonl', [dict(base, source='人手の文1。'), dict(base, source='人手の文2。')])
    w(P.DISTILL_CPO_FILE, [dict(base, source='自己蒸留の文。', origin='self_distill', bt_chrf=55.5)])
    w(P.CLAUDE_CPO_FILE, [dict(base, source='Claude が訳を書いた文。', origin='claude_authored'),
                          dict(base, source='正解は人手の訳の文。', origin='claude_judged'),
                          dict(base, source='評価の文です。', origin='claude_authored')])       # 評価と同じ原文 → 除外される
    rows, info = P._load_cpo_pairs(str(tmp_path), pipe)
    assert info['used'] == 5 and info['leak_excluded'] == 1 and info['claude_file'] == P.CLAUDE_CPO_FILE
    assert info['origins'] == {'self_distill': 1, 'claude_authored': 1, 'claude_judged': 1}
    syn = [r['source'] for r in rows if P._is_synthetic_chosen(r)]
    assert sorted(syn) == sorted(['自己蒸留の文。', 'Claude が訳を書いた文。'])          # 上限の対象 = 正解側が作った訳のペアだけ
    assert next(r for r in rows if r.get('origin') == 'self_distill')['bt_chrf'] == 55.5
    assert all('origin' not in r for r in rows if r['source'].startswith('人手'))


def test_store_and_runner_handle_round_ckpt(tmp_path, monkeypatch):
    import run_stage as R
    import store as S
    assert S._match('round_ckpt/weights.safetensors', S.PULL_PATTERNS) and S._match('round_ckpt/state.json', S.PUSH_PATTERNS)
    assert R.ROUND_CKPT_PREFIX.rstrip('/') == P.ROUND_CKPT_DIR
    # 「残り」の印は、ステージが終わった保存のときだけ書く（途中保存と一緒に保管場所へ入れない）
    pushed = []
    monkeypatch.setattr(S, 'push', lambda work, msg, **k: pushed.append((msg, os.path.isfile(os.path.join(work, 'magi_flags', 'colab_chain.json')), k)))
    monkeypatch.setenv('MAGI_CHAIN_MARK', '{"requested": "cpo,loop,gate", "rest": ["loop", "gate"]}')
    S.push(str(tmp_path), '途中保存')
    R._push_done(str(tmp_path), 'cpo: 終了', drop_prefixes=(R.ROUND_CKPT_PREFIX,))
    assert pushed[0][1] is False and pushed[1][1] is True and pushed[1][2] == {'drop_prefixes': ('round_ckpt/',)}
