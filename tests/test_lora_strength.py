"""追加学習を効かせる強さの調整（pipeline/lora_strength.py）を確かめる。"""
import collections
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))
import lora_strength as LS  # noqa: E402
import reboot_v2_pipeline as P  # noqa: E402

SC = {**LS.DEFAULTS, 'grid': [1.0, 0.8, 0.5]}


def _table(gen, app, care):
    return {s: {'general': {'ja->ne': g, 'ne->ja': g}, 'app': {'ja->ne': a}, 'care': {'ne->ja': c}} for s, g, a, c in zip((1.0, 0.8, 0.5), gen, app, care)}


def test_choose_prefers_gain_without_losing_care():
    best, d = LS.choose(_table((30, 32, 34), (40, 40, 39), (50, 49.8, 47)), SC)
    assert best == 0.8 and d[0.5]['ok'] is False and d[0.8]['score'] == 0.6  # 0.5 倍は一般文がいちばん良くても介護文が下がりすぎ


def test_choose_keeps_trained_strength_when_gain_is_small():
    assert LS.choose(_table((30, 30.2, 30.1), (40, 40, 40), (50, 50, 50)), SC)[0] == 1.0
    assert LS.choose(_table((30, 29, 28), (40, 39, 38), (50, 49, 48)), SC)[0] == 1.0


def test_bake_scales_only_lora_b(tmp_path):
    torch = pytest.importorskip('torch')
    from safetensors.torch import load_file, save_file
    sd = {'base.q_proj.lora_A.weight': torch.ones(2, 3), 'base.q_proj.lora_B.weight': torch.full((3, 2), 2.0)}
    p = str(tmp_path / 'adapter_model.safetensors')
    save_file(sd, p)
    LS.bake(str(tmp_path), 0.75)
    out = load_file(p)
    assert torch.equal(out['base.q_proj.lora_A.weight'], sd['base.q_proj.lora_A.weight'])
    assert torch.allclose(out['base.q_proj.lora_B.weight'], torch.full((3, 2), 1.5)) and sorted(os.listdir(tmp_path)) == ['adapter_model.safetensors']


def _adapter(d, sd, **cfg):
    from safetensors.torch import save_file
    os.makedirs(d)
    save_file(sd, os.path.join(d, 'adapter_model.safetensors'))
    with open(os.path.join(d, 'adapter_config.json'), 'w') as f:
        json.dump({'r': 4, 'lora_alpha': 8, **cfg}, f)
    return str(d)


def test_mix_adds_what_the_two_adapters_add(tmp_path):
    torch = pytest.importorskip('torch')
    from safetensors.torch import load_file
    g = torch.Generator().manual_seed(0)
    a, b = 'm.0.q_proj.lora_A.weight', 'm.0.q_proj.lora_B.weight'
    # どちらも同じ 2 次元の中で動く → 足しても大きさ 4 に収まるので、混ぜた結果は割合どおりの和そのもの
    base_a, base_b = torch.randn(2, 10, generator=g), torch.randn(12, 2, generator=g)
    sd = [{a: torch.randn(4, 2, generator=g) @ base_a, b: base_b @ torch.randn(2, 4, generator=g)} for _ in range(2)]
    x, y = _adapter(tmp_path / 'x', sd[0]), _adapter(tmp_path / 'y', sd[1])
    kept = LS.mix(x, y, 0.25)
    out = load_file(os.path.join(x, 'adapter_model.safetensors'))
    want = 0.75 * sd[0][b] @ sd[0][a] + 0.25 * sd[1][b] @ sd[1][a]
    assert abs(kept - 1) < 1e-9 and out[a].shape == (4, 10) and out[b].shape == (12, 4) and out[a].dtype == torch.float32
    assert torch.allclose(out[b] @ out[a], want, atol=1e-5)
    assert sorted(os.listdir(x)) == ['adapter_config.json', 'adapter_model.safetensors']


def test_mix_reports_what_did_not_fit_and_refuses_other_shapes(tmp_path):
    torch = pytest.importorskip('torch')
    from safetensors.torch import load_file
    g = torch.Generator().manual_seed(1)
    a, b = 'm.0.q_proj.lora_A.weight', 'm.0.q_proj.lora_B.weight'
    sd = [{a: torch.randn(4, 10, generator=g), b: torch.randn(12, 4, generator=g)} for _ in range(2)]
    x, y = _adapter(tmp_path / 'x', sd[0]), _adapter(tmp_path / 'y', sd[1])
    want = (0.5 * sd[0][b] @ sd[0][a] + 0.5 * sd[1][b] @ sd[1][a]).double()
    kept = LS.mix(x, y, 0.5)
    out = load_file(os.path.join(x, 'adapter_model.safetensors'))
    lost = float(((want - out[b].double() @ out[a].double()) ** 2).sum() / (want ** 2).sum())
    assert 0.5 < kept < 1 and abs(1 - kept - lost) < 1e-5
    with pytest.raises(ValueError):
        LS.mix(x, _adapter(tmp_path / 'z', sd[1], lora_alpha=16), 0.5)
    odd = {**sd[1], 'm.0.lora_magnitude_vector': torch.ones(3)}
    with pytest.raises(ValueError):
        LS.mix(_adapter(tmp_path / 'p', odd), _adapter(tmp_path / 'q', odd), 0.5)


def test_dev_items_skip_questions_seen_in_training(tmp_path):
    def w(name, rows):
        os.makedirs(os.path.dirname(tmp_path / name), exist_ok=True)
        with open(tmp_path / name, 'w', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    row = lambda s, t, a='ne', b='ja': {'src_lang': a, 'tgt_lang': b, 'source': s, 'target': t}
    w('build/p1.jsonl', [row('訳 1', '原文 1', 'ja', 'ne')])  # 逆方向で学習データにある
    w('build/val.jsonl', [row(f'原文 {i}', f'訳 {i}') for i in range(20)] + [row('少ない', '方向', 'vi', 'ja')])
    w('eval_benchmark_fresh_judge.jsonl', [{'id': 'f', 'set': 'val', 'sl': 'ne', 'tl': 'ja', 'src': '原文 2', 'ref': None}])
    w('human_phrases_dev_ja_ne.jsonl', [row('こんにちは', 'नमस्ते', 'ja', 'ne')])
    its = LS.dev_items(P, str(tmp_path), str(tmp_path / 'out'), {'train_phase1_jsonl': 'p1.jsonl', 'val_jsonl_name': 'val.jsonl'}, SC)
    care = [x['src'] for x in its if x['set'] == 'care']
    assert len(care) == 18 and not {'原文 1', '原文 2', '少ない'} & set(care)
    assert [x['src'] for x in its if x['set'] == 'app'] == ['こんにちは']
    # 新しく書いた介護の文は、どの方向にも同じ数だけ入る。原文も正解も、その言語の文字で書いてある
    new = [x for x in LS.dev_items(P, str(tmp_path), str(tmp_path / 'out'), {}, {**LS.DEFAULTS, **SC}) if x['set'] == 'care_new']
    dirs = collections.Counter((x['sl'], x['tl']) for x in new)
    assert set(dirs) == {('ja', 'ne'), ('ne', 'ja'), ('ja', 'vi'), ('vi', 'ja')} and set(dirs.values()) == {117}
    script = {'ja': '[ぁ-ん]', 'ne': '[\u0900-\u097f]', 'vi': '^[^ぁ-ん一-龥\u0900-\u097f]*[a-zà-ỹ][^ぁ-ん一-龥\u0900-\u097f]*$'}
    assert all(re.search(script[x[a]], x[b]) for x in new for a, b in (('sl', 'src'), ('tl', 'ref')))


def test_rules_turn_the_step_on_and_loop_uses_it():
    rules = json.load(open(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    sc = rules['training']['lora_strength']
    own = {'in_rounds', 'round_start'}  # 強化ラウンドの決まり（読むのは run_stage.py と改善ループ）
    assert sc['enabled'] and 1.0 in sc['grid'] and set(sc['max_drop']) == {'app', 'care'}
    assert {k for k in sc if not k.startswith('_')} - own <= set(LS.DEFAULTS)
    assert sc['in_rounds'] is False and 0.5 <= sc['round_start']['strength'] <= 1.0
    assert re.fullmatch(r'[0-9a-f]{16}', sc['round_start']['production_sig'])
    src = open(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_pipeline.py'), encoding='utf-8').read()
    loop = src[src.index('def run_smart_loop_and_triage('):src.index('def _single_digit_words_ok(')]
    assert loop.index("import_module('lora_strength').calibrate(") < loop.index('shutil.copytree(BEST_ADAPTER_DIR, ADAPTER_DIR)') < loop.index('convert_lora_to_gguf.py')


def test_calibrate_bakes_best_strength(tmp_path, monkeypatch):
    """偽の翻訳器で一周: 強さ 0.8 のときだけ正解を返す → 0.8 倍が焼き込まれる。"""
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    from safetensors.torch import load_file, save_file
    save_file({'m.lora_B.weight': torch.ones(2, 2)}, str(tmp_path / 'adapter_model.safetensors'))
    items = [{'set': s, 'sl': 'ja', 'tl': 'ne', 'src': f'{s}{i}', 'ref': f'正解の訳その {i} 番'} for s in ('general', 'app') for i in range(4)]
    monkeypatch.setattr(LS, 'dev_items', lambda *a: items)
    state = {'m.lora_B.weight': torch.ones(2, 2)}
    import types
    peft = types.SimpleNamespace(get_peft_model_state_dict=lambda m: dict(state), set_peft_model_state_dict=lambda m, sd: state.update(sd))
    monkeypatch.setitem(sys.modules, 'peft', peft)

    def fake(model, tok, prompts, stop, **k):
        good = abs(float(state['m.lora_B.weight'][0, 0]) - 0.8) < 1e-6
        return [x['ref'] if good else 'ちがう' for x in items]
    monkeypatch.setattr(P, '_translate_batched_safe', fake)
    info = LS.calibrate(P, None, None, [0], str(tmp_path), str(tmp_path), str(tmp_path), {'pipeline': {}, 'training': {'lora_strength': {'grid': [1.0, 0.8, 0.5]}}})
    assert info['strength'] == 0.8 and info['status'] == 'ok' and torch.allclose(state['m.lora_B.weight'], torch.ones(2, 2))
    assert torch.allclose(load_file(str(tmp_path / 'adapter_model.safetensors'))['m.lora_B.weight'], torch.full((2, 2), 0.8))
