"""Drive v4 の取り込み: Glossary-50 の採点・ベンチ類似の判定・Phase 4 Annealing（CPU の小さいモデルで採用/見送りと重みの戻し）。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402


def test_glossary50_score():
    items = [{'id': 'g1', 'sl': 'ja', 'tl': 'ne', 'direction': 'ja->ne', 'expected_term': 'Aoba Care'},
             {'id': 'g2', 'sl': 'ja', 'tl': 'vi', 'direction': 'ja->vi', 'expected_term': 'Midori'}]
    out = P._glossary50_score(items, ['... aoba care ...', 'none'], ['x', 'Midori-en'], 0.9)
    assert out['hits'] == 1 and out['pass_rate'] == 0.5 and out['guard_ok'] is False
    assert out['baseline_hits'] == 1 and out['missed'] == ['g2'] and out['by_dir'] == {'ja->ne': '1/1', 'ja->vi': '0/1'}
    assert P._glossary50_score(items, ['Aoba Care', 'MIDORI'], None, 0.9)['guard_ok'] is True


def test_near_dup_any():
    pool = ['話しにくさを感じたときは、早めにスタッフへ教えてくださいね。']
    assert P._near_dup_any('歩きにくさを感じたときは、早めにスタッフへ教えてくださいね。', pool, 0.9)
    assert not P._near_dup_any('今日は良い天気ですね。', pool, 0.9)


def test_glossary50_rows(tmp_path):
    assert P._glossary50_rows(str(tmp_path), {}) == []
    (tmp_path / 'eval_benchmark_glossary_50.jsonl').write_text(json.dumps({'id': 'a', 'sl': 'ja', 'tl': 'ne', 'src': 's', 'ref': 'r', 'expected_term': 'r'}) + '\n')
    assert len(P._glossary50_rows(str(tmp_path), {})) == 1


@pytest.mark.parametrize('max_inc,expect', [(100.0, True), (-100.0, False)])
def test_annealing_adopt_and_restore(tmp_path, max_inc, expect):
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    transformers = pytest.importorskip('transformers')
    from peft import get_peft_model_state_dict
    sys.path.insert(0, os.path.dirname(__file__))
    from test_opsd import _tiny
    model, tok = _tiny()
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'あいう{i}', 'target': f'abc {i}.'} for i in range(8)]
    ann = tmp_path / 'ann.jsonl'
    ann.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows + [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'かきく', 'target': 'xyz.'}]) + '\n')
    tok_fn = P._make_tokenize_fn(tok, 64)
    before = {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}
    import inspect
    ta = set(inspect.signature(transformers.TrainingArguments.__init__).parameters)
    calls = iter([1.0, 1.5])
    info = P._run_phase4_annealing(model, str(ann), {'enabled': True, 'learning_rate': 1e-2, 'max_val_loss_increase': max_inc},
                                   tok_fn, P._make_pad_collator(tok), None, lambda: next(calls), str(tmp_path / 'out'),
                                   2, 1, False, False, 0, ta, leak_keys={('ja', 'ne', 'かきく')})
    assert info['rows'] == 8 and info['skipped_bench'] == 1 and info['adopted'] is expect
    after = get_peft_model_state_dict(model)
    assert all(torch.equal(before[k], after[k]) for k in before) is (not expect)
