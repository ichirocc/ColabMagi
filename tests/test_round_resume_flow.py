"""cpo ステージ（強化ラウンド）の「途中保存 → 切断 → 続きから再開」を、小さなモデル（CPU）で通しで確かめる。

本物の run_stage._run_one('cpo') と train_reboot_v1(cpo_only=True) を動かす。置き換えるのは重い処理だけ
（CPO の学習・自己蒸留・仕上げ・オンポリシーの誤訳づくり）と保管場所（フォルダーの写しで代用）。
見るのは流れ: どこから再開するか・何を飛ばすか・最後に何が残るか。
2026-12-21: Colab が cpo ステージの途中（自己蒸留の最中）で切れ、CPO 2 回ぶんの学習が保存前に消えたための対策。"""
import argparse
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402
import run_stage  # noqa: E402

TAGS = ['<|plamo:tag|>', '<|plamo:msg|>', '<|plamo:key|>', '<|plamo:val|>']
ROWS = [
    ('ja', 'ne', '水を飲みますか。', 'पानी पिउनुहुन्छ?'), ('ja', 'ne', '薬は朝に1錠です。', 'औषधि बिहान 1 चक्की हो।'),
    ('ja', 'ne', '立たないでください。', 'कृपया नउठ्नुहोस्।'), ('ja', 'ne', '体温は36度です。', 'शरीरको तापक्रम 36 डिग्री छ।'),
    ('ne', 'ja', 'मलाई टाउको दुख्छ।', '頭が痛いです。'), ('ne', 'ja', 'म 3 बजे आउँछु।', '3時に来ます。'),
    ('ja', 'vi', 'ゆっくり歩きましょう。', 'Chúng ta đi chậm nhé.'), ('ja', 'vi', '食事は12時です。', 'Bữa ăn lúc 12 giờ.'),
    ('vi', 'ja', 'Tôi bị đau lưng.', '腰が痛いです。'), ('vi', 'ja', 'Xin đừng đứng dậy.', '立ち上がらないでください。'),
    ('ja', 'ne', '今日はお風呂の日です。', 'आज नुहाउने दिन हो।'), ('ja', 'ne', 'ベッドから起きましょう。', 'ओछ्यानबाट उठौं।'),
]
CPO = [
    ('ja', 'ne', '走らないでください。', 'कृपया नदौडनुहोस्।', 'कृपया दौडनुहोस्।'),
    ('ja', 'ne', '薬は2錠です。', 'औषधि 2 चक्की हो।', 'औषधि 3 चक्की हो।'),
    ('ne', 'ja', 'म 5 बजे आउँछु।', '5時に来ます。', '6時に来ます。'),
    ('vi', 'ja', 'Xin đừng ăn.', '食べないでください。', '食べてください。'),
]


class _Cut(BaseException):
    """Colab が切れたことの代わり。RuntimeError ではないので、学習側の例外処理には捕まらない。"""


def _jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def _make_store(tmp_path):
    """保管場所（magi-store）の代わりのフォルダーを作る: 小さなモデル・設定・学習データ・いまの候補アダプター。"""
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    pytest.importorskip('datasets')
    transformers = pytest.importorskip('transformers')
    pytest.importorskip('tokenizers')
    from peft import LoraConfig, get_peft_model
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    store_dir, model_dir = tmp_path / 'store', tmp_path / 'tiny_model'
    os.makedirs(store_dir / 'build')
    texts = ''.join(''.join(r[2:]) for r in ROWS + CPO) + 'abcdefghijklmnopqrstuvwxyz0123456789 =>\n:-,.?!'
    vocab = {t: i for i, t in enumerate(['<pad>', '<unk>', '</s>'] + TAGS + sorted(set(texts)))}
    tk = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r'[\s\S]'), behavior='isolated')
    tk.add_special_tokens(TAGS + ['<pad>', '<unk>', '</s>'])
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token='<unk>', pad_token='<pad>', eos_token='</s>')
    assert tok('<|plamo:tag|>水', add_special_tokens=False).input_ids == [vocab['<|plamo:tag|>'], vocab['水']]
    tok.save_pretrained(model_dir)
    torch.manual_seed(0)
    base = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=len(vocab), n_positions=160, n_embd=16, n_layer=1, n_head=2, eos_token_id=vocab['</s>'], pad_token_id=0))
    base.save_pretrained(model_dir)
    get_peft_model(base, LoraConfig(r=4, target_modules=['c_attn'], task_type='CAUSAL_LM')).save_pretrained(store_dir / 'adapter_reboot_v2')

    rules = json.load(open(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
    rules['pipeline']['model_id'] = str(model_dir)
    rules['training']['max_seq_len'] = 96
    rules['distill']['rounds']['first_round_from_production'] = False
    rules['training']['phase3_cpo']['max_cpo_rounds'] = 2      # ここは「切れても続きから」の確認。回数と自己蒸留の有無は固定する
    rules['training']['phase3_opsd']['enabled'] = True
    json.dump(rules, open(store_dir / 'reboot_v2_rules.json', 'w', encoding='utf-8'), ensure_ascii=False)
    rows = [{'src_lang': a, 'tgt_lang': b, 'source': s, 'target': t} for a, b, s, t in ROWS]
    pipe = rules['pipeline']
    _jsonl(store_dir / 'build' / pipe['train_phase1_jsonl'], rows)
    _jsonl(store_dir / 'build' / pipe['train_phase2_jsonl'], rows[:8])
    _jsonl(store_dir / 'build' / pipe['val_jsonl_name'], rows[8:])
    _jsonl(store_dir / pipe['cpo_pairs_file'],
           [{'src_lang': a, 'tgt_lang': b, 'source': s, 'chosen': c, 'rejected': r} for a, b, s, c, r in CPO])
    _jsonl(store_dir / pipe['annealing_file'], rows[:4])
    json.dump({'items': [{'sl': 'ja', 'tl': 'ne', 'src': '評価の文です。'}]}, open(store_dir / pipe['stat_eval_benchmark_file'], 'w'), ensure_ascii=False)
    json.dump({'std_tests': [], 'unseen_tests': []}, open(store_dir / pipe['eval_benchmark_file'], 'w'))
    json.dump({'rounds': 1, 'history': [{'round': 1}], 'last_is_best': True}, open(store_dir / 'distill_rounds.json', 'w'))
    return store_dir


def _lora_sum(model) -> float:
    from peft import get_peft_model_state_dict
    return round(float(sum(v.double().sum() for v in get_peft_model_state_dict(model).values())), 4)


def _bump(model, d=0.1):
    """「学習で重みが変わった」ことの代わり: LoRA の全要素に d を足す。"""
    import torch
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_' in n:
                p.add_(d)


class _World:
    """1 回の実行 = 新しい Colab。保管場所から取り出し、cpo ステージを動かし、保存は保管場所へ写す。"""

    def __init__(self, tmp_path, monkeypatch, store_dir):
        self.tmp, self.mp, self.store, self.n = tmp_path, monkeypatch, store_dir, 0
        self.pushes, self.calls, self.seen = [], [], {}
        self.cut_at, self.cpo_adopt = None, (True, True)
        monkeypatch.setenv('MAGI_CHAIN_MARK', json.dumps({'rest': ['loop', 'gate']}))
        monkeypatch.setattr(run_stage.store, 'push', self._push)
        monkeypatch.setattr(P, '_build_on_policy_cpo_rows', self._on_policy_rejected)
        monkeypatch.setattr(P, '_build_onpolicy_cpo_pairs', self._onpolicy_pairs)
        monkeypatch.setattr(P, '_build_repetition_onpolicy_pairs', self._rep_pairs)
        monkeypatch.setattr(P, '_run_phase3_cpo', self._cpo)
        monkeypatch.setattr(P, '_run_phase3_opsd', self._opsd)
        monkeypatch.setattr(P, '_run_phase4_annealing', self._ann)

    # --- 保管場所の代わり ---
    def _push(self, work, message, allow_promote=False, pending=False, drop_prefixes=(), **kw):
        for root, _d, files in os.walk(work):
            for fn in files:
                src = os.path.join(root, fn)
                rel = os.path.relpath(src, work)
                os.makedirs(os.path.dirname(os.path.join(self.store, rel)) or str(self.store), exist_ok=True)
                shutil.copy2(src, os.path.join(self.store, rel))
        for pre in drop_prefixes:   # 本物の _build_pack と同じ: 前のバージョンから引き継ぐぶんも含めて消す
            tgt = os.path.join(self.store, pre.rstrip('/'))
            shutil.rmtree(tgt, ignore_errors=True) if os.path.isdir(tgt) else (os.path.exists(tgt) and os.remove(tgt))
        self.pushes.append((message, tuple(drop_prefixes)))

    # --- 重い処理の代わり ---
    def _on_policy_rejected(self, model, tokenizer, cpo_rows, cfg, init_bs=16, max_new_toks=128):
        self.calls.append('on_policy_rejected')
        return list(cpo_rows), {'replaced': 0, 'total': len(cpo_rows), 'kept_curated': len(cpo_rows)}

    def _onpolicy_pairs(self, model, tokenizer, rows, cfg, stop_ids, init_bs, **kw):
        self.calls.append('onpolicy_pairs')
        return [], {'sources': 0, 'failed': 0, 'kinds': {}}

    def _rep_pairs(self, model, tokenizer, rows, stop_ids, init_bs, **kw):
        self.calls.append('rep_onpolicy')
        return [], {'sources': 0, 'failed': 0, 'kinds': {}}

    def _cpo(self, model, tokenizer, cpo_rows, cpo_cfg, max_seq_len, eval_fn, post_p2_loss, use_bf16, has_cuda, **kw):
        n = sum(1 for c in self.calls if c.startswith('cpo')) + self.prev_cpo + 1
        self.calls.append(f'cpo{n}')
        self.seen[f'cpo{n}'] = {'ref': post_p2_loss, 'w': _lora_sum(model), 'rows': len(cpo_rows)}
        if self.cut_at == f'cpo{n}':
            raise _Cut(f'cpo{n}')
        if not self.cpo_adopt[n - 1]:
            return post_p2_loss, 0.5, False          # 不採用: 重みは変えない（本物は自分で元に戻す）
        _bump(model)
        return round(0.70 - 0.02 * n, 4), 0.90 + 0.01 * n, True

    def _opsd(self, model, tokenizer, src_rows, opsd_cfg, max_seq_len, eval_fn, base_loss, *a, **kw):
        self.calls.append('opsd')
        self.seen['opsd'] = {'w': _lora_sum(model), 'base': base_loss}
        if self.cut_at == 'opsd':
            raise _Cut('opsd')
        _bump(model)
        return 0.6500, True, {'status': 'adopted', 'post': 0.65}

    def _ann(self, model, ann_path, ann_cfg, tok_fn, collator, ds_val, eval_fn, out_dir, *a, **kw):
        self.calls.append('annealing')
        self.seen['annealing'] = {'w': _lora_sum(model), 'extra': [r['source'] for r in kw.get('extra_rows') or []]}
        if self.cut_at == 'annealing':
            raise _Cut('annealing')
        _bump(model)
        return {'adopted': True, 'pre': 0.65, 'post': 0.6400, 'rows': 4}

    # --- 1 回の実行 ---
    def run(self, cut_at=None, prev_cpo=0):
        """prev_cpo = 前回までに採用済みの CPO の回数（置き換えた CPO が「何回目か」を数えるため）。"""
        self.n += 1
        self.cut_at, self.prev_cpo, self.calls, self.seen = cut_at, prev_cpo, [], {}
        work, out = self.tmp / f'work{self.n}', self.tmp / f'out{self.n}'
        shutil.copytree(self.store, work)          # 保管場所から取り出す（新しい Colab には前回の作業フォルダーは無い）
        os.makedirs(out)
        a = argparse.Namespace(work_dir=str(work), out_dir=str(out), extract_dir=str(self.tmp / 'data'), pipeline='v2', allow_promote=False)
        result = {}
        try:
            run_stage._run_one(P, a, 'cpo', os.path.join(str(work), 'build'), result, True)
        except _Cut:
            result = {'cut': True}
        finally:
            P._MID_SAVE = None
        self.work = work
        return result

    def store_state(self):
        p = self.store / P.ROUND_CKPT_DIR / 'state.json'
        return json.load(open(p, encoding='utf-8')) if p.is_file() else None

    def adapter_sum(self, where):
        from safetensors.torch import load_file
        return round(float(sum(v.double().sum() for v in load_file(os.path.join(where, 'adapter_reboot_v2', 'adapter_model.safetensors')).values())), 4)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    store_dir = _make_store(tmp_path)
    return _World(tmp_path, monkeypatch, store_dir)


def _n_lora(world) -> int:
    from safetensors.torch import load_file
    return int(sum(v.numel() for v in load_file(os.path.join(world.store, 'adapter_reboot_v2', 'adapter_model.safetensors')).values()))


def test_cpo_stage_without_cut_saves_three_times_and_cleans_up(world):
    start, n = world.adapter_sum(world.store), _n_lora(world)
    res = world.run()
    assert world.calls == ['on_policy_rejected', 'onpolicy_pairs', 'rep_onpolicy', 'cpo1', 'cpo2', 'opsd', 'annealing']
    assert res['cpo_adopted'] and res['opsd_adopted'] and res['annealing_adopted'] and res['cpo_round'] == 2
    msgs = [m for m, _ in world.pushes]
    # 途中保存 4 回: 学習の準備（誤訳の採取・基準の測定）→ CPO 1 回目 → CPO → 自己蒸留
    assert [msgs[0].endswith('（済み: ）'), 'cpo1' in msgs[1], msgs[2].endswith('（済み: cpo）'), 'cpo,opsd' in msgs[3]] == [True] * 4
    assert msgs[4].startswith('cpo: 強化ラウンド 2') and world.pushes[4][1] == ('round_ckpt/',)                  # 最後の保存で途中保存は消す
    assert world.store_state() is None and not (world.work / P.ROUND_CKPT_DIR).exists()
    assert world.adapter_sum(world.store) == pytest.approx(start + 0.4 * n, abs=1e-2)                           # CPO 2 回＋自己蒸留＋仕上げ
    assert json.load(open(world.store / 'magi_flags' / 'colab_chain.json')) == {'rest': ['loop', 'gate']}        # 「続き」の印は最後にだけ
    assert json.load(open(world.store / 'distill_rounds.json'))['rounds'] == 2


def test_cut_during_second_cpo_pass_resumes_from_first(world):
    start, n = world.adapter_sum(world.store), _n_lora(world)
    assert world.run(cut_at='cpo2') == {'cut': True}
    st = world.store_state()
    assert st['done'] == ['cpo1'] and st['cpo_passes'] == 1 and st['cpo_loss'] == 0.68
    ref0 = st['p2_ref_loss']
    assert not (world.store / 'magi_flags' / 'colab_chain.json').exists()        # 途中保存に「このステージは済み」の印を混ぜない
    assert world.adapter_sum(world.store) == start                               # 候補アダプターは元のまま（最後にだけ更新）
    assert json.load(open(world.store / 'distill_rounds.json'))['rounds'] == 1
    w1, rows1 = world.seen['cpo2']['w'], world.seen['cpo2']['rows']               # 1 回目のあとの重み・ペアの数

    res = world.run(prev_cpo=1)                                                  # 新しい Colab で再実行
    assert world.calls == ['cpo2', 'opsd', 'annealing']                          # 1 回目も誤訳の採取もやり直さない（ペアは前回のもの）
    assert world.seen['cpo2'] == {'ref': 0.68, 'w': w1, 'rows': rows1}           # 基準も重みもペアも 1 回目の結果
    assert w1 == pytest.approx(start + 0.1 * n, abs=1e-2)
    assert res['cpo_adopted'] and res['opsd_adopted'] and res['annealing_adopted'] and res['cpo_round'] == 2
    assert world.adapter_sum(world.store) == pytest.approx(start + 0.4 * n, abs=1e-2)                           # 切れなかったときと同じ
    assert world.store_state() is None
    prog = json.load(open(world.store / 'progress.json'))
    assert prog['stagereboot_v2_phase3_cpo_adopted'] is True and prog['stagereboot_v2_phase3_cpo_status'] == 'adopted'
    assert prog['stagereboot_v2_cpo_round_ref_eval_loss'] == round(ref0, 4)      # 基準はラウンドの最初に測った値


def test_cut_during_opsd_skips_cpo_and_builders(world):
    start, n = world.adapter_sum(world.store), _n_lora(world)
    assert world.run(cut_at='opsd') == {'cut': True}
    st = world.store_state()
    assert st['done'] == ['cpo'] and st['cpo_passes'] == 2 and st['cpo_loss'] == 0.66
    res = world.run(prev_cpo=2)
    assert world.calls == ['opsd', 'annealing']                                  # CPO も誤訳づくりもやり直さない
    assert world.seen['opsd']['w'] == pytest.approx(start + 0.2 * n, abs=1e-2)    # CPO 2 回ぶんの重みから始まる
    assert res['cpo_adopted'] and res['opsd_adopted'] and res['annealing_adopted']
    assert world.adapter_sum(world.store) == pytest.approx(start + 0.4 * n, abs=1e-2)
    prog = json.load(open(world.store / 'progress.json'))
    assert prog['stagereboot_v2_phase3_cpo_pref_acc'] == 0.92 and prog['stagereboot_v2_phase3_opsd']['status'] == 'adopted'


def test_cut_during_annealing_resumes_after_opsd(world):
    start, n = world.adapter_sum(world.store), _n_lora(world)
    assert world.run(cut_at='annealing') == {'cut': True}
    st = world.store_state()
    assert st['done'] == ['cpo', 'opsd'] and st['opsd']['status'] == 'adopted' and st['final_loss'] == 0.65
    res = world.run(prev_cpo=2)
    assert world.calls == ['annealing']
    assert world.seen['annealing']['w'] == pytest.approx(start + 0.3 * n, abs=1e-2)
    assert res['cpo_adopted'] and res['opsd_adopted'] and res['annealing_adopted']
    assert world.adapter_sum(world.store) == pytest.approx(start + 0.4 * n, abs=1e-2)
    assert json.load(open(world.store / 'progress.json'))['stage_eval_loss']['reboot_v2'] == 0.64


def test_rejected_cpo_is_not_retried_after_cut(world):
    start, n = world.adapter_sum(world.store), _n_lora(world)
    world.cpo_adopt = (False, False)
    assert world.run(cut_at='opsd') == {'cut': True}
    st = world.store_state()
    assert st['done'] == ['cpo'] and st['cpo_passes'] == 0
    res = world.run()
    assert world.calls == ['opsd', 'annealing']
    assert world.seen['opsd']['w'] == start                                      # CPO 不採用 → 元の重みのまま自己蒸留へ
    assert res['cpo_adopted'] is False and res['opsd_adopted'] and res['annealing_adopted']
    assert json.load(open(world.store / 'progress.json'))['stagereboot_v2_phase3_cpo_status'] == 'rejected_by_gate'
    assert world.adapter_sum(world.store) == pytest.approx(start + 0.2 * n, abs=1e-2)


def test_changed_data_ignores_old_checkpoint(world):
    start = world.adapter_sum(world.store)
    assert world.run(cut_at='cpo2') == {'cut': True}
    # 切れたあとに Claude 作成のペアが保管場所へ入った → データが違うので途中保存は使わず、最初からやり直す
    _jsonl(world.store / P.CLAUDE_CPO_FILE, [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '座らないでください。',
                                               'chosen': 'कृपया नबस्नुहोस्।', 'rejected': 'कृपया बस्नुहोस्।', 'origin': 'claude_authored'}])
    world.run()
    assert world.calls == ['on_policy_rejected', 'onpolicy_pairs', 'rep_onpolicy', 'cpo1', 'cpo2', 'opsd', 'annealing']
    assert world.seen['cpo1']['w'] == start and world.seen['cpo1']['rows'] >= len(CPO) + 1


def test_cut_during_first_cpo_pass_keeps_prepared_pairs(world):
    """[2026-12-21] 1 回目の CPO の最中に切れても、誤訳の採取（約 10 分）と基準の測定はやり直さない。"""
    assert world.run(cut_at='cpo1') == {'cut': True}
    st = world.store_state()
    assert st['done'] == [] and st['p2_ref_loss'] is not None and (world.store / P.ROUND_CKPT_DIR / 'cpo_rows.json').is_file()
    rows1, ref1 = world.seen['cpo1']['rows'], world.seen['cpo1']['ref']
    res = world.run()                                                             # 新しい Colab で再実行
    assert world.calls == ['cpo1', 'cpo2', 'opsd', 'annealing']
    assert world.seen['cpo1']['rows'] == rows1 and world.seen['cpo1']['ref'] == ref1
    assert res['cpo_adopted'] and res['cpo_round'] == 2 and world.store_state() is None


def test_more_cpo_passes_only_while_it_keeps_improving():
    ok = P._cpo_more_passes_ok
    assert ok(1, 0.79, None, 0.709, 0.7116, 0.02, 0.01)[0]                 # 2 回目までは今までどおり
    assert ok(2, 0.822, 0.794, 0.7146, 0.7116, 0.02, 0.01)[0]              # 伸びていて loss も範囲内 → 3 回目へ
    assert not ok(2, 0.80, 0.794, 0.7146, 0.7116, 0.02, 0.01)[0]           # 伸びが 1 ポイント未満
    assert not ok(3, 0.85, 0.822, 0.7230, 0.7116, 0.02, 0.01)[0]           # loss の悪化が上限の半分超
    assert not ok(2, 0.82, None, 0.7146, 0.7116, 0.02, 0.01)[0]            # 前の回の値が無い → 止める


def test_near_same_outputs_separates_rounding_from_breakage():
    a = ['उनले वाइफाइमा बज्ने ढोका घण्टी बनाएको छ', '今日は雨が降っています。', 'Hôm nay trời mưa to.', '薬は朝に1錠です。']
    b = ['उनले वाइफाइमा बज्ने ढोका घण्टी बनाएका छन', '今日は雨が降っている。', 'Hôm nay trời mưa to.', '薬は朝に1錠です。']
    assert P._near_same_outputs(a, b)                                     # 語尾が違うだけ = 丸め差
    assert not P._near_same_outputs(a, ['', '。。。。', 'abc', '薬は朝に1錠です。'])  # 文ごと崩れる = 不具合
    assert not P._near_same_outputs(a[:3], b[:3])                         # 3 文以下では判断しない


def test_round_after_promotion_starts_from_weakened_production_and_recalls_forgotten_rows(world, tmp_path):
    """昇格のあとの最初のラウンド: 今の本番を 0.8 倍にした重みから CPO を始め、仕上げに「忘れた文」を渡す。途中で切れても同じ所から。"""
    torch = pytest.importorskip('torch')
    from safetensors.torch import load_file, save_file
    prod = world.store / 'adapter_production_current'
    shutil.copytree(world.store / 'adapter_reboot_v2', prod)
    g = torch.Generator().manual_seed(1)
    sd = {k: torch.randn(v.shape, generator=g) * 0.3 for k, v in load_file(str(prod / 'adapter_model.safetensors')).items()}
    save_file(sd, str(prod / 'adapter_model.safetensors'), metadata={'format': 'pt'})
    start = round(float(sum(v.double().sum() * (0.8 if 'lora_B' in k else 1.0) for k, v in sd.items())), 3)
    rules = json.load(open(world.store / 'reboot_v2_rules.json', encoding='utf-8'))
    rules['training']['lora_strength']['round_start'] = {'production_sig': P._adapter_sig(str(world.store), 'adapter_production_current'), 'strength': 0.8}
    rules['training']['phase4_annealing']['recover'] = {'enabled': True, 'max_rows': 3, 'min_gap': -99}
    json.dump(rules, open(world.store / 'reboot_v2_rules.json', 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump({'rounds': 7, 'history': [], 'best': {'score': [-1, 0, 0, 0.144], 'round': 1, 'label': 'ラウンド 1'}, 'no_improve': 5, 'last_is_best': False},
              open(world.store / 'distill_rounds.json', 'w'))
    assert world.run(cut_at='cpo2') == {'cut': True} and round(world.seen['cpo1']['w'], 3) == start
    res = world.run(prev_cpo=1)
    assert res['cpo_adopted'] and res['start_strength'] == 0.8 and res['cpo_round'] == 8 and 'cpo1' not in world.calls
    assert len(world.seen['annealing']['extra']) == 3 and set(world.seen['annealing']['extra']) <= {s for _, _, s, _ in ROWS[:8]}
    rd = json.load(open(world.store / 'distill_rounds.json'))
    assert rd['best']['label'] == '本番' and rd['since'] == 7 and rd['rounds'] == 8
