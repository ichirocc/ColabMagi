"""アプリが送る形のプロンプト（rules pipeline.prompt_form）と、スマホの形での測定（tools/phone_gap_cpu.py）を確かめる。"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'tools'), os.path.join(HERE, '..', 'pipeline')]
import phone_gap_cpu as Q  # noqa: E402
import reboot_v2_pipeline as P  # noqa: E402

T, M, K, V = '<|plamo:tag|>', '<|plamo:msg|>', '<|plamo:key|>', '<|plamo:val|>'


def test_app_prompt_matches_plamo_prompt_java():
    # MagiTranslator PlamoPrompt.build("ja", "ne", ...) と同じ文字列
    assert P._app_prompt('ja', 'ne', '歩けます。', []) == \
        f'{T}dataset{M}translation{T}input{K}lang{V}ja{M}歩けます。{T}output{K}lang{V}ne{M}'
    # 日本語へは丁寧体の指定が付く。用語集は入力の直前、履歴は用語集の前（履歴の出力には丁寧体の指定なし）
    assert P._app_prompt('ne', 'ja', 'x', [['a', 'b'], ['c', 'd']], [('s', 't')]) == (
        f'{T}dataset{M}translation{T}input{K}lang{V}ne{M}s{T}output{K}lang{V}ja{M}t'
        f'{T}glossary<|plamo:index|>a<|plamo:item|>b<|plamo:index|>c<|plamo:item|>d'
        f'{T}input{K}lang{V}ne{M}x{T}output{K}lang{V}ja{K}form{V}polite{M}')


def test_history_turns_are_fixed_and_same_direction(tmp_path):
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f's{i}', 'target': f't{i}'} for i in range(9)]
    rows += [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'u{i}', 'target': f'v{i}'} for i in range(9)]
    rows.append({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': 'x' * 61, 'target': 'long'})
    with open(tmp_path / 'reboot_v2_care_core.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    items = [{'id': f'flores:{i}', 'sl': 'ja', 'tl': 'ne'} for i in range(20)]
    a = Q.history_turns(str(tmp_path), items)
    assert a == Q.history_turns(str(tmp_path), items) and all(len(t) == 3 for t in a)
    assert all(s[0] == 's' for t in a for s, _ in t) and not any(b == 'long' for t in a for _, b in t)


def test_prompt_form_switch(tmp_path):
    row = {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'x', 'glossary': [['a', 'b']], 'history': [('s', 't')]}
    old = f'{T}dataset{M}translation{T}glossary{M}a => b{T}input{M}x{T}output{K}lang{V}ja{M}'
    rules, items = tmp_path / 'reboot_v2_rules.json', [{'src': 'x'}]
    try:
        rules.write_text('{"pipeline": {}}')
        P._load_rules_cfg(str(tmp_path))
        assert P._build_pfml3_prefix(row) == old  # 設定が無ければ今までの形のまま
        sig = P._flores_items_sig(items)
        rules.write_text('{"pipeline": {"prompt_form": "app"}}')
        P._load_rules_cfg(str(tmp_path))
        assert P._build_pfml3_prefix(row) == P._app_prompt('ne', 'ja', 'x', [['a', 'b']], [('s', 't')])
        assert P._build_pfml3_prefix(row, drop_glossary=True) == P._app_prompt('ne', 'ja', 'x', [], [('s', 't')])
        assert P._flores_items_sig(items) != sig  # 形が違えば、前の形の訳を使い回さない
    finally:
        P._PROMPT['form'] = 'train'


def test_app_form_uses_digits_and_adds_history():
    rows = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'सत्तरी मिनेट {i}', 'target': f'70分 {i}'} for i in range(40)]
    rows += [{'src_lang': 'ja', 'tgt_lang': 'vi', 'source': f'七十分 {i}', 'target': f'70 phút {i}'} for i in range(10)]
    assert P._add_prompt_history(rows, 0.5) is rows  # 学習用の形では何もしない
    try:
        P._PROMPT['form'] = 'app'
        assert '70 मिनेट 3' in P._build_pfml3_prefix(rows[3])  # アプリと同じく、数詞を数字にした文で学習する
        assert '七十分' in P._build_pfml3_prefix(rows[45])
        got = P._add_prompt_history(rows, 0.5)
        n = [len(r['history']) for r in got]
        assert 8 <= sum(1 for k in n[:40] if k) <= 32 and max(n) <= 3 and not any(n[40:])
        assert all(h[0] != r['source'] for r in got for h in r['history'])
        tok = P._make_tokenize_fn(lambda t, add_special_tokens=False: type('E', (), {'input_ids': [ord(c) for c in t]})(), 400)
        r = next(r for r in got if len(r['history']) == 3)
        x = tok(r)
        # 収まらない履歴は外し、訳は最後まで残す
        assert ''.join(chr(c) for c in x['input_ids'][-len(r['target'] + T):]) == r['target'] + T
        assert ''.join(chr(c) for c in x['input_ids']).count('<|plamo:tag|>input') == 1
    finally:
        P._PROMPT['form'] = 'train'


def test_fresh_set_uses_only_rows_with_reference(tmp_path):
    import shutil
    shutil.copy(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), tmp_path)
    rows = [{'id': 'fj-0', 'set': 'owner', 'sl': 'ja', 'tl': 'ne', 'src': 'あ', 'ref': 'क'}, {'id': 'fj-1', 'set': 'owner', 'sl': 'ja', 'tl': 'vi', 'src': 'あ', 'ref': None}]
    with open(tmp_path / P.FRESH_JUDGE_FILE, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    zero = {k: 0 for k in Q.SETS}
    items = Q.load_items(str(tmp_path), {**zero, 'fresh': 10})
    assert [x['id'] for x in items] == ['fresh:0'] and Q.load_items(str(tmp_path), zero) == []
    runs = {'a': {'fresh:0': 'क'}, 'b': {'fresh:0': 'ख'}}
    out = Q.score(str(tmp_path), items, runs)['fresh']
    assert out['a']['chrf']['all'] == 100.0 and out['b']['diff']['overall']['delta'] < 0


def test_field_set_is_held_out_from_later_pairs(tmp_path):
    import shutil
    import lora_strength as LS
    shutil.copy(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), tmp_path)
    pair = lambda k, i: {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'{k}{i}', 'chosen': f'正{i}', 'rejected': f'誤{i}', 'domain': k}
    rows = [pair('claude_r4_a', i) for i in range(7)] + [pair('claude_r5_b', i) for i in range(3)] + [pair('claude_t1_day', i) for i in range(9)] + [{'domain': 'claude_r4_a', 'source': 'x', 'src_lang': 'ne', 'tgt_lang': 'ja'}]
    with open(tmp_path / 'distill_cpo_claude.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    items = Q.load_items(str(tmp_path), {**{k: 0 for k in Q.SETS}, 'field': 1000})
    got = sorted(x['src'][:11] for x in items)
    assert got == ['claude_r4_a'] * 3 + ['claude_r5_b'] and all(x['row']['bad'].startswith('誤') for x in items)  # 型ごとに 3 分の 1（切り上げ）、前からある型と片方だけの行は使わない
    assert len(LS.field_held(rows, per_dir=2)) == 2


def test_word_sets_count_the_key_word(tmp_path):
    """words = 学習に使わない言葉の試験（コードと一緒に置く）、ask = 弱点を探すための文（保管場所から）。訳に鍵の語が出たかを数える。"""
    import re
    import shutil
    sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
    import store
    assert store._match('ask_words.jsonl', store.SIDE_PATTERNS) and store._match('ask_words.jsonl', store.KEEP_PATTERNS)
    shutil.copy(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), tmp_path)
    zero = {k: 0 for k in Q.SETS}
    items = Q.load_items(str(tmp_path), {**zero, 'words': 1000})
    assert len(items) == 224 and all(re.search(x['row']['key'], x['row']['ref'] + ' ', re.I) for x in items)
    with open(tmp_path / 'ask_words.jsonl', 'w', encoding='utf-8') as f:
        f.write(json.dumps({'ja': '痰が出ます。', 'ne': 'खकार आउँछ।', 'vi': 'Tôi có đờm.', 'key': {'ja': '痰|たん', 'ne': 'खकार', 'vi': 'đờm'},
                            'gloss': {'ja->ne': [['痰', 'खकार']]}}, ensure_ascii=False) + '\n')
    items = Q.load_items(str(tmp_path), {**zero, 'ask': 10})
    assert [x['glossary'] for x in items] == [[['痰', 'खकार']], [], [], []]  # 用語のヒントは、書いてある方向にだけ付く
    runs = {'a': {x['id']: x['row']['ref'] for x in items}, 'b': {x['id']: 'खेल' for x in items}}
    out = Q.score(str(tmp_path), items, runs)['ask']
    assert len(items) == 4 and out['a']['hits'] == 4 and out['b']['hits'] == 0 and out['a']['by_dir']['ja->ne'] == '1/1'


def test_back_translation_finds_unknown_words(tmp_path, monkeypatch):
    """draw の行に back があれば、訳を元の言語へもう一度訳した文も書き出す（用語のヒントは付けない）。"""
    import shutil
    shutil.copy(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), tmp_path)
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': '蛙です。', 'gloss': [['蛙', 'भ्यागुतो']], 'back': True}, {'src_lang': 'ja', 'tgt_lang': 'vi', 'source': '雨です。'}]
    with open(tmp_path / 'draw_sources.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    asked = []

    class Fake:
        def __init__(self, *a, **k):
            pass

        def translate(self, prompts, max_new, log=None, draw=0):
            asked.append(prompts)
            return [f'訳{len(asked)}-{i}' for i in range(len(prompts))]
    monkeypatch.setattr(Q, 'Llama', Fake)
    out = tmp_path / 'out.jsonl'
    assert Q.gen([str(tmp_path), 'm.gguf', 'none', 'app', str(out), *(f'{k}=0' for k in Q.SETS if k != 'draw'), 'draw=9']) == 0
    assert [json.loads(x) for x in open(out, encoding='utf-8')] == [{'id': 'draw:0', 'pred': '訳1-0', 'back': '訳2-0'}, {'id': 'draw:1', 'pred': '訳1-1'}]
    assert asked[0][0] == P._app_prompt('ja', 'ne', '蛙です。', [['蛙', 'भ्यागुतो']]) and asked[1] == [P._app_prompt('ne', 'ja', '訳1-0', [])]


def test_many_translations_of_training_sentences(tmp_path):
    """draw = 学習用の文を何通りも訳す。貪欲と抽選の選び方は TPU の学習（RANK）と同じで、文は保管場所から届く。"""
    import shutil
    import numpy as np
    sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
    import store
    import tpu_train as T
    assert (Q.DRAW['temp'], Q.DRAW['top_p']) == (T.RANK['temp'], T.RANK['top_p'])
    assert store._match('draw_sources.jsonl', store.SIDE_PATTERNS) and store._match('draw_sources.jsonl', store.KEEP_PATTERNS)
    shutil.copy(os.path.join(HERE, '..', 'pipeline', 'reboot_v2_rules.json'), tmp_path)
    with open(tmp_path / 'draw_sources.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps({'src_lang': 'ja', 'tgt_lang': 'vi', 'source': f'文{i}', 'target': f'câu {i}', 'domain': 'x'}, ensure_ascii=False) + '\n' for i in range(4))
    sizes, shard = Q._sizes(['draw=3', 'n=8', '1/2'])
    assert sizes['draw'] == 3 and shard == (1, 2)
    items = Q.load_items(str(tmp_path), {**{k: 0 for k in Q.SETS}, 'draw': 3})
    assert [(x['id'], x['src'], x['row']['ref']) for x in items] == [('draw:0', '文0', 'câu 0'), ('draw:1', '文1', 'câu 1'), ('draw:2', '文2', 'câu 2')]
    # part = 1 つのファイルに入れた何種類かの文から、選んだ種類だけを訳す（1 度の送りで、条件の違う 2 つの測定をする）
    with open(tmp_path / 'draw_sources.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps({'src_lang': 'ja', 'tgt_lang': 'vi', 'source': f'文{i}', 'target': f'câu {i}', 'part': 'abc'[i % 3]}, ensure_ascii=False) + '\n' for i in range(6))
    for part, want in (('b', ['文1', '文4']), ('a,c', ['文0', '文2', '文3', '文5'])):
        sizes, shard = Q._sizes(['draw=99', f'part={part}', '0/2'])
        assert shard == (0, 2)
        assert [(x['id'], x['src']) for x in Q.load_items(str(tmp_path), {**{k: 0 for k in Q.SETS}, 'draw': 99, 'part': sizes['part']})] == [(f'draw:{j}', w) for j, w in enumerate(want)]
    lg = np.full(200, -50.0, dtype=np.float32)
    lg[[7, 8, 9]] = [2.0, 1.6, -3.0]
    pick = lambda k: [Q.Llama.pick(None, lg, np.random.default_rng([k, i])) for i in range(200)]
    assert Q.Llama.pick(None, lg, None) == 7 and pick(1) == pick(1)
    assert set(pick(1)) == {7, 8} and 0.55 < pick(1).count(7) / 200 < 0.78  # exp(0.4 / 0.6) = 1.95 → 66%。0.02% しかない語は top_p で外れる
