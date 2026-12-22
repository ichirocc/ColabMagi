"""tools/phone_gap_cpu.py: アプリの形のプロンプトと、公開ログに訳を出さないことを確かめる。"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import phone_gap_cpu as Q  # noqa: E402

T, M, K, V = '<|plamo:tag|>', '<|plamo:msg|>', '<|plamo:key|>', '<|plamo:val|>'


def test_app_prompt_matches_plamo_prompt_java():
    # MagiTranslator PlamoPrompt.build("ja", "ne", ...) と同じ文字列
    assert Q.app_prompt('ja', 'ne', '歩けます。', []) == \
        f'{T}dataset{M}translation{T}input{K}lang{V}ja{M}歩けます。{T}output{K}lang{V}ne{M}'
    # 日本語へは丁寧体の指定が付く。用語集は入力の直前、履歴は用語集の前（履歴の出力には丁寧体の指定なし）
    assert Q.app_prompt('ne', 'ja', 'x', [['a', 'b'], ['c', 'd']], [('s', 't')]) == (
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
