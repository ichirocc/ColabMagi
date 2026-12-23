"""Claude 作成の CPO ファイル: 自己蒸留より優先・drop 印・候補集の選び方。"""
import importlib.util, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location('rp_claude', os.path.join(ROOT, 'pipeline', 'reboot_v2_pipeline.py'))
P = importlib.util.module_from_spec(_s); _s.loader.exec_module(P)


def _w(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def _pair(src, ch, rj, **kw):
    return dict({'src_lang': 'ne', 'tgt_lang': 'ja', 'source': src, 'chosen': ch, 'rejected': rj}, **kw)


def test_claude_file_wins_over_self_distill(tmp_path):
    w = str(tmp_path)
    json.dump({'items': []}, open(os.path.join(w, 'b2.json'), 'w'))
    json.dump({'std_tests': [], 'unseen_tests': []}, open(os.path.join(w, 'b1.json'), 'w'))
    _w(os.path.join(w, 'cpo.jsonl'), [_pair('क', 'あ', 'い'), _pair('ग', 'user', 'x')])
    _w(os.path.join(w, P.DISTILL_CPO_FILE), [_pair('ख', 'wrong', 'bad', origin='self_distill'), _pair('ग', 'sd', 'y', origin='self_distill'),
                                             _pair('घ', 'keep', 'z', origin='self_distill')])
    _w(os.path.join(w, P.CLAUDE_CPO_FILE), [_pair('ख', 'human', 'wrong', origin='claude_judged'),
                                            {'src_lang': 'ne', 'tgt_lang': 'ja', 'source': 'ग', 'drop': True},
                                            _pair('ङ', '59回', '95回', origin='claude_slot', pool='numbers', expect=['(?<![0-9])59(?![0-9])'])])
    rows, info = P._load_cpo_pairs(w, {'cpo_pairs_file': 'cpo.jsonl', 'stat_eval_benchmark_file': 'b2.json', 'eval_benchmark_file': 'b1.json'})
    got = {(r['source'], r['chosen']) for r in rows}
    assert got == {('क', 'あ'), ('ग', 'user'), ('घ', 'keep'), ('ख', 'human'), ('ङ', '59回')}   # ユーザーの ग は残り、自己蒸留の ग・ख は外れる
    assert info['claude_replaced'] == 1 and info['claude_dropped'] == 1 and info['bad'] == 0
    pool = [r for r in rows if r.get('pool')]
    assert pool and pool[0]['expect'] and P._is_synthetic_chosen(pool[0])


def test_pool_selection_takes_all_errors_and_matching_easy():
    rows = [{'source': 'u', 'on_policy': False}]
    rows += [{'source': f'h{i}', 'pool': 'time', 'on_policy': True} for i in range(5)]
    rows += [{'source': f'e{i}', 'pool': 'numbers', 'on_policy': False} for i in range(50)]
    out, info = P._select_cpo_pool(rows, {'min_easy': 3, 'easy_per_hard': 2.0, 'max_total': 100}, 1)
    assert info == {'pool': 55, 'hard': 5, 'easy': 10, 'hard_by_kind': {'time': 5}}
    assert len(out) == 16 and out[0]['source'] == 'u'
    out2, info2 = P._select_cpo_pool(rows, {'min_easy': 3, 'max_total': 4}, 1)
    assert info2['hard'] == 3 and info2['easy'] == 1   # 上限の 4 割（切り捨て 1 件）は正しく訳せた文に残す
    out3, info3 = P._select_cpo_pool(rows, {'max_total': 4, 'easy_min_share': 0.0}, 1)
    assert info3['hard'] == 4 and info3['easy'] == 0
    assert P._select_cpo_pool(rows[:1], {}, 1) == (rows[:1], None)
