"""判定の問に似た行を外す部品が、パイプラインの遅い検査と同じ答えを出すか。"""
import json
import os
import random
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d) for d in ('runner', 'pipeline')]
import reboot_v2_pipeline as P  # noqa: E402
import similar  # noqa: E402

TEXTS = ['朝ごはんのあとに薬を飲んでください。', '手すりをしっかり持って歩きましょう。', '今日はお風呂に入りますか？', '明日の午後に娘さんが来ます。', '水を少しずつ飲みましょう。', '痛いところを教えてください。']


def test_same_answers_as_the_slow_check():
    rng = random.Random(3)
    bench = {'ja': {P._distill_norm(t) for t in TEXTS}}
    fast, seen = similar.Similar(bench), set()
    for _ in range(400):
        t = list(rng.choice(TEXTS))
        for _ in range(rng.randint(0, 9)):
            i = rng.randrange(len(t))
            t[i:i + 1] = rng.choice(['', 'の', t[i] + 'は', '薬'])
            t = t or ['水']
        t = ''.join(t)
        want = P._distill_too_similar('ja', t, bench) is not None
        assert fast('ja', t) == want, t
        seen.add(want)
    assert seen == {True, False} and not fast('ne', 'पानी')


def test_drop_rewrites_only_the_training_files(tmp_path, monkeypatch):
    monkeypatch.setattr(P, '_distill_bench_index', lambda work, pipe: {'ja': {P._distill_norm(TEXTS[0])}})
    (tmp_path / 'reboot_v2_rules.json').write_text('{"pipeline": {}}', encoding='utf-8')
    row = lambda s: json.dumps({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': s, 'target': 'पानी'}, ensure_ascii=False)
    for name in ('reboot_v2_phase1_train.jsonl', 'reboot_v2_val.jsonl'):
        (tmp_path / name).write_text(row('朝ごはんのあとに薬を飲んで下さい。') + '\n' + row('窓を閉めますね。') + '\n', encoding='utf-8')
    assert list(similar.drop(str(tmp_path), [str(tmp_path)]).values()) == [(2, 1)]
    assert '窓' in (tmp_path / 'reboot_v2_phase1_train.jsonl').read_text(encoding='utf-8')
    assert len((tmp_path / 'reboot_v2_val.jsonl').read_text(encoding='utf-8').splitlines()) == 2
