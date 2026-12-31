"""最初からの学び直し用のデータ作り（opus_filter.clean_style と human_general）: 字幕は普通の文に直し、人の訳を先に入れる"""
import copy
import json
import os
import sys
import zipfile

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402


@pytest.mark.parametrize('src, want', [
    ('多くの国の人々には 銃が突きつけられています', '多くの国の人々には、銃が突きつけられています。'),
    ('人生に意味があることを 確認したいのです', '人生に意味があることを確認したいのです。'),
    ('アイデアはこうです 複雑な話をするために 比喩を使いましょう', 'アイデアはこうです。複雑な話をするために比喩を使いましょう。'),
    ('会議は火曜日に開かれました。', '会議は火曜日に開かれました。'),
    ('Google の人と 話しました', 'Google の人と、話しました。'),
    ('その店で買ったんですが', ''),
])
def test_subtitle_to_text(src, want):
    assert P._subtitle_to_text(src) == want


def _zip(path, ja, other, lang):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('x.ja', '\n'.join(ja))
        z.writestr(f'x.{lang}', '\n'.join(other))


@pytest.fixture
def work(tmp_path):
    w, out = tmp_path / 'work', tmp_path / 'build'
    (out / 'opus_cache').mkdir(parents=True)
    w.mkdir()
    with open(os.path.join(ROOT, 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8') as f:
        cfg = json.load(f)
    d = cfg['data_prep']
    d['target_per_direction'] = {k: 60 for k in d['target_per_direction']}
    d['min_counts'] = {k: 0 for k in d['min_counts']}
    d['care_focus'] = {'enabled': False}
    (w / 'eval_benchmark_2000.json').write_text('{"items": []}', encoding='utf-8')
    (w / 'eval_benchmark_159.json').write_text('{"std_tests": [], "unseen_tests": []}', encoding='utf-8')
    n = range(200)
    _zip(out / 'opus_cache' / 'TED2020_ja_vi.zip', [f'私たちは{i}年前に この場所で会いました' for i in n], [f'Chúng tôi đã gặp nhau ở nơi này {i} năm trước.' for i in n], 'vi')
    _zip(out / 'opus_cache' / 'ALT_ja_vi.zip', [f'会議は{i}回目の開催となり、市長が開会を宣言した。' for i in n], [f'Cuộc họp lần thứ {i} đã được thị trưởng tuyên bố khai mạc.' for i in n], 'vi')
    _zip(out / 'opus_cache' / 'TED2020_ja_ne.zip', [f'私たちは{i}回 この学校で会いました' for i in n], [f'हामी {i} पटक यो विद्यालयमा भेट्यौं ।' for i in n], 'ne')
    _zip(out / 'opus_cache' / 'MultiHPLT_ja_ne.zip', [f'こちらの商品は{i}個まで購入できます。' for i in n], [f'यो सामान {i} वटासम्म किन्न सकिन्छ।' for i in n], 'ne')
    for x in ('OpenSubtitles_ja_ne', 'QED_ja_ne'):
        _zip(out / 'opus_cache' / f'{x}.zip', [], [], 'ne')
    rows = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'お母さんは{i}時に市場へ行きました。', 'target': f'आमा {i} बजे बजार जानुभयो।'} for i in range(100)]
    rows += [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'आमा {i} बजे घर आउनुभयो।', 'target': f'お母さんは{i}時に家へ帰りました。'} for i in range(100)]
    (w / 'human_phrases_app_ja_ne.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    words = [{'src_lang': 'ja', 'tgt_lang': 'ne', 'source': f'しゃっくりが{i}分続いています。', 'target': f'बाडुली लागेको {i} मिनेट भयो।'} for i in range(2, 12)]
    (w / 'human_phrases_care_words.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in words), encoding='utf-8')

    def run(clean: bool):
        c = copy.deepcopy(cfg)
        c['data_prep']['opus_filter']['clean_style'] = clean
        c['data_prep']['human_general'].update(enabled=clean, files=['human_phrases_app_ja_ne.jsonl', 'human_phrases_care_words.jsonl'], first=['human_phrases_care_words.jsonl'], max_share=0.5)
        (w / 'reboot_v2_rules.json').write_text(json.dumps(c, ensure_ascii=False), encoding='utf-8')
        P.prepare_reboot_v1_data(str(w), str(tmp_path / 'x'), str(out))
        return [json.loads(ln) for ln in open(out / c['pipeline']['train_phase1_jsonl'], encoding='utf-8')]
    run.dir = w
    return run


def test_clean_prep_uses_human_rows_and_normal_writing(work):
    rows = work(True)
    into_ja = [r for r in rows if r['tgt_lang'] == 'ja']
    assert into_ja and all(P._messy_target('ja', r['target']) is False for r in into_ja)
    assert not any('ALT' in r['domain'] for r in into_ja)
    assert not any('MultiHPLT' in r['domain'] for r in rows)
    ne = [r for r in rows if (r['src_lang'], r['tgt_lang']) == ('ja', 'ne')]
    assert sum(r['domain'].startswith('human_') for r in ne) == 30 and all(' ।' not in r['target'] for r in ne)
    assert sum('बाडुली' in r['target'] for r in ne) == 10  # 材料に無い言葉を補う文は、枠があふれても全部入る


def test_first_rows_are_all_used_when_care_rows_fill_the_direction(work, capsys):
    care = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'बिहान {i} जनाले खाना खानुभयो।', 'target': f'朝は{i}人が食事をしました。'} for i in range(100, 200)]
    (work.dir / 'reboot_v2_care_core.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in care), encoding='utf-8')
    own = [{'src_lang': 'ne', 'tgt_lang': 'ja', 'source': f'बाडुली लागेको {i} मिनेट भयो।', 'target': f'しゃっくりが{i}分続いています。'} for i in range(12, 52)]
    with open(work.dir / 'human_phrases_care_words.jsonl', 'a', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in own)
    got = [r['target'] for r in work(True) if (r['src_lang'], r['tgt_lang']) == ('ne', 'ja')]
    assert (sum('しゃっくり' in t for t in got), sum('食事' in t for t in got)) == (40, 60)
    assert '読んだ 50 行のうち 50 行' in capsys.readouterr().out


def test_switched_off_keeps_the_old_data(work):
    rows = work(False)
    assert any(P._messy_target('ja', r['target']) for r in rows if r['tgt_lang'] == 'ja')
    assert any('MultiHPLT' in r['domain'] for r in rows) and not any(r['domain'].startswith('human_') for r in rows)
