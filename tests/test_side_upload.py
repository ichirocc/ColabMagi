"""追加ファイル（Claude 作成の強化学習ペア）が upload で黙って捨てられないこと、学習データを消さないこと。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runner import store


def _run(tmp_path, monkeypatch, names):
    work, src = tmp_path / 'work', tmp_path / 'src'
    (work / 'build').mkdir(parents=True); (work / 'build' / 'x.jsonl').write_text('1')
    (work / 'care_a.jsonl').write_text('old')
    src.mkdir()
    for n in names:
        (src / n).write_text('new')
    calls = []
    monkeypatch.setattr(store, 'pull', lambda w: None)
    monkeypatch.setattr(store, 'push', lambda w, m, **k: calls.append((m, k.get('drop_prefixes'))))
    d = store.sync_from_folder(str(src), apply=True, work=str(work), remove_missing=False)
    return d, calls, work


def test_side_file_only_keeps_build(tmp_path, monkeypatch):
    d, calls, work = _run(tmp_path, monkeypatch, ['distill_cpo_claude.jsonl', 'unknown_name.jsonl'])
    assert d['added'] == ['distill_cpo_claude.jsonl']
    assert os.path.exists(work / 'build' / 'x.jsonl') and os.path.exists(work / 'distill_cpo_claude.jsonl')
    assert len(calls) == 1 and 'build/' not in calls[0][1]


def test_source_file_still_rebuilds(tmp_path, monkeypatch):
    d, calls, work = _run(tmp_path, monkeypatch, ['distill_cpo_claude.jsonl', 'care_a.jsonl'])
    assert d['changed'] == ['care_a.jsonl'] and not os.path.exists(work / 'build')
    assert 'build/' in calls[0][1]


def test_asr_colab_lock_does_not_block_kaggle_but_blocks_translation_colab(monkeypatch, capsys):
    import time
    from runner import colab_lock
    asr = dict(colab_lock.make('asr-colab', 'asr'), written=int(time.time()))
    assert colab_lock.is_held(asr) and colab_lock.is_asr(asr) and not colab_lock.is_asr(colab_lock.make('colab-1', 'cpo'))
    monkeypatch.setattr(colab_lock, 'read', lambda strict=False: asr)
    monkeypatch.setattr(sys, 'argv', ['colab_lock.py', 'check'])
    assert colab_lock.main() == 0                                   # Kaggle の翻訳・取り込みは止めない
    monkeypatch.setattr(colab_lock, 'read', lambda strict=False: dict(colab_lock.make('colab-1', 'cpo'), written=int(time.time())))
    assert colab_lock.main() == colab_lock.BUSY_RC                  # 翻訳の Colab が使用中なら止める
