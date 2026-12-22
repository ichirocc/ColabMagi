"""個人のドライブへの写し（runner/drive_mirror.py）: 新しくて欠けていない途中経過だけを使う。"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import drive_mirror as D  # noqa: E402


def _ckpt(work, saved_at, body=b'w' * 1000):
    d = work / D.CKPT
    d.mkdir(parents=True, exist_ok=True)
    (d / 'weights.safetensors').write_bytes(body)
    (d / 'state.json').write_text(json.dumps({'saved_at': saved_at, 'done': ['cpo1']}))


def test_mirror_then_restore_only_when_newer_and_complete(tmp_path, capsys):
    work, drive, fresh = tmp_path / 'work', tmp_path / 'drive' / 'ckpt', tmp_path / 'fresh'
    (tmp_path / 'drive').mkdir()
    _ckpt(work, '2026-12-21T03:10:00Z', b'new' * 500)
    assert D.mirror(str(work), D.CKPT, str(drive)) and (drive / 'round_ckpt.a' / D.MANIFEST).is_file()

    fresh.mkdir()                                              # 新しい Colab: 保管場所には途中保存なし → ドライブから
    assert D.restore_ckpt(str(fresh), str(drive))
    assert (fresh / D.CKPT / 'weights.safetensors').read_bytes() == b'new' * 500 and not (fresh / D.CKPT / D.MANIFEST).exists()

    older = tmp_path / 'older'                                 # 保管場所の方が古い → ドライブを使う
    _ckpt(older, '2026-12-21T03:02:00Z', b'old')
    assert D.restore_ckpt(str(older), str(drive)) and (older / D.CKPT / 'weights.safetensors').read_bytes() == b'new' * 500

    newer = tmp_path / 'newer'                                 # 保管場所の方が新しい → そのまま
    _ckpt(newer, '2026-12-21T03:18:00Z', b'store')
    assert not D.restore_ckpt(str(newer), str(drive)) and (newer / D.CKPT / 'weights.safetensors').read_bytes() == b'store'

    (drive / 'round_ckpt.a' / 'weights.safetensors').write_bytes(b'new' * 400)   # 切れた瞬間の欠けたファイル → 使わない
    part = tmp_path / 'part'
    part.mkdir()
    assert not D.restore_ckpt(str(part), str(drive)) and not (part / D.CKPT).exists()

    D.clear(D.CKPT, str(drive))
    assert (drive / 'round_ckpt.a' / 'weights.safetensors').stat().st_size == 0 and not D.restore_ckpt(str(part), str(drive))


def test_cut_while_writing_falls_back_to_the_previous_copy_and_nothing_is_deleted(tmp_path, monkeypatch):
    work, drive = tmp_path / 'work', tmp_path / 'drive'
    drive.mkdir()
    gone = []                                                  # 消す・名前を変えると、ドライブではごみ箱に残って空きを使い続ける
    for f in ('remove', 'unlink', 'rename', 'replace', 'rmdir'):
        real = getattr(os, f)
        monkeypatch.setattr(os, f, lambda p, *a, _r=real, **k: (gone.append(str(p)) if str(drive) in str(p) else None, _r(p, *a, **k))[1])
    for k in range(1, 5):
        _ckpt(work, f'2026-12-21T03:1{k}:00Z', b'%d' % k * 1000)
        assert D.mirror(str(work), D.CKPT, str(drive))
    assert sorted(os.listdir(drive)) == ['round_ckpt.a', 'round_ckpt.b']
    (drive / 'round_ckpt.b' / 'weights.safetensors').write_bytes(b'4' * 10)   # 4 回目を書いている途中で切れた
    fresh = tmp_path / 'fresh'
    fresh.mkdir()
    assert D.restore_ckpt(str(fresh), str(drive)) and (fresh / D.CKPT / 'weights.safetensors').read_bytes() == b'3' * 1000
    D.clear(D.CKPT, str(drive))
    assert not gone


def test_copy_made_by_the_old_way_is_still_used(tmp_path):
    work, drive, fresh = tmp_path / 'work', tmp_path / 'drive', tmp_path / 'fresh'
    _ckpt(work, '2026-12-21T03:10:00Z')
    drive.mkdir()
    fresh.mkdir()
    D.mirror(str(work), D.CKPT, str(drive))
    os.rename(drive / 'round_ckpt.a', drive / 'round_ckpt.old')
    assert D.restore_ckpt(str(fresh), str(drive))


def test_memo_union_and_no_drive_is_noop(tmp_path, monkeypatch):
    work, drive = tmp_path / 'work', tmp_path / 'drive'
    (drive / D.MEMO).mkdir(parents=True)
    (drive / D.MEMO / 'memo.jsonl').write_text('["a", "x"]\n["b", "y"]\n["c", "書きかけ')
    (work / D.MEMO).mkdir(parents=True)
    (work / D.MEMO / 'memo.jsonl').write_text('["a", "x"]\n')
    assert D.restore_memo(str(work), str(drive)) == 1
    assert [json.loads(x)[0] for x in (work / D.MEMO / 'memo.jsonl').read_text().splitlines()] == ['a', 'b']
    monkeypatch.delenv(D.ENV, raising=False)
    assert D.drive_dir() == '' and not D.mirror(str(work), D.MEMO) and not D.restore_ckpt(str(work)) and D.restore_memo(str(work)) == 0
