"""データ取り込みは Colab が終わるまで待ち、取り込み中の札を Colab の開始が待つ。"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import colab_lock as L


def test_wait_free_waits_until_colab_lock_drops():
    now = time.time()
    seq = [L.make('colab-1', 'gate', now), L.make('colab-1', 'gate', now), L.make('colab-1', 'gate', now, held=False)]
    for s in seq[:2]:
        s['written'] = now
    slept = []
    assert L.wait_free(3600, poll_s=1, sleep=slept.append, reader=lambda: seq.pop(0)) is True
    assert len(slept) == 2


def test_wait_free_treats_asr_lock_as_free_and_times_out_on_translation_lock():
    now = time.time()
    asr = dict(L.make('asr-colab', 'train', now), written=now)
    assert L.wait_free(10, poll_s=1, sleep=lambda s: None, reader=lambda: asr) is True
    tr = dict(L.make('colab-2', 'cpo', now), written=now)
    assert L.wait_free(0, poll_s=1, sleep=lambda s: None, reader=lambda: tr) is False

    def bad():
        raise L.LockUnreadable('x')
    assert L.wait_free(0, poll_s=1, sleep=lambda s: None, reader=bad) is False   # 読めない = 使用中


def test_upload_lock_is_recognised():
    up = dict(L.make('upload-123', 'upload', ttl_s=L.UPLOAD_TTL_S), written=time.time())
    assert L.is_upload(up) and L.is_held(up) and not L.is_asr(up)
    assert not L.is_upload(L.make('colab-1', 'gate')) and not L.is_upload(None)
