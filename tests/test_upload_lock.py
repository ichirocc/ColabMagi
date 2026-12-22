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


def _cmd(monkeypatch, cur, *argv):
    """colab_lock.main を偽の札で動かす。戻り値 (終了コード, 書かれた札)。"""
    wrote, state = [], {'cur': cur}

    def write(lock, log_path=None):
        wrote.append(lock)
        state['cur'] = dict(lock, written=time.time())
        return True
    monkeypatch.setattr(L, 'read', lambda strict=False: state['cur'])
    monkeypatch.setattr(L, 'write', write)
    monkeypatch.setattr(L.time, 'sleep', lambda s: None)
    monkeypatch.setattr(sys, 'argv', ['colab_lock.py', *argv])
    return L.main(), wrote


def test_take_and_drop_never_overwrite_the_asr_lock(monkeypatch):
    asr = dict(L.make('asr-colab', 'train'), written=time.time())
    assert _cmd(monkeypatch, asr, 'take', 'upload-1') == (0, [])   # 音声の札はそのまま。翻訳の Colab は音声の札で止まる
    assert _cmd(monkeypatch, asr, 'drop', 'upload-1') == (0, [])


def test_take_and_drop_when_free(monkeypatch):
    rc, wrote = _cmd(monkeypatch, None, 'take', 'upload-1')
    assert rc == 0 and [w['holder'] for w in wrote] == ['upload-1'] and wrote[0]['held']
    rc, wrote = _cmd(monkeypatch, dict(wrote[0], written=time.time()), 'drop', 'upload-1')
    assert rc == 0 and len(wrote) == 1 and not wrote[0]['held']
