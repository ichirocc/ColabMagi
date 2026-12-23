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


BUSY = 'kaggle datasets status 失敗:  Request failed: 429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/x'


def _cli(monkeypatch, answers):
    """kaggle コマンドを偽物に替える。answers = {動作: [返事, …]}（返事が例外なら投げる。最後の返事は繰り返す）。戻り値 = 呼ばれた動作。"""
    called, slept = [], []

    def k(*a):
        called.append(a[1])
        q = answers[a[1]]
        r = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(L, '_k', k)
    monkeypatch.setattr(L, '_ds', lambda: 'u/magi-colab-lock')
    clock = [1000.0]
    monkeypatch.setattr(L.time, 'time', lambda: clock[0])
    monkeypatch.setattr(L.time, 'sleep', lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))
    return called, slept


def test_busy_kaggle_is_not_read_as_a_free_lock(monkeypatch):
    _cli(monkeypatch, {'status': [RuntimeError(BUSY)]})
    try:
        L.read(strict=True)
        assert False, '混雑で読めないのに空きと読んだ'
    except L.LockUnreadable:
        pass
    assert L.read() is None                                       # 厳しく読まないときは、これまでどおり止めない
    _cli(monkeypatch, {'status': [RuntimeError('kaggle datasets status 失敗: 404 Client Error: Not Found')]})
    assert L.read(strict=True) is None                            # 本当に無いときは「札なし」


def test_write_waits_out_a_busy_kaggle_and_never_recreates(monkeypatch):
    called, slept = _cli(monkeypatch, {'status': [RuntimeError(BUSY), 'ready'], 'version': [RuntimeError(BUSY), RuntimeError(BUSY), 'ok']})
    assert L.write(L.make('upload-1', 'upload')) is True
    assert called == ['status', 'status', 'version', 'version', 'version'] and len(slept) == 3
    called, _ = _cli(monkeypatch, {'status': [RuntimeError('404 Not Found')], 'create': ['ok']})
    assert L.write(L.make('upload-1', 'upload')) is True and called == ['status', 'status', 'create']
    called, _ = _cli(monkeypatch, {'status': ['ready'], 'version': [RuntimeError(BUSY)]})
    assert L.write(L.make('upload-1', 'upload')) is False and 'create' not in called and called.count('version') == L.BUSY_TRIES


def test_one_refusal_does_not_mean_the_dataset_is_missing(monkeypatch):
    """在るデータセットの状態を読めないことがあっても、新しい版として書く（2026-12-23 の Colab で、札を 1 回書けなかった）。"""
    missing, exists = RuntimeError('404 Client Error: Not Found'), RuntimeError('The requested slug "magi-colab-lock" is already in use by a dataset.')
    called, _ = _cli(monkeypatch, {'status': [missing, 'ready'], 'version': ['ok']})
    assert L.write(L.make('colab-1', 'cpo')) is True and called == ['status', 'status', 'version']
    called, _ = _cli(monkeypatch, {'status': [missing], 'create': [exists], 'version': ['ok']})
    assert L.write(L.make('colab-1', 'cpo')) is True and called == ['status', 'status', 'create', 'version']
