"""Colab と Kaggle の共存: 札（期限つき）・途中で切れたときの続き・次のラウンドの規則。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
import colab_lock as L  # noqa: E402
import colab_run as C  # noqa: E402
import reboot_v2_pipeline as P  # noqa: E402


def test_lock_is_held_only_until_expiry():
    lk = L.make('colab-1', 'cpo,loop,gate', now=1000.0, ttl_s=100)
    assert L.is_held(lk, now=1050.0)
    assert not L.is_held(lk, now=1101.0)           # Colab が突然切れても期限で無効になる
    assert not L.is_held(L.make('colab-1', '', now=1000.0, held=False), now=1001.0)
    assert not L.is_held(None) and not L.is_held({})


def test_resume_queue_continues_same_request_only(tmp_path):
    now = 1_000_000.0
    m = {'requested': 'cpo,loop,gate', 'rest': ['loop', 'gate'], 'ts': now - 3600}
    assert C.resume_queue('cpo,loop,gate', {}, now) == ['cpo', 'loop', 'gate']
    assert C.resume_queue('cpo,loop,gate', m, now) == ['loop', 'gate']
    assert C.resume_queue('gate', m, now) == ['gate']
    assert C.resume_queue('cpo,loop,gate', dict(m, rest=[]), now) == ['cpo', 'loop', 'gate']
    assert C.resume_queue('cpo,loop,gate', dict(m, ts=now - 25 * 3600), now) == ['cpo', 'loop', 'gate']  # 古い印では再開しない
    assert C.resume_queue('cpo,loop,gate', {'requested': 'cpo,loop,gate', 'rest': ['gate']}, now) == ['cpo', 'loop', 'gate']
    C.write_mark(str(tmp_path), {'requested': 'gate', 'rest': []})
    assert C.read_mark(str(tmp_path))['requested'] == 'gate' and C.read_mark(str(tmp_path / 'none')) == {}


def test_next_round_follows_actions_rule():
    assert C.next_stages(['gate'], {'done': ['gate'], 'next_round': True}, 0) == 'cpo,loop,gate'
    assert C.next_stages(['gate'], {'done': ['gate'], 'next_round': False}, 0) == ''
    assert C.next_stages(['gate'], {'done': ['gate'], 'next_round': True}, 1) == ''


def test_unmeasured_semantic_blocks_only_when_required(monkeypatch):
    gate = {'semantic': {}}
    res = {'comet': None, 'judge': None, 'errors': ['x']}
    monkeypatch.delenv('MAGI_SEMANTIC_REQUIRED', raising=False)
    assert P._semantic_guards(res, gate)['ok']                 # Kaggle: 未測定は止めない（従来どおり）
    monkeypatch.setenv('MAGI_SEMANTIC_REQUIRED', '1')
    assert not P._semantic_guards(res, gate)['ok']             # Colab: 未測定なら合格にしない


def test_translate_restores_padding_side_on_error():
    import pytest
    pytest.importorskip("torch")
    class Tok:
        padding_side = 'right'
        seen = []

        def __call__(self, *a, **k):
            self.seen.append(self.padding_side)
            raise RuntimeError('CUDA out of memory')

    class Model:
        device = 'cpu'
        config = type('C', (), {})()

        def eval(self):
            return self

    tok = Tok()
    try:
        P._translate_batched_safe(Model(), tok, ['x'], [0], init_bs=1)
    except RuntimeError:
        pass
    assert tok.seen == ['left'] and tok.padding_side == 'right'


def test_pull_waits_until_new_version_is_ready(monkeypatch):
    import store as S
    seq = iter(['pending', 'Pending', 'ready'])
    calls = []
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    monkeypatch.setattr(S, '_kaggle', lambda *a: (calls.append(a), next(seq))[1])
    assert S.wait_ready(sleep=lambda s: None) is True and len(calls) == 3

    def boom(*a):
        raise RuntimeError('x')
    monkeypatch.setattr(S, '_kaggle', boom)
    assert S.wait_ready(sleep=lambda s: None) is False   # 状態が読めないときは止めない


# ---- ログのファイル渡し（Colab → 非公開の置き場 → 暗号化して受け取り） ----

def _fake_lock_ds(tmp_path, monkeypatch, exists=True, fail_download=0):
    """札のデータセットの偽物。version/create でフォルダの中身を保存し、download -f で返す。"""
    import shutil as _sh
    import store as S
    remote = tmp_path / 'lockds'
    calls = []
    state = {'exists': exists, 'fail': fail_download}

    def fake(*args, **kw):
        calls.append(args[:2])
        if args[:2] == ('datasets', 'status'):
            if not state['exists']:
                raise RuntimeError('404 - Not Found')
            return 'ready'
        if args[:2] in (('datasets', 'version'), ('datasets', 'create')):
            if args[1] == 'version' and not state['exists']:
                raise RuntimeError('404')
            src = args[args.index('-p') + 1]
            _sh.rmtree(remote, ignore_errors=True)
            _sh.copytree(src, remote)
            state['exists'] = True
            return ''
        if args[:2] == ('datasets', 'download'):
            if state['fail'] > 0:
                state['fail'] -= 1
                raise RuntimeError('500')
            name, dst = args[args.index('-f') + 1], args[args.index('-p') + 1]
            if (remote / name).is_file():
                _sh.copy2(remote / name, os.path.join(dst, name))
            return ''
        return ''
    monkeypatch.setattr(S, '_kaggle', fake)
    monkeypatch.setenv('KAGGLE_USERNAME', 'me')
    monkeypatch.setattr(L.time, 'sleep', lambda s: None)
    return remote, calls, state


def test_compact_log_keeps_last_line_of_each_progress_bar():
    raw = ('start\n'
           'Loading weights:   0%|          | 0/163 [00:00<?, ?it/s]\rLoading weights:  50%|█████     | 81/163 [00:01<00:01]\r'
           'Loading weights: 100%|██████████| 163/163 [00:05<00:00, 28.51it/s]\n'
           'Map:   0%|          | 0/511 [00:00<?, ? examples/s]\nMap: 100%|██████████| 511/511 [00:01<00:00]\n'
           "{'loss': '0.71', 'epoch': 1}\n"
           '  4%|▍         | 10/250 [00:45<17:58,  4.49s/it]\n\n  8%|▊         | 20/250 [01:30<17:10,  4.48s/it]\n'
           '正解率 87.5% → 89.5%\nend')
    out = L.compact_log(raw).split('\n')
    assert out == ['start', 'Loading weights: 100%|██████████| 163/163 [00:05<00:00, 28.51it/s]',
                   'Map: 100%|██████████| 511/511 [00:01<00:00]', "{'loss': '0.71', 'epoch': 1}",
                   '  8%|▊         | 20/250 [01:30<17:10,  4.48s/it]', '正解率 87.5% → 89.5%', 'end']
    big = '\n'.join(f'行 {i} ' + 'あ' * 50 for i in range(4000))
    small = L.compact_log(big, max_bytes=20_000)
    assert len(small.encode('utf-8')) < 21_000 and small.startswith('行 0 ') and small.rstrip().endswith('あ') and '中略' in small
    assert '行 3999 ' in small   # 末尾（いまの進み具合）は必ず残る


def test_lock_write_carries_log_copy_and_read_back(tmp_path, monkeypatch):
    remote, calls, _ = _fake_lock_ds(tmp_path, monkeypatch, exists=False)
    assert L.read() is None and L.read(strict=True) is None      # データセットがまだ無い = 札なし
    log = tmp_path / 'run.txt'
    log.write_text('a\n 10%|█         | 1/10 [00:01<00:09]\n 20%|██        | 2/10 [00:02<00:08]\nb\n', encoding='utf-8')
    lk = dict(L.make('colab-1', 'cpo,loop,gate'), stage_now='cpo', done=[])
    assert L.write(lk, log_path=str(log))                         # 無ければ作る
    assert ('datasets', 'create') in calls
    got = L.read(strict=True)
    assert L.is_held(got) and got['stage_now'] == 'cpo' and got['log_lines'] == 4 and got['log_updated'] > 0
    assert (remote / L.LOG_FILE).read_text(encoding='utf-8') == 'a\n 20%|██        | 2/10 [00:02<00:08]\nb\n'
    assert L.write(L.make('colab-1', '', held=False), log_path=str(tmp_path / 'none.txt'))   # ログが無くても札は書ける
    assert not L.is_held(L.read()) and ('datasets', 'version') in calls
    d = L.describe(got)
    assert '使用中' in d and 'cpo' in d and 'ログ: 4 行' in d and 'a\n' not in d   # 表示に本文は含めない


def test_check_does_not_call_unreadable_lock_free(tmp_path, monkeypatch, capsys):
    remote, calls, state = _fake_lock_ds(tmp_path, monkeypatch, exists=False)
    assert L.write(L.make('colab-1', 'cpo'))
    state['fail'] = 2
    assert L.is_held(L.read(strict=True))          # 取得の一時的な失敗は取り直す
    state['fail'] = 99
    assert L.read() is None                         # 既定は従来どおり（Colab 開始時の表示用）
    monkeypatch.setattr(sys, 'argv', ['colab_lock.py', 'check'])
    assert L.main() == L.BUSY_RC                    # 起動前の確認は「読めない = 空き」としない
    state['fail'] = 0
    assert L.main() == L.BUSY_RC                    # 使用中
    assert L.write(L.make('colab-1', '', held=False))
    assert L.main() == 0


def test_kaggle_cli_timeout_becomes_runtime_error(monkeypatch):
    import subprocess
    import store as S

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k.get('timeout'))
    monkeypatch.setenv('KAGGLE_API_TOKEN', 'x')
    monkeypatch.setattr(S.subprocess, 'run', slow)
    try:
        S._kaggle('datasets', 'status', 'u/x', timeout=1)
        raise AssertionError('例外になるはず')
    except RuntimeError as e:
        assert '終わりませんでした' in str(e)


def test_tee_writes_screen_and_log(tmp_path):
    import io
    scr = io.StringIO()
    t = C._Tee(scr, str(tmp_path / 'l.txt'))
    t.write('x\n'); t.flush()
    assert scr.getvalue() == 'x\n' and (tmp_path / 'l.txt').read_text(encoding='utf-8') == 'x\n'   # flush 済み = 写しが途中まで読める


def test_fetch_drop_encrypts_only_for_the_requester(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip('cryptography')
    import base64
    import io
    import tarfile
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
    import fetch_drop as F
    import store as S
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from drop_decrypt import decrypt
    remote, calls, _ = _fake_lock_ds(tmp_path, monkeypatch, exists=False)
    log = tmp_path / 'run.txt'
    log.write_text('こんにちは\n', encoding='utf-8')
    assert L.write(L.make('colab-1', 'gate'), log_path=str(log))
    # magi-store の偽物（store.pack に 3 ファイル）
    pack = tmp_path / 'store.pack'
    with tarfile.open(pack, 'w') as t:
        for name, body in (('logs/a_colab.txt', b'LOG-A'), ('stat_eval_2000_reboot_v2.json', b'{}'), ('adapter_reboot_v2/w.bin', b'W' * 100)):
            ti = tarfile.TarInfo(name); ti.size = len(body); ti.mtime = 1_800_000_000
            t.addfile(ti, io.BytesIO(body))
    lock_fake = S._kaggle

    def fake(*args, **kw):
        if args[:2] == ('datasets', 'download') and S.PACK in args:
            import shutil as _sh
            _sh.copy2(pack, os.path.join(args[args.index('-p') + 1], S.PACK))
            return ''
        return lock_fake(*args, **kw)
    monkeypatch.setattr(S, '_kaggle', fake)
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_pem = priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    priv_pem = priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    pub_der = priv.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    key_b64 = base64.urlsafe_b64encode(pub_der).decode().rstrip('=')
    assert F.key_to_pem(key_b64) == pub_pem
    monkeypatch.setenv('FETCH_KEY', key_b64)
    monkeypatch.setenv('FETCH_FILES', 'logs/ stat_eval')
    out = tmp_path / 'drop.bin'
    monkeypatch.setattr(sys, 'argv', ['fetch_drop.py', str(out)])
    assert F.main() == 0
    blob = out.read_bytes()
    assert b'LOG-A' not in blob and 'こんにちは'.encode() not in blob          # 置かれるのは暗号文だけ
    with tarfile.open(fileobj=io.BytesIO(decrypt(blob, priv_pem))) as t:
        got = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    assert got['colab/colab_log.txt'].decode() == 'こんにちは\n' and b'"held": true' in got['colab/lock.json']
    assert got['store/logs/a_colab.txt'] == b'LOG-A' and 'store/adapter_reboot_v2/w.bin' not in got
    assert b'adapter_reboot_v2/w.bin\t100\t' in got['store/_listing.tsv']                  # 一覧には全ファイル
    assert F.branch_for(key_b64).startswith('log-drop-') and F.branch_for(key_b64) == F.branch_for(key_b64 + '\n')
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    try:
        decrypt(blob, other)
        raise AssertionError('別の鍵で復号できてはいけない')
    except ValueError:
        pass


def test_fetch_pick_members_respects_size_limit():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
    import tarfile
    import fetch_drop as F

    def mk(name, size, mtime):
        ti = tarfile.TarInfo(name); ti.size = size; ti.mtime = mtime
        return ti
    ms = [mk('logs/old.txt', 60, 1), mk('logs/new.txt', 60, 2), mk('x/y.bin', 5, 3)]
    take, skipped = F.pick_members(ms, ['logs/'], max_total=100)
    assert [m.name for m in take] == ['logs/new.txt'] and [m.name for m in skipped] == ['logs/old.txt']   # 新しい方を優先


def test_colab_main_publishes_log_and_releases_lock(tmp_path, monkeypatch, capsys):
    """通し: 2 ステージを動かし、札＋ログの写しが開始時・ステージの変わり目・終了時に置かれ、最後に札が下りる。"""
    import json as _json
    import store as S
    remote, calls, _ = _fake_lock_ds(tmp_path, monkeypatch, exists=False)
    published = []
    real_write = L.write

    def spy_write(lock, log_path=None):
        ok = real_write(lock, log_path=log_path)
        published.append(_json.loads((remote / L.LOCK_FILE).read_text(encoding='utf-8')))
        return ok
    monkeypatch.setattr(L, 'write', spy_write)
    monkeypatch.setattr(C, '_gpu_count', lambda: 1)
    monkeypatch.setattr(C, '_kaggle_busy', lambda: '')
    monkeypatch.setattr(S, 'pull', lambda work: None)
    pushed = []
    monkeypatch.setattr(S, 'push', lambda work, msg, **k: pushed.append(msg))
    seen_marks = []

    def fake_tee(cmd, env):
        st = cmd[cmd.index('--stage') + 1]
        seen_marks.append(_json.loads(env['MAGI_CHAIN_MARK']))
        print(f'[{st}] 学習中 …')
        res = {'done': [st], 'next_round': False}
        _json.dump(res, open(cmd[cmd.index('--result-json') + 1], 'w'))
        return 0
    monkeypatch.setattr(C, '_tee', fake_tee)
    monkeypatch.setattr(sys, 'argv', ['colab_run.py', '--stages', 'loop,gate', '--root', str(tmp_path / 'magi'), '--skip-pip'])
    assert C.main() == 0
    assert sys.stdout is not None and not isinstance(sys.stdout, C._Tee)          # 画面出力を元に戻している
    last = published[-1]
    assert last['held'] is False and last['done'] == ['loop', 'gate']              # 札は下りている
    assert published[0]['held'] is True and published[0]['stages'] == 'loop,gate'
    log = (remote / L.LOG_FILE).read_text(encoding='utf-8')
    for want in ('🕒 開始', '▶️ ステージ loop', '[loop] 学習中', 'RESULT', '▶️ ステージ gate', '🕒 終了'):
        assert want in log, want                                                    # このスクリプト自身の案内もログに残る
    assert [m['rest'] for m in seen_marks] == [['gate'], []] and pushed and 'loop,gate' in pushed[-1]
    logs = list((tmp_path / 'magi' / 'work' / 'logs').glob('*_colab-loop-gate_*.txt'))
    assert len(logs) == 1                                                           # 保管場所の logs/ にも全文を残す


def test_colab_main_records_interrupt_and_releases_lock(tmp_path, monkeypatch, capsys):
    import store as S
    remote, calls, _ = _fake_lock_ds(tmp_path, monkeypatch, exists=False)
    monkeypatch.setattr(C, '_gpu_count', lambda: 1)
    monkeypatch.setattr(C, '_kaggle_busy', lambda: '')
    monkeypatch.setattr(S, 'pull', lambda work: None)

    def stop(cmd, env):
        raise KeyboardInterrupt()
    monkeypatch.setattr(C, '_tee', stop)
    monkeypatch.setattr(sys, 'argv', ['colab_run.py', '--stages', 'cpo', '--root', str(tmp_path / 'magi'), '--skip-pip'])
    try:
        C.main()
        raise AssertionError('中断は呼び出し元に伝わるはず')
    except KeyboardInterrupt:
        pass
    import json as _json
    assert _json.loads((remote / L.LOCK_FILE).read_text(encoding='utf-8'))['held'] is False
    assert '⏹️ 中断: KeyboardInterrupt' in (remote / L.LOG_FILE).read_text(encoding='utf-8')
