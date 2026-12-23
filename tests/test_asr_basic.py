"""ASR（ネパール語）の CPU だけで確かめられる部分: 正規化・CER・重要語・音響シミュレーターの安全条件。"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import textnorm  # noqa: E402


def test_normalize():
    assert textnorm.normalize('म १२ बजे आउँछु।  ठीक छ?') == 'म १२ बजे आउँछु ठीक छ'
    assert textnorm.normalize('3 जना') == '३ जना'


def test_cer():
    assert textnorm.cer_counts('अब', 'अब') == (0, 2)
    assert textnorm.cer_counts('अब', '') == (2, 2)
    assert textnorm.cer_counts('', 'क') == (1, 0)


def test_term_hits_variants():
    hits = dict(textnorm.term_hits('ह्वीलचेयरमा बस्नुहोस्', 'ह्विलचेयरमा बस'))
    assert hits['ह्विलचेयर'] is True
    assert dict(textnorm.term_hits('बेडमा', 'खाटमा'))['बेड'] is False


def test_augment_safety():
    np = pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    from asr import augment
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        augment.change_speed(np.zeros(16000, np.float32), 12.0)  # 極端な倍速は禁止（§3.1）
    x = (np.sin(np.arange(16000 * 11) / 10) * 0.3).astype(np.float32)
    for _ in range(30):
        y = augment.simulate(x, rng)
        assert len(y) <= 12 * 16000 and np.max(np.abs(y)) <= 0.99 + 1e-6
    s = augment.silence_chunk(rng, 2.0)
    assert len(s) == 32000
    lv = [np.max(np.abs(augment.change_volume(x, rng))) / 0.3 for _ in range(300)]     # 音量の揺らし: −35〜+5 dB、割れない
    assert 10 ** (-35 / 20) * 0.99 < min(lv) < 0.03 and 1.5 < max(lv) < 10 ** (5 / 20) * 1.01
    assert np.max(np.abs(augment.change_volume(x * 3.3, rng, (5.0, 5.0)))) <= 0.99 + 1e-6


# ---- 保管場所の巻き戻り防止・受け渡し（kaggle_asr / handoff）----
def _mk_store(d, gs=None, paused=None, data_id='D1', ckpt=True, gen=None, extra_state=None):
    import json as _j
    os.makedirs(f'{d}/state', exist_ok=True)
    if ckpt:
        open(f'{d}/state/last.ckpt', 'wb').write(b'x' * 10)
    if gs is not None:
        _j.dump({'gs': gs}, open(f'{d}/state/train_state.json', 'w'))
    if paused is not None:
        open(f'{d}/state/PAUSED', 'w').write(str(paused))
    open(f'{d}/state/DATA_ID', 'w').write(data_id)
    if gen is not None:
        open(f'{d}/STORE_GEN', 'w').write(str(gen))
    for name in (extra_state or []):
        os.makedirs(f'{d}/{name}', exist_ok=True)
    open(f'{d}/STORE_ID', 'w').write('magi-asr-store')


def _pack(d, out):
    import tarfile
    with tarfile.open(out, 'w') as t:
        t.add(d, arcname='.')
    return out


def test_store_guard(tmp_path):
    import json as _j
    from asr import kaggle_asr as k
    os.environ.setdefault('KAGGLE_USERNAME', 'u')
    # 今の保管場所（12-21 時点と同じ形: 世代番号なし・PAUSED に 17317）
    cur_d = str(tmp_path / 'cur'); _mk_store(cur_d, paused=17317)
    cur_pack = _pack(cur_d, str(tmp_path / 'cur.pack'))
    info = k.pack_info(cur_pack)
    assert info['gen'] == 0 and info['progress']['state']['gs'] == 17317 and info['progress']['state']['has_ckpt']
    assert info['progress'] == k.progress_all(cur_d)  # 展開せずに読んだ結果 == 展開して読んだ結果

    def out_dir(name, started, gs, with_id=True):
        o = str(tmp_path / name); s = f'{o}/store'
        _mk_store(s, gs=gs, gen=(started or {}).get('gen', 0) + 1)
        if not with_id:
            os.remove(f'{s}/STORE_ID')
        if started is not None:
            _j.dump(started, open(f'{s}/PREV.json', 'w'))
        _j.dump({'ok': True, 'status': 'paused'}, open(f'{o}/result.json', 'w'))
        open(f'{o}/magi-asr-ne-gpu.log', 'w').write(_j.dumps([{'stream_name': 'stdout', 'time': 1, 'data': 'hello\n'}]))
        return o

    # 1) 続きから始めた実行 → 置き換えてよい。実行ログも保管場所に入る
    good = out_dir('good', {'gen': 0, 'progress': info['progress']}, 20000)
    r = k.collect(good, str(tmp_path / 's1'), cur_pack, 'r1')
    assert r.get('store_ready') and not r.get('store_refused')
    new_info = k.pack_info(str(tmp_path / 's1' / 'asr_store.pack'))
    assert new_info['gen'] == 1 and new_info['progress']['state']['gs'] == 20000
    import tarfile
    names = tarfile.open(str(tmp_path / 's1' / 'asr_store.pack')).getnames()
    assert any('logs/' in n and n.endswith('_r1_gpu.log.gz') for n in names)
    # 2) 保管場所が読めないまま最初から学習した実行（開始時は空）→ 置き換えない
    bad = out_dir('bad', {'gen': 0, 'progress': {}}, 300)
    r = k.collect(bad, str(tmp_path / 's2'), cur_pack, 'r2')
    assert r.get('store_refused') and not r.get('store_ready') and not os.path.exists(tmp_path / 's2' / 'asr_store.pack')
    # 3) 古い世代から始めた実行（別の実行が先に保存した）→ 置き換えない
    stale = out_dir('stale', {'gen': 0, 'progress': info['progress']}, 19000)
    r = k.collect(stale, str(tmp_path / 's3'), str(tmp_path / 's1' / 'asr_store.pack'), 'r3')
    assert r.get('store_refused')
    # 4) 開始時の記録（PREV.json）が無い古い形の出力 → 今の保管場所に学習があるなら置き換えない
    legacy = out_dir('legacy', None, 500)
    assert k.collect(legacy, str(tmp_path / 's4'), cur_pack, 'r4').get('store_refused')
    # 5) 保管場所がまだ無い（最初の 1 回）→ そのまま保存
    first = out_dir('first', {'gen': 0, 'progress': {}}, 100)
    assert k.collect(first, str(tmp_path / 's5'), '', 'r5').get('store_ready')
    # 6) 学習の前に失敗して STORE_ID が無い → 何も保存しない
    nid = out_dir('noid', {'gen': 0, 'progress': info['progress']}, 17317, with_id=False)
    r = k.collect(nid, str(tmp_path / 's6'), cur_pack, 'r6')
    assert not r.get('store_ready') and not r.get('store_refused')
    # 7) 空の state フォルダが増えただけなら食い違いにしない / データが変わっていたら食い違い
    assert k.guard_store({'gen': 2, 'progress': {'state': {'gs': 5, 'data_id': 'a', 'has_ckpt': True}}},
                         {'gen': 2, 'progress': {'state': {'gs': 5, 'data_id': 'a', 'has_ckpt': True},
                                                 'state_s3': {'gs': -1, 'data_id': '', 'has_ckpt': False}}}) == ''
    assert k.guard_store({'gen': 2, 'progress': {'state': {'gs': 5, 'data_id': 'a', 'has_ckpt': True}}},
                         {'gen': 2, 'progress': {'state': {'gs': 5, 'data_id': 'b', 'has_ckpt': True}}}) != ''


def test_kernel_entries_compile(tmp_path):
    from asr import kaggle_asr as k
    os.environ.setdefault('KAGGLE_USERNAME', 'u')
    for name, make in (('data', lambda d: k.data_kernel(d, 'abc')), ('gpu', lambda d: k.gpu_kernel(d, 'abc', True, 3.0)),
                       ('gpu0', lambda d: k.gpu_kernel(d, 'abc', False, 3.0)),
                       ('cpu', lambda d: k.cpu_kernel(d, 'abc', 'last', ['--train-sample', '10']))):
        d = str(tmp_path / name)
        make(d)
        src = open(f'{d}/entry.py', encoding='utf-8').read()
        compile(src, name, 'exec')
        assert '__' not in ''.join(w for w in src.split() if w.startswith('__') and w.endswith('__') and w.isupper()), name
        assert 'def progress_all' in src
    assert 'EXPECT_STORE = True' in open(tmp_path / 'gpu' / 'entry.py', encoding='utf-8').read()
    assert 'EXPECT_STORE = False' in open(tmp_path / 'gpu0' / 'entry.py', encoding='utf-8').read()
    import json as _j
    assert _j.load(open(tmp_path / 'cpu' / 'kernel-metadata.json'))['enable_gpu'] is False


def test_bundle_hides_confirm(tmp_path):
    import json as _j
    from asr import kaggle_asr as k, textnorm as tn
    cpu = tmp_path / 'cpu'; (cpu / 'mine').mkdir(parents=True)
    _j.dump({'sets': {'eval_confirm': {'n': 2, 'cer': 0.5}}}, open(cpu / 'mine' / 'summary.json', 'w'))
    _j.dump({'eval_explore': {'per': [{'ref': 'क', 'hyp': 'ख'}]}}, open(cpu / 'mine' / 'mine_explore.json', 'w'))
    _j.dump({'eval_confirm': {'per': [{'ref': 'SECRET-REF', 'hyp': 'x'}]}}, open(cpu / 'mine' / 'confirm_private.json', 'w'))
    _j.dump({'ok': True}, open(cpu / 'result.json', 'w'))
    open(cpu / 'k.log', 'w').write(_j.dumps([{'data': 'line1\n'}, {'data': 'æ\x97¥æ\x9c¬\n'}]))
    data = tmp_path / 'data'; data.mkdir()
    refs = ['वाक्य %d' % i for i in range(40)]
    _j.dump({'eval_confirm': {'cer': 0.1, 'per': [{'ref': 'SECRET-REF', 'hyp': 'y'}]},
             'eval_silence': {'hallucination_rate': 0.1, 'per': [{'ref': '', 'hyp': 'SECRET-SIL'}]},
             'eval_care': {'cer': 0.2, 'per': [{'ref': r, 'hyp': r} for r in refs]},
             'eval_explore': {'cer': 0.3, 'per': [{'ref': 'खुला', 'hyp': 'खुला'}]}},
            open(data / 'baseline_indicconformer_ne.json', 'w'), ensure_ascii=False)
    dst = tmp_path / 'b'
    made = k.bundle(str(dst), cpu_out=str(cpu), data_out=str(data))
    assert 'cpu/mine/summary.json' in made and 'cpu/mine/mine_explore.json' in made and 'cpu/kernel.log' in made
    assert not any('confirm_private' in m for m in made)
    blob = ''.join(open(dst / m, encoding='utf-8').read() for m in made)
    assert 'SECRET-REF' not in blob and 'SECRET-SIL' not in blob and '日本' in blob
    base = _j.load(open(dst / 'data' / 'baseline_indicconformer_ne.json', encoding='utf-8'))
    kept = [p['ref'] for p in base['eval_care']['per']]
    assert 0 < len(kept) < 40 and all(tn.care_side(r) == 'explore' for r in kept)
    assert base['eval_confirm'] == {'cer': 0.1} and base['eval_explore']['per']


def test_handoff_roundtrip(tmp_path):
    pytest.importorskip('cryptography')
    from asr import handoff as h
    priv, pub = str(tmp_path / 'priv.pem'), str(tmp_path / 'pub.pem')
    h.keygen(priv, pub)
    src = tmp_path / 'src'; (src / 'a').mkdir(parents=True)
    (src / 'a' / 'x.txt').write_text('नमस्ते こんにちは', encoding='utf-8')
    (src / 'y.bin').write_bytes(bytes(range(256)) * 100)
    blob = h.encrypt(open(pub, 'rb').read(), h.tar_dir(str(src)))
    assert blob.startswith(b'MAGIDROP1\n') and 'नमस्ते'.encode() not in blob
    out = tmp_path / 'out'
    h.untar_to(h.decrypt(open(priv, 'rb').read(), blob), str(out))
    assert (out / 'a' / 'x.txt').read_text(encoding='utf-8') == 'नमस्ते こんにちは'
    assert (out / 'y.bin').read_bytes() == bytes(range(256)) * 100
    bad = bytearray(blob); bad[-5] ^= 1
    with pytest.raises(Exception):
        h.decrypt(open(priv, 'rb').read(), bytes(bad))


def test_colab_coexist(tmp_path, monkeypatch):
    """Colab と Kaggle の共立: 札の期限、ドライブの途中経過が「今の保管場所の続き」のときだけ使うこと、写しの規則。"""
    import json, os, time, zipfile
    from asr import colab_asr as ca
    now = 1_000_000.0
    assert not ca.is_held(None, now) and not ca.is_held({'held': False, 'until': now + 9}, now)
    assert ca.is_held({'held': True, 'until': now + 60, 'written': now - 60}, now)
    assert not ca.is_held({'held': True, 'until': now - 1, 'written': now - 60}, now)            # 期限切れ
    assert not ca.is_held({'held': True, 'until': now + 600, 'written': now - 36 * 60}, now)     # 更新が止まった＝切れた
    cur = {'gen': 3, 'progress': {'state': {'gs': 100, 'data_id': 'd', 'has_ckpt': True}}}
    ds = tmp_path / 'drive'; (ds / 'state').mkdir(parents=True)
    assert not ca.lineage_ok(str(ds), cur)                                                       # 何も無い
    json.dump({'gen': 3, 'progress': cur['progress']}, open(ds / 'LINEAGE.json', 'w'))
    open(ds / 'state' / 'last.ckpt', 'wb').write(b'broken')
    assert not ca.lineage_ok(str(ds), cur)                                                       # 写しかけの重み
    with zipfile.ZipFile(ds / 'state' / 'last.ckpt', 'w') as z:
        z.writestr('a', 'b')
    assert ca.lineage_ok(str(ds), cur)
    assert not ca.lineage_ok(str(ds), dict(cur, gen=4))                                          # Kaggle 側が先に進んだ
    assert not ca.lineage_ok(str(ds), {'gen': 3, 'progress': {'state': {'gs': 200, 'data_id': 'd', 'has_ckpt': True}}})
    so = tmp_path / 'out'; (so / 'state').mkdir(parents=True)
    open(so / 'state' / 'last.ckpt', 'wb').write(b'x' * 10)
    open(so / 'state' / 'train_state.json', 'w').write('{"gs": 5}')
    open(so / 'state' / 'PAUSED', 'w').write('5')
    dd = tmp_path / 'd2'; seen = {}
    monkeypatch.setattr(ca, 'LOCAL_KEEP_GB', 0)                                                   # 試験の機械はディスクが狭い
    open(so / 'state' / 'last.ckpt.tmp', 'wb').write(b'x')                                       # 学習側の書きかけは写さない
    (dd / 'state').mkdir(parents=True)
    open(dd / 'state' / 'layers6_last.ckpt', 'wb').write(b'x')                                   # 役目を終えた出発点は中身を空にする
    assert ca.mirror_to_drive(str(so), str(dd), seen) == 0                                       # 塊を開いている途中の重み → 記録も写さない
    def weights(p, n, at):
        with zipfile.ZipFile(p, 'w') as z:
            z.writestr('gs', str(n)); z.writestr('w', b'x' * 60_000_000)
        os.utime(p, (at, at))
    weights(so / 'state' / 'last.ckpt', 5, 1000)
    assert ca.mirror_to_drive(str(so), str(dd), seen) == 3
    assert sorted(os.listdir(dd / 'state')) == ['PAUSED', 'last.ckpt', 'layers6_last.ckpt', 'train_state.json']
    assert os.path.getsize(dd / 'state' / 'layers6_last.ckpt') == 0
    assert ca.mirror_to_drive(str(so), str(dd), seen) == 0
    os.remove(so / 'state' / 'PAUSED')
    # 再開用の重みは 2 つの置き場に交互に。書きかけのほうは使わない
    gs = lambda f: int(zipfile.ZipFile(f).read('gs'))
    last = str(dd / 'state' / 'last.ckpt')
    os.utime(last, (1000, 1000))
    weights(so / 'state' / 'last.ckpt', 6, 2000)
    ca.mirror_to_drive(str(so), str(dd), seen)
    assert not (dd / 'state' / 'PAUSED').exists()
    assert (gs(last), gs(last + '.b')) == (5, 6) and ca.newest(last) == last + '.b'
    ino = os.stat(last).st_ino
    weights(so / 'state' / 'last.ckpt', 7, 3000)
    ca.mirror_to_drive(str(so), str(dd), seen)
    assert (gs(last), gs(last + '.b')) == (7, 6) and ca.newest(last) == last
    assert os.stat(last).st_ino == ino                                                           # 上書き（入れ替えると古いほうがゴミ箱に残る）
    open(last, 'r+b').truncate(1000)
    assert ca.newest(last) == last + '.b'
    # ドライブの空きが無い: 重みも、その記録も写さない（記録だけ新しいと、古い重みを新しいと思って使ってしまう）
    monkeypatch.setattr(ca.shutil, 'disk_usage', lambda p: type('U', (), {'free': 0 if str(p).startswith(str(dd)) else 1e12})())
    weights(so / 'state' / 'last.ckpt', 8, 4000)
    open(so / 'state' / 'train_state.json', 'w').write('{"gs": 888}')
    ca.mirror_to_drive(str(so), str(dd), seen)
    assert '888' not in open(dd / 'state' / 'train_state.json').read()
    ca.empty(str(dd))                                                                            # 片付け: 大きいファイルは残して中身だけ空に
    assert os.path.getsize(last) == 0 and not (dd / 'state' / 'train_state.json').exists() and not ca.newest(last)
    assert 'wer:3' not in ca.key_lines('x wer:319] WER reference:abc\n10:00 📈 epoch 0 step 5\n') and '📈' in ca.key_lines('10:00 📈 epoch')


def test_write_pack(tmp_path):
    """保管場所の塊: 書きかけと役目を終えた出発点は入れない。free=True は入れたものから消す（中身は同じ）。"""
    import tarfile
    from asr import kaggle_asr as ka
    def build(name, with_last=True):
        src = tmp_path / name
        (src / 'state').mkdir(parents=True); (src / 'adopted').mkdir()
        (src / 'STORE_GEN').write_text('7')
        (src / 'state' / 'train_state.json').write_text('{"gs": 5}')
        (src / 'state' / 'layers12_last.ckpt').write_bytes(b'old')
        (src / 'state' / 'last.ckpt.tmp').write_bytes(b'part')
        if with_last:
            (src / 'state' / 'last.ckpt').write_bytes(b'new')
        return src
    for free in (False, True):
        src = build(f's{free}')
        ka.write_pack(str(src), str(tmp_path / f'{free}.pack'), free)
        names = sorted(m.name.lstrip('./') for m in tarfile.open(tmp_path / f'{free}.pack') if m.isfile())
        assert names == ['STORE_GEN', 'state/last.ckpt', 'state/train_state.json']
        info = ka.pack_info(str(tmp_path / f'{free}.pack'))
        assert info['gen'] == 7 and info['progress']['state']['has_ckpt'] and info['progress']['state']['gs'] == 5
        assert (src / 'state' / 'last.ckpt').exists() is (not free)
    src = build('nolast', with_last=False)  # 層を増やした直後に切れた: 出発点だけが頼り → 残す
    ka.write_pack(str(src), str(tmp_path / 'n.pack'))
    assert any(m.name.endswith('layers12_last.ckpt') for m in tarfile.open(tmp_path / 'n.pack'))


def test_colab_takes_turns(tmp_path, monkeypatch):
    """共通の札: 翻訳と取り込みの札は書き換えない。続けて始めるときは、終わった翻訳の札（--after）を空きとみなす。"""
    import json, os, shutil, time
    from asr import colab_asr as ca
    box = tmp_path / 'ds'; box.mkdir()                                                            # 偽の Kaggle（データセット 1 つ = フォルダ 1 つ）

    def kaggle(*a, **k):
        p = a[a.index('-p') + 1] if '-p' in a else ''
        if a[1] == 'list':
            return 0, '\n'.join(f'u/{d},x' for d in os.listdir(box))
        if a[1] == 'download':
            shutil.copytree(box / a[2].split('/')[1], p, dirs_exist_ok=True)
        else:
            shutil.rmtree(box / json.load(open(p + '/dataset-metadata.json'))['id'].split('/')[1], ignore_errors=True)
            shutil.copytree(p, box / json.load(open(p + '/dataset-metadata.json'))['id'].split('/')[1])
        return 0, ''
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    monkeypatch.setattr(ca.ka, '_kaggle', kaggle)
    monkeypatch.setattr(ca, 'ME', str(tmp_path / 'me'))
    monkeypatch.setattr(ca, 'ALIVE', str(tmp_path / 'alive.json'))

    def lock(slug, holder, **k):
        (box / slug).mkdir(exist_ok=True)
        json.dump(dict({'held': True, 'holder': holder, 'written': time.time(), 'until': time.time() + 999}, **k), open(box / slug / 'lock.json', 'w'))
        json.dump({'id': f'u/{slug}'}, open(box / slug / 'dataset-metadata.json', 'w'))
    now = lambda slug: json.load(open(box / slug / 'lock.json'))
    lock(ca.SHARED_SLUG, 'colab-1')
    assert ca.others(now(ca.SHARED_SLUG)) == 'colab-1'
    assert not ca.write_lock(True, slug=ca.SHARED_SLUG) and not ca.write_lock(False, slug=ca.SHARED_SLUG)
    assert now(ca.SHARED_SLUG)['holder'] == 'colab-1'
    monkeypatch.setattr(ca, 'AFTER', 'colab-1')
    assert not ca.others(now(ca.SHARED_SLUG)) and ca.write_lock(True, slug=ca.SHARED_SLUG)
    assert now(ca.SHARED_SLUG)['holder'] == 'asr-colab' and now(ca.SHARED_SLUG)['runtime'] == ca.runtime_id()
    lock(ca.SHARED_SLUG, 'upload-3')
    assert not ca.write_lock(True, slug=ca.SHARED_SLUG) and now(ca.SHARED_SLUG)['holder'] == 'upload-3'
    # 別の Colab: 印が古ければ切れている。新しければ、書き直されるかを見る
    monkeypatch.setattr(ca, 'ALIVE_S', 1); monkeypatch.setattr(ca, 'BEAT_LOST_S', 1)
    assert not ca.other_colab(0.05)                                                                # 印が無い
    json.dump({'runtime': 'other', 't': time.time() - 5}, open(ca.ALIVE, 'w'))
    lock(ca.LOCK_SLUG, 'asr-colab', runtime='other', written=time.time() - 5)
    t0 = time.time()
    assert not ca.other_colab(0.05) and time.time() - t0 < 0.5
    json.dump({'runtime': 'other', 't': time.time()}, open(ca.ALIVE, 'w'))
    assert not ca.other_colab(0.05)                                                                # 切れた直後: 待っても書き直されない
    lock(ca.LOCK_SLUG, 'asr-colab', runtime='other', written=time.time() + 300)                     # ドライブの印は止まったが、Kaggle の札は続いている
    import threading
    monkeypatch.setattr(ca, 'BEAT_LOST_S', 999)
    threading.Timer(0.3, lambda: lock(ca.LOCK_SLUG, 'asr-colab', runtime='other', written=time.time() + 400)).start()
    assert ca.other_colab(0.05)
    ca.mark_alive()
    assert ca.alive_mark()['runtime'] == ca.runtime_id()


def test_second_run_on_same_machine(tmp_path):
    """同じ Colab で 2 回目を始めても、前のコードが残っていて止まったり、前の段の古い印で「固まった」と数えたりしない。"""
    import subprocess, time
    from asr import kaggle_asr as ka
    git = lambda *a, cwd: subprocess.check_output(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=cwd, text=True).strip()
    repo = tmp_path / 'repo'; repo.mkdir(); (repo / 'a.txt').write_text('1')
    git('init', '-q', cwd=repo); git('add', '-A', cwd=repo); git('commit', '-qm', 'a', cwd=repo)
    src = ka.COMMON.replace('__SHA__', repr(git('rev-parse', 'HEAD', cwd=repo))).replace('__REPO__', repr(str(repo)))
    assert src.count("W = '/tmp/asr'") == 1 and src.count('time.sleep(30)') == 1
    ns = {}
    old_path = list(sys.path)
    try:
        exec(src.replace("W = '/tmp/asr'", f'W = {str(tmp_path / "w")!r}').replace('time.sleep(30)', 'time.sleep(0.1)').replace('20 * (i + 1)', '0'), ns)
        ns['clone'](); ns['clone']()
    finally:
        sys.path[:] = old_path
    assert (tmp_path / 'w' / 'code' / 'a.txt').read_text() == '1'
    hb = tmp_path / 'hb'; hb.write_text('x'); os.utime(hb, (1, 1))
    rc, why = ns['supervise']([sys.executable, '-c', 'import time; time.sleep(0.6)'], wall_ts=time.time() + 99, hb=str(hb))
    assert (rc, why) == (0, 'ok')


def test_unknown_chars():
    """IndicConformer の語彙には英字が無い。英字のある文は学習から外す（asr/train_asr.py）"""
    for x in ('numpy', 'soundfile', 'torch', 'scipy'):
        pytest.importorskip(x)
    from asr import asr_model as am

    class Tok:
        vocab_size = 4

        def ids_to_tokens(self, ids):
            return [['<unk>', '▁क', 'ो', 'भ'][i] for i in ids]
    assert am.unknown_chars(Tok(), 'को भ') == set() and am.unknown_chars(Tok(), 'को covid भ') == set('covid')


def test_app_zip(tmp_path, capsys):
    """アプリ用の zip は、中身が同じなら、ファイルの時刻が違っても同じ SHA-256。要らないファイルは入れない。"""
    for x in ('numpy', 'scipy', 'soundfile'):  # 無い環境では飛ばす（12-23: GitHub の試験の機械に無く、半日ずっと失敗していた）
        pytest.importorskip(x)
    import re
    import zipfile
    from asr import parakeet_app as pa
    src = open(os.path.join(os.path.dirname(pa.__file__), 'export_onnx.py'), encoding='utf-8').read()
    assert eval(re.search(r'^APP_FILES = (\[.*?\])', src, re.S | re.M).group(1)) == pa.APP_FILES
    for k, t in (('a', 1), ('b', 1_700_000_000)):
        d = tmp_path / k
        d.mkdir()
        for i, f in enumerate(pa.APP_FILES + ['export_report.json']):
            (d / f).write_bytes(bytes([i]) * (1000 + i))
            os.utime(d / f, (t, t))
        pa.pack(str(d), str(tmp_path / f'{k}.zip'))
    assert (tmp_path / 'a.zip').read_bytes() == (tmp_path / 'b.zip').read_bytes()
    with zipfile.ZipFile(tmp_path / 'a.zip') as z:
        assert z.testzip() is None
        assert z.namelist() == ['Parakeet_ne/' + f for f in pa.APP_FILES + ['LICENSE.txt']]
        assert b'MIT License' in z.read('Parakeet_ne/LICENSE.txt')
        assert z.read('Parakeet_ne/joint.int8.onnx') == bytes([2]) * 1002
    assert 'SHA-256' in capsys.readouterr().out


def test_app_model_from_the_store(tmp_path, monkeypatch, capsys):
    """保管場所にスマホ用のファイルが無いときは、採用中のモデル、それも無ければ途中の最良を使う。何も無ければ、黙って進まない。"""
    for x in ('numpy', 'scipy', 'soundfile'):
        pytest.importorskip(x)
    import tarfile
    from asr import kaggle_asr as ka, parakeet_app as pa

    def go(name, *files):
        src = tmp_path / name / 'src'
        for f in files:
            (src / f).parent.mkdir(parents=True, exist_ok=True)
            (src / f).write_text(f)
        with tarfile.open(tmp_path / name / 'p.pack', 'w') as t:
            t.add(src, arcname='.')
        monkeypatch.setattr(ka, 'fetch_store', lambda dst, min_gen=None: str(tmp_path / name / 'p.pack'))
        pa.fetch(str(tmp_path / name / 'model'), str(tmp_path / name / 'w'))
        return tmp_path / name
    ck, tok, onnx = ('adopted/model.ckpt', 'state/best.ckpt'), 'adopted/tokenizer/tokenizer.model', 'adopted/Parakeet_ne/encoder.int8.onnx'
    d = go('a', *ck, tok, onnx)
    assert (d / 'model' / 'encoder.int8.onnx').exists() and not (d / 'w' / 'best.ckpt').exists()
    d = go('b', *ck, tok)
    assert (d / 'w' / 'best.ckpt').read_text() == ck[0] and (d / 'w' / 'tokenizer' / 'tokenizer.model').exists()
    d = go('c', ck[1], 'tokenizer/tokenizer.model')
    assert (d / 'w' / 'best.ckpt').read_text() == ck[1] and (d / 'w' / 'tokenizer' / 'tokenizer.model').exists()
    with pytest.raises(SystemExit):
        go('d', 'STORE_ID')


def test_app_compare_needs_every_clip(capsys):
    """測る機械が 1 台止まって音が欠けたら、残りの音だけで「すべて満たす」と言わない。"""
    for x in ('numpy', 'scipy', 'soundfile'):
        pytest.importorskip(x)
    from asr import parakeet_app as pa
    row = lambda s, i, side, bad: {'set': s, 'id': f'{s}{i}', 'side': side, 'dur': 10, 'da': 4 * bad, 'na': 20, 'terms': [1 - bad, 1], 'exact': 1 - bad,  # noqa: E731
                                   'chars': bad if s in ('silence', 'noise') else 9, 'ms': [900 + 900 * bad]}
    make = lambda bad: [row(s, i, side, bad) for s, side in (('fleurs', ''), ('care', 'confirm'), ('short', 'confirm'), ('silence', ''), ('noise', 'confirm'))  # noqa: E731
                        for i in range(40)]
    new, old = make(0), make(1)
    assert pa.compare(new, old) is True and pa.compare(old, old) is False
    assert pa.compare([r for r in new if r['id'] != 'fleurs7'], old) is False and '1 本' in capsys.readouterr().out
