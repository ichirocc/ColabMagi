"""asr/colab_asr.py の run() を、始めから保管場所へ戻す所まで通す（Kaggle・学習プログラム・GPU は偽物）。

12-22 に本物の Colab で、始めて 33 秒で止まり、理由が残らなかった。同じことが起きても、理由が札に残り、直せる失敗ならやり直し、
進んだ分を失わないことを確かめる。
"""
import json
import os
import shutil
import sys
import tarfile
import threading
import zipfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca  # noqa: E402

# 偽の学習プログラム。PLAN の先頭の 1 件ぶんだけ動く（学習する層を 12 に増やした後なので、ステップ数は 0 から数え直す）
ENTRY = r'''
import json, os, sys, tarfile, zipfile, glob
ROOT, PLAN = %r, %r
plan = json.load(open(PLAN)); act = plan.pop(0); json.dump(plan, open(PLAN, 'w'))
S = f'{ROOT}/working/store'; ST = f'{S}/state'
os.makedirs(ST, exist_ok=True)
pack = glob.glob(f'{ROOT}/input/**/asr_store.pack', recursive=True)[0]
if act == 'partial':
    with tarfile.open(pack) as t:
        for m in t:
            if os.path.basename(m.name) in ('STORE_ID', 'PREV.json'):
                t.extract(m, S, filter='fully_trusted')
    print('disk full'); sys.exit(1)
with tarfile.open(pack) as t:
    t.extractall(S, filter='fully_trusted')
assert os.path.exists(f'{ROOT}/input/magi-asr-ne-data/prep_report.json')
sys.path.insert(0, %r)
from asr.kaggle_asr import progress_all
gen = int(open(f'{S}/STORE_GEN').read())
json.dump({'gen': gen, 'progress': progress_all(S)}, open(f'{S}/PREV.json', 'w'))
open(f'{S}/STORE_GEN', 'w').write(str(gen + 1))
if act == 'nothing':
    json.dump({'ok': False, 'error': 'boom'}, open(f'{ROOT}/working/result.json', 'w')); sys.exit(0)
for m in ('PAUSED', 'DONE'):
    if os.path.exists(f'{ST}/{m}'):
        os.remove(f'{ST}/{m}')
st = json.load(open(f'{ST}/train_state.json')) if os.path.exists(f'{ST}/train_state.json') else {}
open(f'{S}/STORE_ID', 'w').write('x')
st['gs'] = st['gs'] + 100 if st.get('layers_changed') else 100
st['layers_changed'] = {'from': 6, 'to': 12}
json.dump(st, open(f'{ST}/train_state.json', 'w'))
with zipfile.ZipFile(f'{ST}/last.ckpt', 'w') as z:
    z.writestr('gs', str(st['gs']))
print('📈 step', st['gs'], flush=True)
if act == 'kill':
    os._exit(9)
open(f'{ST}/{"PAUSED" if act == "pause" else "DONE"}', 'w').write(str(st['gs']))
if act == 'end':
    open(f'{ST}/GATED', 'w').write('{}')
json.dump({'ok': True, 'status': {'pause': 'paused', 'trained': 'trained', 'end': 'evaluated'}[act]}, open(f'{ROOT}/working/result.json', 'w'))
'''


class Kaggle:
    """偽の Kaggle（データセット 1 つ = フォルダ 1 つ）。fail に入れた操作は、その回数だけ失敗する。"""

    def __init__(self, box):
        self.box, self.fail, self.calls = box, {}, []

    def __call__(self, *a, **k):
        name = a[2].split('/')[1] if len(a) > 2 and '/' in a[2] and not a[2].startswith('/') else ''
        p = a[a.index('-p') + 1] if '-p' in a else ''
        if a[1] in ('create', 'version'):
            name = json.load(open(f'{p}/dataset-metadata.json'))['id'].split('/')[1]
        key = f'{a[1]} {name}'
        self.calls.append(key)
        if self.fail.get(key):
            self.fail[key] -= 1
            return 1, 'failed for url: https://x.example/a?X-Goog-Signature=abc'
        if a[:2] == ('kernels', 'status'):
            return 0, 'complete'
        if a[:2] == ('kernels', 'output'):
            os.makedirs(p, exist_ok=True)
            what = name.rsplit('-', 1)[-1]
            open(f'{p}/{dict(rl="rl", extra="extra", small="talk").get(what, "prep")}_report.json', 'w').write('{}')
            return 0, ''
        if a[1] == 'list':
            return 0, '\n'.join(f'u/{d},x' for d in os.listdir(self.box))
        if a[1] == 'status':
            return 0, 'ready'
        if a[1] == 'download' and not (self.box / name).exists():
            return 404, '404 - Not Found'
        if a[1] == 'download':
            shutil.copytree(self.box / name, p, dirs_exist_ok=True)
        else:
            shutil.rmtree(self.box / name, ignore_errors=True)
            shutil.copytree(p, self.box / name)
        return 0, ''


@pytest.fixture
def colab(tmp_path, monkeypatch):
    c = tmp_path / 'content'; c.mkdir()
    box = tmp_path / 'kaggle'; box.mkdir()
    for k, v in dict(ROOT='asr_io', KIN='asr_io/input', KOUT='asr_io/working', LEFT='asr_left', KERNEL='asr_k', OVERLAY='overlay', STORE_NOW='store_now',
                     STORE_NEW='store_new', LOG='asr_colab.log', SAVED='asr_saved', LAST_PUSH='last_push.json', ME='me', ALIVE='none/alive.json').items():
        monkeypatch.setattr(ca, k, str(c / v))
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    monkeypatch.setattr(ca, 'gpu_name', lambda: 'L4, 22 GB')
    monkeypatch.setattr(ca.time, 'sleep', lambda s: None)
    kg = Kaggle(box)
    monkeypatch.setattr(ca.ka, '_kaggle', kg)
    monkeypatch.setattr(ca.ka, 'older_output', lambda slug, dst, must: False)
    plan = c / 'plan.json'

    def gpu_kernel(kdir, sha, with_store, budget_h, root):
        os.makedirs(kdir, exist_ok=True)
        open(f'{kdir}/entry.py', 'w').write(ENTRY % (root, str(plan), os.path.dirname(os.path.dirname(os.path.abspath(ca.__file__)))))
    monkeypatch.setattr(ca.ka, 'gpu_kernel', gpu_kernel)
    # 今の保管場所: 上 6 層を 22639 ステップ学習した所（世代 7）
    src = tmp_path / 'src'; (src / 'state').mkdir(parents=True)
    (src / 'STORE_ID').write_text('magi-asr-store'); (src / 'STORE_GEN').write_text('7')
    (src / 'PREV.json').write_text('{"gen": 6, "progress": {}}')
    (src / 'state' / 'DATA_ID').write_text('d'); (src / 'state' / 'PAUSED').write_text('22639')
    (src / 'state' / 'train_state.json').write_text('{"gs": 22639}')
    with zipfile.ZipFile(src / 'state' / 'last.ckpt', 'w') as z:
        z.writestr('gs', '22639')
    (box / ca.ka.STORE_SLUG).mkdir()
    ca.ka.write_pack(str(src), str(box / ca.ka.STORE_SLUG / 'asr_store.pack'))

    class C:
        dir, kaggle = c, kg

        @staticmethod
        def run(*acts, hours=6.0):
            plan.write_text(json.dumps(acts))
            return ca.run(hours, 'abcdef0', use_drive=False)

        @staticmethod
        def store():
            info = ca.ka.pack_info(str(box / ca.ka.STORE_SLUG / 'asr_store.pack'))
            return info['gen'], info['progress']['state']['layers'], info['progress']['state']['gs']

        @staticmethod
        def left():
            return json.loads(plan.read_text())

        @staticmethod
        def lock(slug=ca.LOCK_SLUG):
            return json.load(open(box / slug / 'lock.json')), (box / ca.LOCK_SLUG / 'colab_log.txt').read_text(encoding='utf-8')
    return C


def test_legs_until_the_end(colab):
    """区切りごとに保管場所へ戻しながら、判定まで進む。学習だけ終わって判定がまだの区切りの後も続ける。"""
    assert colab.run('pause', 'trained', 'end') == 0
    assert colab.store() == (10, 12, 300) and colab.left() == []
    lock, text = colab.lock()
    assert lock['held'] is False and lock['note'] == 'end rc=0' and '✅ 保管場所へ戻しました' in text
    assert colab.lock(ca.SHARED_SLUG)[0]['held'] is False


def test_lock_stays_down_after_the_end(colab, monkeypatch):
    # 終わる瞬間に裏の見回りが札を書いていても、あとから「使用中」に戻らない（戻ると、次の Colab が 35 分始められない）
    real, done = ca.write_lock, []

    def slow(held, *a, **k):
        if held:
            threading.Event().wait(0.05)
        ok = real(held, *a, **k)
        done.append((held, k.get('slug', ca.LOCK_SLUG)))
        return ok
    monkeypatch.setattr(ca, 'write_lock', slow)
    monkeypatch.setattr(ca, 'TICK_S', 0.001)
    monkeypatch.setattr(ca, 'BEAT_S', 0)
    monkeypatch.setattr(ca, 'FIRST_BEAT_S', 0)
    assert colab.run('end') == 0
    threading.Event().wait(0.3)
    assert done[-2:] == [(False, ca.LOCK_SLUG), (False, ca.SHARED_SLUG)]
    assert not colab.lock()[0]['held'] and not colab.lock(ca.SHARED_SLUG)[0]['held']


def test_two_copies_to_drive_do_not_overlap(tmp_path, monkeypatch):
    # 裏の見回りの写しと、区切りの終わりの写しが重なっても、同じファイルに 2 つが同時に書かない（2 つ目は、写す物が無い）
    (tmp_path / 'store' / 'state').mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / 'store' / 'state' / 'last.ckpt', 'w') as z:
        z.writestr('gs', '1')
    real, busy, most = shutil.copyfile, [0], [0]

    def slow(a, b):
        busy[0] += 1
        most[0] = max(most[0], busy[0])
        threading.Event().wait(0.05)
        busy[0] -= 1
        return real(a, b)
    monkeypatch.setattr(ca.shutil, 'copyfile', slow)
    seen, n = {}, []
    ts = [threading.Thread(target=lambda: n.append(ca.mirror_to_drive(str(tmp_path / 'store'), str(tmp_path / 'drive'), seen))) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert most[0] == 1 and sorted(n) == [0, 1]


def test_gpu_is_given_back_only_when_saved(colab):
    # ノートブックは、この印があるときだけ GPU を返す。戻せなかったときは、途中経過が残るこの Colab を手放さない
    colab.kaggle.fail[f'version {ca.ka.STORE_SLUG}'] = 9
    assert colab.run('end') == 1 and not (colab.dir / 'asr_saved').exists()
    colab.kaggle.fail.clear()
    assert colab.run('end') == 0 and (colab.dir / 'asr_saved').exists()
    nb = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ca.__file__))), 'notebooks', 'asr_colab_run.ipynb')))
    code = ''.join(nb['cells'][1]['source'])
    compile(code, 'cell', 'exec')
    assert code.index("os.path.exists('/content/asr_saved')") < code.index('flush_and_unmount') < code.index('runtime.unassign()')


def test_start_fails_once(colab, monkeypatch):
    """始める準備で 1 回失敗しても、理由を残してやり直し、学習まで進む。"""
    real, bad = os.makedirs, [1]

    def makedirs(p, *a, **k):
        if 'magi-asr-store' in str(p) and bad:
            bad.pop()
            raise OSError(30, 'Read-only file system', str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(ca.os, 'makedirs', makedirs)
    assert colab.run('end') == 0 and colab.store() == (8, 12, 100)
    assert 'Read-only file system' in colab.lock()[1]


def test_start_keeps_failing(colab):
    """何度やっても始められないときは、理由を札に残して終わる。期限付きの URL は記録に出さない。保管場所はそのまま。"""
    colab.kaggle.fail['output magi-asr-ne-data'] = 99
    assert colab.run('end') == 1 and colab.store() == (7, 0, 22639)
    lock, text = colab.lock()
    assert lock['held'] is False and '学習データ（約 10GB）を取り込めませんでした' in lock['note'] and text.count('始める準備で止まりました') == 3
    assert colab.lock(ca.SHARED_SLUG)[0]['note'] == lock['note']
    assert 'Signature' not in text + lock['note']


def test_program_dies(colab):
    """学習プログラムが急に落ちても、そこまでの分を戻して続ける。1 歩も進まずに 2 回続けて止まったら終わる。"""
    assert colab.run('kill', 'nothing', 'nothing', 'end') == 1
    assert colab.store()[1:] == (12, 100) and colab.left() == ['end']
    assert colab.run('kill', 'kill', 'nothing', 'end') == 0
    assert colab.store()[1:] == (12, 400)


def test_half_read_store_is_not_saved(colab):
    """塊を開いている途中で止まったとき、欠けた中身で保管場所を上書きしない。"""
    assert colab.run('partial', 'partial') == 1 and colab.store() == (7, 0, 22639)
    assert colab.run('partial', 'end') == 0 and colab.store() == (8, 12, 100)


def test_upload_fails_then_resume(colab):
    """保管場所へ戻せないまま終わっても、同じ Colab でもう一度始めれば、残っている途中経過から続く（層を増やした直後はステップ数が
    保管場所より小さいが、先まで進んだものとして扱う）。"""
    colab.kaggle.fail['version ' + ca.ka.STORE_SLUG] = 3
    assert colab.run('pause', 'end') == 1
    assert colab.store() == (7, 0, 22639) and colab.left() == ['end']
    assert colab.run('nothing', 'end') == 0                    # 続きから始めた回が落ちても、取っておいた分は失わない
    assert colab.store()[1:] == (12, 200)
    assert 'この Colab に残っていた途中経過から再開します' in open(ca.LOG, encoding='utf-8').read()
    assert not os.path.exists(ca.LEFT)


def test_old_marks_do_not_come_back(colab):
    """途中経過（印の無い、動いている最中のもの）を今の保管場所に重ねるとき、保管場所に残っている前の区切りの印（PAUSED = 22639）を
    持ち込まない。持ち込むと、進み具合を古い歩数で数えてしまう。"""
    colab.kaggle.fail['version ' + ca.ka.STORE_SLUG] = 3
    assert colab.run('kill', 'end') == 1 and os.path.exists(ca.KOUT + '/store/state/last.ckpt')
    assert colab.run('nothing', 'nothing') == 1
    given = ca.ka.pack_info(f'{ca.KIN}/{ca.ka.STORE_SLUG}/asr_store.pack')['progress']['state']
    assert (given['layers'], given['gs'], given['status']) == (12, 100, '')


def test_upload_reported_as_failed_but_arrived(colab):
    """「失敗」と返ってきたのに実は届いていたとき、食い違いと数えずに先へ進む。"""
    real, once = colab.kaggle.__call__, [1]

    def kaggle(*a, **k):
        r = real(*a, **k)
        if a[1] == 'version' and '-d' in a and 'store_new' in a[a.index('-p') + 1] and once:
            once.pop()
            return 1, 'timeout'
        return r
    ca.ka._kaggle = kaggle
    assert colab.run('pause', 'end') == 0 and colab.store() == (9, 12, 200)


def test_nepali_base_makes_its_own_store(colab, monkeypatch):
    """もとからネパール語のモデルの 1 回目: 保管場所がまだ無ければ、空の所から始めて新しく作る。2 回目の区切りからは、その続き。"""
    monkeypatch.setattr(ca.ka, 'NATIVE', True)
    shutil.rmtree(colab.kaggle.box / ca.ka.STORE_SLUG)
    colab.kaggle.fail['create ' + ca.ka.STORE_SLUG] = 1  # 送るのに 1 回失敗しても、やり直す
    real = ca.lock_exists
    monkeypatch.setattr(ca, 'lock_exists', lambda slug=ca.LOCK_SLUG: slug != ca.ka.STORE_SLUG and real(slug))  # 作ったばかりで、一覧にはまだ出てこない
    assert colab.run('pause', 'end') == 0 and colab.store() == (2, 12, 200)
    assert [c for c in colab.kaggle.calls if c.split()[0] in ('create', 'version') and c.endswith(ca.ka.STORE_SLUG)] == [
        'create ' + ca.ka.STORE_SLUG, 'create ' + ca.ka.STORE_SLUG, 'version ' + ca.ka.STORE_SLUG]


def test_finishing_stage_counts_as_work(tmp_path):
    """もとからネパール語のモデルは仕上げの段から始まる: 土台の段（state）に続きの重みが無くても、ドライブの途中経過を捨てない。"""
    d = tmp_path / 'drive'
    (d / 'state').mkdir(parents=True); (d / 'state_s3a').mkdir()
    (d / 'state' / 'GATED').write_text('{}'); (d / 'state' / 'DONE').write_text('skipped')
    (d / 'state_s3a' / 'train_state.json').write_text('{"gs": 400}')
    cur = {'gen': 1, 'progress': {'state': {'gs': -1, 'layers': 0, 'status': 'done', 'data_id': '', 'has_ckpt': True}}}
    (d / 'LINEAGE.json').write_text(json.dumps(cur))
    assert not ca.lineage_ok(str(d), cur)  # 重みがまだ写っていない
    with zipfile.ZipFile(d / 'state_s3a' / 'last.ckpt', 'w') as z:
        z.writestr('gs', '400')
    assert ca.lineage_ok(str(d), cur) and ca.ka.ahead(ca.ka.progress_all(str(d)), cur['progress'])
    os.remove(d / 'state_s3a' / 'last.ckpt')  # 判定が済むと、その段の重みは消える（採用ぶんは adopted/ にある）
    (d / 'state_s3a' / 'GATED').write_text('{}')
    assert ca.lineage_ok(str(d), cur) and ca.ka.ahead(ca.ka.progress_all(str(d)), cur['progress'])


def test_records_wait_for_the_adopted_model(tmp_path, monkeypatch):
    """採用モデルをドライブへ写せなかったら、「この段は済んだ」の記録も写さない（記録だけ残ると、その段の成果が消える）。"""
    src, dst = tmp_path / 'store', tmp_path / 'drive'
    for x in ('adopted', 'state_s3a'):
        (src / x).mkdir(parents=True)
    dst.mkdir()
    (src / 'adopted' / 'model.ckpt').write_bytes(b'broken')  # 書きかけ（末尾の目次が無い）
    (src / 'state_s3a' / 'GATED').write_text('{}')
    ca.mirror_to_drive(str(src), str(dst), {})
    assert not (dst / 'state_s3a' / 'GATED').exists()
    with zipfile.ZipFile(src / 'adopted' / 'model.ckpt', 'w') as z:
        z.writestr('x', '1')
    ca.mirror_to_drive(str(src), str(dst), {})
    assert (dst / 'state_s3a' / 'GATED').exists() and (dst / 'adopted' / 'model.ckpt').exists()


def test_data_from_an_older_version(colab, monkeypatch):
    """データの作り直しが失敗・途中でも、揃っている前の版で始められる。"""
    def older(slug, dst, must):
        os.makedirs(dst, exist_ok=True)
        open(f'{dst}/{must}', 'w').write('{}')
        return True
    monkeypatch.setattr(ca.ka, 'older_output', older)
    colab.kaggle.fail['output magi-asr-ne-data'] = 99
    assert colab.run('end') == 0 and '取り込めませんでした' not in colab.lock()[1]


@pytest.mark.parametrize('polls, waited', [(3, True), (99, False)])
def test_waits_for_data_being_rebuilt(colab, polls, waited):
    """仕上げ用データを作り直している途中なら、終わるのを待ってから取る。長すぎるときは、待つのをやめて始める。"""
    real, asked = colab.kaggle.__call__, []

    def kaggle(*a, **k):
        if a[:2] == ('kernels', 'status') and a[2].endswith(ca.ka.RL_SLUG):
            asked.append(1)
            return 0, 'KernelWorkerStatus.RUNNING' if len(asked) <= polls else 'KernelWorkerStatus.COMPLETE'
        if a[:2] == ('kernels', 'output') and a[2].endswith(ca.ka.RL_SLUG):
            asked.append('fetch')
        return real(*a, **k)
    ca.ka._kaggle = kaggle
    assert colab.run('end') == 0 and asked.index('fetch') == (4 if waited else ca.REBUILD_MIN // 2 + 1)
    text = colab.lock()[1]
    assert '作り直しの途中です' in text and ('作り直しが終わらない' in text) != waited


def test_half_fetched_older_version_is_not_enough(colab, monkeypatch):
    """前の版は kagglehub で取る。kagglehub は、取り込みの途中から .complete というフォルダを置く。それを「揃った」の印と間違えない。"""
    tries = []

    def older(slug, dst, must):
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(f'{dst}/.complete')
        tries.append(slug)
        if len(tries) == 1:
            return False  # 1 回目は途中で切れた
        open(f'{dst}/{must}', 'w').write('{}')
        return True
    monkeypatch.setattr(ca.ka, 'older_output', older)
    colab.kaggle.fail['output magi-asr-ne-data'] = 99
    assert colab.run('end') == 0 and tries.count('magi-asr-ne-data') == 2
    assert colab.lock()[1].count('始める準備で止まりました') == 1


def test_missing_store_is_not_replaced(colab, monkeypatch):
    """日本語のモデルから学んでいるときに保管場所が見つからなければ、作り直さずに止まる（前の学習を消さない）。"""
    monkeypatch.setattr(ca.ka, 'NATIVE', False)
    shutil.rmtree(colab.kaggle.box / ca.ka.STORE_SLUG)
    assert colab.run('end') == 1 and not [c for c in colab.kaggle.calls if c.endswith(ca.ka.STORE_SLUG) and c.startswith('create')]


def test_first_question_fails_once(colab):
    """始める前の問い合わせが 1 回失敗しても、取った GPU を手放さずにやり直す。続けて失敗するなら、始めない。"""
    colab.kaggle.fail['status ' + ca.ka.GPU_SLUG] = 1
    assert colab.run('end') == 0 and colab.store() == (8, 12, 100)
    colab.kaggle.fail['status ' + ca.ka.GPU_SLUG] = 9
    assert colab.run('end') == 1 and colab.left() == ['end'] and colab.store() == (8, 12, 100)


def test_no_gpu(colab, monkeypatch):
    monkeypatch.setattr(ca, 'gpu_name', lambda: '')
    assert colab.run('end') == 1 and not [c for c in colab.kaggle.calls if c.startswith('version')]


def test_ahead():
    s = lambda gs, layers=0, ck=True: {'state': {'gs': gs, 'layers': layers, 'has_ckpt': ck}}
    A = ca.ka.ahead
    assert A(s(5), s(4)) and not A(s(4), s(4)) and not A(s(4), s(5))
    assert A(s(100, 12), s(22639)) and not A(s(22639), s(100, 12))                 # 層を増やした後は 0 から数え直す
    assert A(s(100, 12), s(22639, 12, False)) and A(s(100, 24), s(9000, 12))       # 増やした直後（まだ保存が無い）
    both = dict(s(9000, 12), state_s3a={'gs': 50, 'layers': 0, 'has_ckpt': True})
    assert A(both, s(9000, 12)) and not A(s(9100, 12), both)                       # ほかの段が戻っているものは使わない


def test_program_uses_our_folders(tmp_path, monkeypatch):
    """Colab に渡す学習プログラムは /kaggle に触らない。Kaggle に渡すものはこれまでどおり。"""
    from asr import kaggle_asr as ka
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    ka.gpu_kernel(str(tmp_path / 'c'), 'abc', with_store=True, budget_h=2, root=ca.ROOT)
    ka.gpu_kernel(str(tmp_path / 'k'), 'abc', with_store=True, budget_h=2)
    c, k = (open(tmp_path / d / 'entry.py', encoding='utf-8').read() for d in 'ck')
    assert '/kaggle/' not in c and c.count(ca.ROOT + '/') == k.count('/kaggle/') >= 4
    assert f"OUT = '{ca.KOUT}'" in c and f"'{ca.KIN}/**/asr_store.pack'" in c
    compile(c, 'entry.py', 'exec')


def test_stop_button_leaves_no_training_behind(tmp_path):
    """⏹（SIGINT）で止めたとき、別のまとまりで動いている学習の子も終わる。"""
    import signal
    import subprocess
    import time
    from asr import kaggle_asr as ka
    child = tmp_path / 'child.py'
    child.write_text(f'import os, time\nopen({str(tmp_path / "pid")!r}, "w").write(str(os.getpid()))\ntime.sleep(60)\n')
    src = ka.COMMON.replace('__SHA__', "''").replace('__REPO__', "''").replace('time.sleep(30)', 'time.sleep(0.1)')
    prog = tmp_path / 'prog.py'
    prog.write_text(src + f'\nsupervise([sys.executable, {str(child)!r}], wall_ts=time.time() + 60)\n', encoding='utf-8')
    p = subprocess.Popen([sys.executable, str(prog)], start_new_session=True, stderr=subprocess.DEVNULL)
    t = time.time()
    while not (tmp_path / 'pid').exists() or not (tmp_path / 'pid').read_text():
        assert time.time() - t < 20
        time.sleep(0.05)
    pid = int((tmp_path / 'pid').read_text())
    os.killpg(p.pid, signal.SIGINT)
    p.wait(timeout=20)
    time.sleep(0.3)
    alive = os.path.exists(f'/proc/{pid}') and open(f'/proc/{pid}/stat').read().split(')')[1].split()[0] != 'Z'
    assert not alive
