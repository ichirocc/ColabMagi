"""asr/kaggle_asr.py の GPU 側プログラムのうち、学習の見張り（train_loop）の判断だけを取り出して確かめる。
学習プロセスは偽物（印のファイルを書くだけ）に差し替える。"""
import glob
import json
import os
import pathlib
import shutil
import sys
import tarfile
import textwrap
import time
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import kaggle_asr as ka, stop_rule  # noqa: E402


def make(tmp_path, runs, left_h=5.0, targs=None, before=(), native=False, stage='state', start_val=None):
    """runs: 学習 1 回ごとに (書く印の一覧, best_val, rc)。印が None = 始まる前に落ちた。stage = 学習する段のフォルダ。start_val = 学習前の誤り率。
    戻り値: (状態, 使われた引数の一覧, その段の保存場所)"""
    src = ka.GPU_ENTRY
    a = src.index('    def train_loop(sdir, targs, dl):')
    b = src.index('    targs_s1 = list(__TRAIN_ARGS__)')
    state = tmp_path / 'state'
    state.mkdir()
    here = tmp_path / stage
    here.mkdir(exist_ok=True)
    for m in before:
        (here / m).write_text('1')
    calls = []

    def supervise(cmd, wall_ts, hb=None, env=None):
        if 'eval_asr.py' in cmd[2]:  # もとからネパール語のモデルを、学習前に測る所
            for k in ('--save', '--out'):
                open(cmd[cmd.index(k) + 1], 'w').write('x')
            return 0, 'ok'
        marks, best, rc = runs[len(calls)]
        calls.append(list(cmd))
        d = pathlib.Path(cmd[cmd.index('--ckpt-dir') + 1])
        if marks is None:  # 学習が始まる前に落ちた（印にも保存にも触れない）
            return rc, 'ok'
        for m in ('PAUSED', 'PLATEAU', 'DIVERGED', 'OOM', 'NAN'):  # 本物の学習は始めに印を消す
            p = d / m
            if p.exists():
                p.unlink()
        for m in marks:
            (d / m).write_text('1')
        (d / 'train_state.json').write_text(json.dumps({'best_val': best, 'batch_sec': 240, **({'start_val': start_val} if start_val else {})}))
        return rc, 'ok'

    g = {'os': os, 'sys': sys, 'glob': glob, 'json': json, 'time': time, 'supervise': supervise, 'STATE': str(state), 'W': '/w', 'data': '/d',
         'base': '/b', 'hb': '/tmp/hb', 'env': {}, 'dv': {'n': 1}, 'fl': {}, 'flags': str(state / 'FLAGS.json'), 'with_args': ka.with_args,
         'NATIVE': native, 'FULL': 17 if native else 24, 'FULL_ARGS': ka.FULL_ARGS, 'deadline': 0}
    if native:
        g.update(ADOPTED=str(tmp_path / 'adopted'), data=str(tmp_path / 'data'), shutil=shutil)
        (tmp_path / 'adopted').mkdir()
        (tmp_path / 'data' / 'tokenizer').mkdir(parents=True)
    exec(textwrap.dedent(src[a:b]), g)
    t = list(targs or ['--epochs', '5', '--train-layers', '12', '--warmup', '500'])
    return g['train_loop'](str(here), g['calmer'](t, str(here)), time.time() + left_h * 3600), calls, here


def layers_of(cmd):
    return cmd[cmd.index('--train-layers') + 1]


@pytest.mark.parametrize('mark', ['DONE', 'PLATEAU'])
def test_switch_to_24_when_line_not_reached(tmp_path, mark):
    # 学習側は、頭打ちのときも最後に DONE を書く。どちらの終わり方でも 20% を切っていなければ全 24 層へ
    st, calls, d = make(tmp_path, [(['DONE'] + ([mark] if mark != 'DONE' else []), 0.24, 0), (['DONE'], 0.21, 0)])
    assert st == 'trained' and [layers_of(c) for c in calls] == ['12', '24']
    assert (d / 'LAYERS').read_text() == '24' and (d / 'DONE').read_text() == 'finished'
    now = {k: calls[1][calls[1].index(k) + 1] for k in ('--epochs', '--lr-enc', '--llrd', '--warmup')}
    assert now == {'--epochs': '6', '--lr-enc': '1e-4', '--llrd': '0.9', '--warmup': '1000'}
    assert all(calls[1].count(k) == 1 for k in now)


def test_no_switch_below_line(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE'], 0.19, 0)])
    assert st == 'trained' and len(calls) == 1 and not (d / 'LAYERS').exists() and (d / 'DONE').exists()


def test_switch_waits_for_next_run_when_no_time(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE', 'PLATEAU'], 0.24, 0)], left_h=0.3)
    # DONE を残すと「学習済み」として判定に進んでしまう → 消して、次の実行で 24 層から始める
    assert st == 'paused' and len(calls) == 1 and (d / 'LAYERS').read_text() == '24' and not (d / 'DONE').exists()


def test_diverged_goes_to_gate_with_best(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.254, 0)])
    assert st == 'trained' and len(calls) == 1 and not (d / 'LAYERS').exists() and (d / 'DONE').read_text() == 'diverged'


def test_paused_and_oom(tmp_path):
    st, calls, d = make(tmp_path, [(['OOM'], 0.24, 76), (['PAUSED'], 0.24, 0)])
    assert st == 'paused' and len(calls) == 2


def test_stage3_is_not_switched(tmp_path):
    (tmp_path / 'x').mkdir()
    st, calls, d = make(tmp_path / 'x', [(['DONE'], 0.24, 0)], targs=['--epochs', '2', '--train-layers', '24'])
    assert st == 'trained' and len(calls) == 1


def test_old_pause_mark_does_not_hide_a_crash(tmp_path):
    # 保管場所から来た「保存して止めた」の印が残っていると、学習が 1 歩も進まずに落ちても「一時停止」と数え、
    # Colab では 2 時間ごとの区切りを何度も空回りさせる（12-23 の GPU の試しで見つけた）
    st, calls, d = make(tmp_path, [(None, None, 1), (None, None, 1)], before=('PAUSED',))
    assert st == 'failed' and len(calls) == 2 and not (d / 'PAUSED').exists()


def lr_of(cmd):
    return cmd[cmd.index('--lr-enc') + 1]


FULL = ['--epochs', '6', '--train-layers', '24', '--lr-enc', '1e-4', '--llrd', '0.9', '--warmup', '1000']


def test_collapse_with_all_layers_is_retried_once_and_gently(tmp_path):
    # 全 24 層で崩れたら、最良の重みから学習率を小さくして 1 回だけやり直す。もう一度崩れたら最良で判定へ
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.18, 0), (['DONE', 'DIVERGED'], 0.17, 0)], targs=FULL, before=('best.ckpt', 'last.ckpt', 'layers12_last.ckpt'))
    assert st == 'trained' and [float(lr_of(c)) for c in calls] == [1e-4, 3e-5]
    assert (d / 'CALM').exists() and (d / 'best.ckpt').exists() and (d / 'DONE').read_text() == 'diverged'
    assert not (d / 'last.ckpt').exists() and not (d / 'layers12_last.ckpt').exists()  # 次の学習は best.ckpt から始まる


def test_nepali_base_starts_at_the_finishing_stage(tmp_path):
    # もとからネパール語のモデル: 学習の前に、元のモデルを「今の採用モデル」として測る。土台の学習は飛ばす（1 回も動かさない）
    st, calls, d = make(tmp_path, [], native=True)
    assert st == 'trained' and not calls and (d / 'GATED').exists()
    assert (tmp_path / 'adopted' / 'model.ckpt').exists() and (tmp_path / 'adopted' / 'eval.json').exists()
    p = ka.progress_all(str(tmp_path))['state']
    assert p['status'] == 'done' and p['has_ckpt']


def test_nepali_base_collapse_in_the_finishing_stage(tmp_path):
    # 仕上げの段で崩れたら、採用モデルの重みから学習率を小さくして 1 回だけやり直す。次の実行で続きから始めるときも、小さいまま
    t = ['--train-layers', '17', '--epochs', '4', '--lr-enc', '5e-5']
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.09, 0), (['PAUSED'], 0.08, 0)], targs=t, native=True, before=('last.ckpt',), stage='state_s3a')
    assert st == 'paused' and [float(lr_of(c)) for c in calls] == [5e-5, 1.5e-5]
    assert (d / 'CALM').exists() and not (d / 'last.ckpt').exists() and ka.progress_all(str(tmp_path))['state_s3a']['layers'] == 0
    shutil.rmtree(tmp_path / 'state'); shutil.rmtree(tmp_path / 'adopted'); shutil.rmtree(tmp_path / 'data')
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.08, 0)], targs=t, native=True, stage='state_s3a')
    assert st == 'trained' and [float(lr_of(c)) for c in calls] == [1.5e-5]


def test_finishing_stage_with_a_good_best_is_not_redone(tmp_path):
    # 仕上げの段で崩れても、始まりより悪くない最良の重みがあれば、学び直さずにそれで判定へ（12-23: 学び直しに L4 を 1 時間使った）
    t = ['--train-layers', '17', '--epochs', '1', '--lr-enc', '5e-6']
    best = {'v': 0.0732}

    def go(name):
        d = tmp_path / name
        d.mkdir()
        st, calls, here = make(d, [(['DONE', 'DIVERGED'], best['v'], 0), (['DONE'], 0.07, 0)], targs=t, native=True, before=('best.ckpt', 'last.ckpt'),
                               stage='state_s3b', start_val=0.0729)
        return st, len(calls), (here / 'CALM').exists(), (here / 'DONE').read_text()
    assert go('a') == ('trained', 1, False, 'diverged')
    best['v'] = 0.0790  # 始めから悪くなっていて、使える重みが無い → 学習率を下げて 1 回だけやり直す
    assert go('b') == ('trained', 2, True, 'finished')


def test_with_args():
    assert ka.with_args(['--a', '1', '--b', '2'], {'--b': '3', '--c': '4'}) == ['--a', '1', '--b', '3', '--c', '4']


def test_gentle_retry_counts_as_newer(tmp_path):
    # やり直すと歩数は 0 から数え直す。保管場所の見張りが「巻き戻り」と見て捨てないこと
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.18, 0)], targs=FULL, before=('best.ckpt', 'last.ckpt'), left_h=0.3)
    assert st == 'paused' and len(calls) == 1
    g = {'os': os, 'glob': glob, 'json': json}
    a = ka.GPU_ENTRY.index('def progress_all(store_dir):')
    exec(ka.GPU_ENTRY[a:ka.GPU_ENTRY.index('\n\n', a)], g)
    new = g['progress_all'](str(tmp_path))
    old = {'state': {'gs': 3000, 'layers': 24, 'has_ckpt': True}}
    assert ka.ahead(new, old) and not ka.ahead(old, new)


def test_removing_the_judged_state_is_not_a_rollback(tmp_path):
    # 仕上げの段の場所を空けるため、判定が済んだ学習の続き（last.ckpt）を消しても、保管場所の見張りが「巻き戻り」と見て捨てないこと
    d = tmp_path / 'state'
    d.mkdir()
    (d / 'train_state.json').write_text(json.dumps({'gs': 49000, 'layers_changed': {'from': 12, 'to': 24}}))
    for f in ('last.ckpt', 'best.ckpt', 'DONE'):
        (d / f).write_text('49000' if f == 'DONE' else 'x')
    old = ka.progress_all(str(tmp_path))
    (d / 'GATED').write_text('{}')
    (d / 'last.ckpt').unlink()
    new = ka.progress_all(str(tmp_path))
    assert new == old and not ka.ahead(old, new)
    with tarfile.open(tmp_path / 'p.pack', 'w') as t:
        t.add(d, arcname='state')
    assert ka.pack_info(str(tmp_path / 'p.pack'))['progress'] == new  # 展開せずに読んでも同じ
    assert ka.ahead(dict(new, state_s3a={'gs': 400, 'layers': 0, 'has_ckpt': True}), old)


def test_one_crash_after_the_switch_is_not_the_end(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE'], 0.24, 0), (None, None, 1), (['DONE'], 0.15, 0)])
    assert st == 'trained' and [layers_of(c) for c in calls] == ['12', '24', '24']


def test_stop_rule_is_patient_at_the_peak():
    v = stop_rule.verdict
    assert v([0.25, 0.27, 0.29, 0.30], 0.2, 0.25) is None           # 学習率の山での一時的な悪化
    assert v([0.25, 0.27, 0.29, 0.30, 0.30, 0.30], 0.4, 0.25) == 'DIVERGED'  # 山を過ぎても戻らない
    assert v([0.45, 0.60, 0.80], 0.1, 0.25) == 'DIVERGED'           # はっきり崩れた
    flat = [0.20, 0.199, 0.20, 0.201, 0.2, 0.2, 0.199, 0.2, 0.2]
    assert v(flat, 0.5, 0.199) is None and v(flat, 0.7, 0.199) == 'PLATEAU'
    assert v([0.25, 0.22, 0.20, 0.19, 0.18, 0.175, 0.17, 0.165, 0.16], 0.9, 0.16) is None
    # 誤りが 1 割を切るモデルでは、幅も小さくなる
    assert v([0.100, 0.105, 0.110], 0.2, 0.095) is None and v([0.135, 0.14, 0.15], 0.2, 0.095) == 'DIVERGED'
    assert v([0.095, 0.115, 0.116, 0.114], 0.5, 0.095) == 'DIVERGED'
    assert v([0.095, 0.092, 0.090, 0.089, 0.0885, 0.088, 0.0875, 0.087], 0.9, 0.087) is None


def test_finishing_stage_ends_when_the_best_can_no_longer_change():
    # 12-23 の本番の記録（FLEURS dev の CER）。1 段目は 4,872 歩、2 段目は 3,329 歩、400 歩ごとに検証
    a = [7.27, 7.19, 7.27, 7.29, 7.34, 7.41, 7.42, 7.43, 7.48, 7.53, 7.52, 7.53, 7.54]
    b = [7.32, 7.33, 7.66, 8.05, 8.30, 8.34, 8.55]
    for hist, total, at in ((a, 4872, (2800, 3200)), (b, 3329, (2000,))):
        why = [(400 * n, stop_rule.verdict([x / 100 for x in hist[:n]], 400 * n / total, min(hist) / 100, finishing=True)) for n in range(1, len(hist) + 1)]
        first = next(x for x in why if x[1])
        assert first[1] == 'PLATEAU' and first[0] in at
    # 良くなり続けている・横ばい（誤差の内）なら止めない。始めから大きく崩れたら、これまでどおり「崩れた」
    v = lambda h, p, b=None: stop_rule.verdict(h, p, b, finishing=True)  # noqa: E731
    assert v([0.075, 0.074, 0.073, 0.072, 0.071, 0.070], 0.9, 0.070) is None
    assert v([0.0725, 0.0720, 0.0730, 0.0731, 0.0729, 0.0732, 0.0730, 0.0731, 0.0730, 0.0731], 0.95, 0.0720) is None
    assert v([0.0732, 0.0766, 0.0805], 0.4, 0.0729) is None and v([0.12, 0.13, 0.14], 0.3, 0.0729) == 'DIVERGED'


def test_blend_writes_a_start_for_training(tmp_path):
    """混ぜた重みを、学習の出発点（--init-from）として読める形で書く。平均した重み（EMA）があれば、それを混ぜる。"""
    torch = pytest.importorskip('torch')
    from asr import asr_model as am, mix_eval as mx
    a, b, out = (str(tmp_path / n) for n in ('a.ckpt', 'b.ckpt', 'start.ckpt'))
    torch.save({'state_dict': {'w': torch.tensor([0.0, 10.0])}}, a)
    torch.save({'state_dict': {'w': torch.tensor([9.0, 9.0])}, 'ema': {'avg': {'w': torch.tensor([10.0, 0.0])}}, 'asr_meta': {'train_layers': 17}, 'global_step': 700}, b)
    mx.blend(a, b, 0.7, out)
    got = torch.load(out, map_location='cpu', weights_only=False)
    assert torch.allclose(am.ckpt_weights(got)['w'], torch.tensor([7.0, 3.0])) and got['asr_meta']['train_layers'] == 17 and got['global_step'] == 0


def test_export_reads_the_weights_it_was_given(tmp_path, monkeypatch):
    """スマホ用のファイルを書き出すとき、重みを渡されたら、トークナイザが無くても必ず読む（元のモデルのまま、黙って書き出さない）。"""
    torch = pytest.importorskip('torch')
    from asr import export_onnx as ex
    m, read, f = torch.nn.Linear(1, 1), [], str(tmp_path / 'c.ckpt')
    torch.save({'state_dict': {'w': 1}}, f)
    monkeypatch.setitem(sys.modules, 'asr_model', types.SimpleNamespace(
        build_model=lambda *a, **k: m, apply_freeze=lambda *a: None, ckpt_weights=lambda c: c['state_dict'], load_trainable=lambda model, w: read.append(w)))
    assert ex.load_model('base.nemo', None, f, 17) is m and read == [{'w': 1}]


def test_mix_weights_and_pick():
    """学習前と学習後の重みを混ぜる計算と、学び直したモデルの選び方（探す側の数字だけで選び、確かめる側で、学習なしの候補と比べる）。"""
    torch = pytest.importorskip('torch')
    from asr import mix_eval as mx
    a = {'w': torch.tensor([0.0, 2.0]), 'h': torch.tensor([1.0], dtype=torch.float16), 'n': torch.tensor(3)}
    b = {'w': torch.tensor([1.0, 0.0]), 'h': torch.tensor([3.0], dtype=torch.float16), 'n': torch.tensor(9)}
    m = mx.mix(a, b, 0.75)
    assert m['w'].tolist() == [0.75, 0.5] and m['h'].dtype == torch.float16 and m['h'].item() == 2.5 and m['n'].item() == 9
    assert all(torch.equal(mx.mix(a, b, 1.0)[k], b[k]) for k in b)
    with pytest.raises(ValueError):
        mx.mix(a, {**b, 'x': a['w']}, 0.5)

    def rows(talk, say=50, dev=8, terms=90, short=50, noise=0, foreign=0, behind=30, sure=True):
        zero = {'wrote': 1, 'exact': 0, 'terms': [0, 0]}
        out = [{**zero, 'set': 'eval_explore', 'i': i, 'd': dev, 'n': 100} for i in range(60)]
        out += [{**zero, 'set': 'eval_care2', 'i': i, 'd': 1, 'n': 20, 'terms': [int(i < terms), 1]} for i in range(100)]
        out += [{**zero, 'set': 'eval_short', 'i': i, 'd': 1, 'n': 5, 'exact': int(i < short)} for i in range(100)]
        for s, k in (('eval_silence', 0), ('eval_noise', noise), ('eval_foreign', foreign)):
            out += [{**zero, 'set': s, 'i': i, 'd': 0, 'n': 0, 'wrote': int(i < k)} for i in range(100)]
        side = lambda i: {'side': ('explore', 'confirm')[i % 2]}  # noqa: E731
        out += [{**zero, **side(i), 'set': 'talk', 'i': i, 'd': talk + (i % 3 if i % 2 == 0 or sure else 40 * (i % 4 - 2)), 'n': 100} for i in range(60)]
        out += [{**zero, **side(i), 'set': mx.BEHIND, 'i': i, 'd': behind, 'n': 100} for i in range(60)]
        out += [{**zero, **side(i), 'set': mx.SAY, 'i': i, 'd': 0, 'n': 1, 'exact': int(i < 2 * say)} for i in range(200)]
        return out + [{**zero, 'set': 'number', 'i': i, 'd': 0, 'n': 1, 'exact': 1, 'side': 'explore'} for i in range(10)]
    now, spare = rows(40), rows(31)
    assert mx.table(now)['talk'] == 41 and mx.table(now)['terms'] == 90 and mx.table(now)['say'] == 50 and mx.diff(rows(30), now, 'talk')[0] == -10
    assert mx.diff(rows(40, say=70), now, mx.SAY, 'confirm')[0] == 20                       # 数の言い方は、正答の差
    pick = lambda **res: mx.pick(now, spare, res)  # noqa: E731
    assert pick(a=rows(30, say=70), b=rows(29, say=60)) == 'a'                              # 会話の誤りと数の誤りの合計で選ぶ
    assert pick(a=rows(30, say=70, terms=80), b=rows(29, say=60)) == 'b'                    # 用語が 10 点落ちるものは選ばない
    assert pick(a=rows(30, say=70, foreign=11), b=rows(29, say=60, foreign=10)) == 'b'      # 日本語の声に書いてよいのは 10% まで
    assert pick(a=rows(30, say=70, noise=5), b=rows(29, say=60, dev=8.4)) is None           # 環境音に書く / 読み上げの誤りが増える → 学習なしの候補のまま
    assert pick(a=rows(35, say=70)) is None and pick(a=rows(25, say=30)) is None            # 片方が確かに悪くなるものは使わない
    assert pick(a=rows(31)) is None and pick(a=rows(31, sure=False)) is None                # 確かめる側で、どれも確かに良くはならない
    assert pick(a=rows(31, behind=20)) == 'a' and pick(a=rows(25, behind=31)) is None       # うしろで人が話す所だけ良くなるのも良い。そこが悪くなるものは使わない
    assert pick(a=rows(29, behind=26), b=rows(28, behind=30)) == 'a'                        # うしろで人が話す所の誤りは、合計に半分の重みで入る

    def care(rs, explore, confirm):
        """介護の文を、両方の側 100 本ずつに置きかえる。"""
        zero = {'set': 'eval_care2', 'd': 1, 'n': 20, 'wrote': 1, 'exact': 0}
        return [r for r in rs if r['set'] != 'eval_care2'] + [{**zero, 'i': i, 'side': s, 'terms': [int(i % 100 < k), 1]}
                                                             for s, k, at in (('explore', explore, 0), ('confirm', confirm, 100)) for i in range(at, at + 100)]
    base = care(now, 90, 90)
    assert mx.table(care(now, 88, 92))['terms'] == 90 and mx.table(care(now, 88, 92), 'confirm')['terms'] == 92
    pick2 = lambda a: mx.pick(base, care(spare, 90, 90), {'a': a})  # noqa: E731
    assert pick2(care(rows(25), 88, 91)) == 'a' and pick2(care(rows(25), 87, 90)) is None   # 両方の側を足して、1 点まで
    assert pick2(care(rows(25), 95, 88)) is None                                            # 確かめる側だけで見ても、1 点まで


def test_people_behind_the_reader():
    """読み上げのうしろに重ねる 4 人の声は、決めた差だけ小さく、同じ番号なら毎回同じ（モデルどうしを同じ音で比べるため）。"""
    np = pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    from asr import mix_eval as mx
    rng = np.random.default_rng(0)
    x, voices = .05 * rng.standard_normal(16000).astype(np.float32), [rng.standard_normal(n).astype(np.float32) for n in (9000, 20000, 5000, 7000, 12000)]
    y = mx.people_behind(x, voices, 3)
    assert len(y) == len(x) and np.abs(y).max() < 1 and np.array_equal(y, mx.people_behind(x, voices, 3))
    assert abs(10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2)) - mx.BEHIND_DB) < .2


def test_lower_score_for_writing_nothing():
    """blank の点数だけを下げて、読み終えたら元に戻す。TDT のモデル（最後の出力が blank ではない）には使わない。"""
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from asr import asr_model as am
    last = torch.nn.Linear(2, 3)
    with torch.no_grad():
        last.weight.zero_(); last.bias.copy_(torch.tensor([1.0, 0.0, 2.5]))
    grads = []
    model = SimpleNamespace(eval=lambda: grads.append(torch.is_grad_enabled()),
                            forward=lambda input_signal, input_signal_length: (torch.zeros(len(input_signal), 1, 2), input_signal_length),
                            joint=SimpleNamespace(joint_net=[last], num_extra_outputs=0),
                            decoding=SimpleNamespace(rnnt_decoder_predictions_tensor=lambda encoder_output, encoded_lengths, return_hypotheses:
                                                     ['ab '[int(last(e).argmax())].strip() for e in encoder_output[:, 0]]))
    assert am.transcribe(model, [[0.0] * 9, [0.0] * 5], device='cpu', less=[0, 1, 2]) == [['', ''], ['', ''], ['a', 'a']]
    assert last.bias.tolist() == [1.0, 0.0, 2.5] and grads == [False]      # 読むだけなので、勾配の用意（メモリを使う）はしない
    model.joint.num_extra_outputs = 5
    with pytest.raises(ValueError):
        am.lower_blank(model, 1.0)
