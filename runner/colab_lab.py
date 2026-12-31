"""Colab の GPU か TPU（どちらも 1 台）で、大きな学習（runner/tpu_train.py: 最初からの学び直しと、条件の比べ）を動かす。Kaggle の TPU の順番待ちの代わり。

  python runner/colab_lab.py --max-hours 3

計画は tools/colab_lab.json（書き方は tools/tpu_train.json と同じ。1 台なので、条件は 1 つずつ順に動く）。動いている間に足した計画も拾う。
材料は保管場所から取り、本番には触れない。run が終わるたびに、次の 2 つを保管場所に足す（書く間だけ、取り込みと同じ短い札を立てる）:
  lab_report.tar.gz                   点の表・開発用の問題の訳・実行の記録・自分で書いた行の残った数（own_rows.json）・終わっていない組（unfinished.json）
  adapter_try_lab_<順位>.safetensors   総合点が高い重み（計画の keep 個）。GitHub の CPU で判定にかけられる形。計画に tag があれば lab の代わりに使う（前の回の候補を上書きしない）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colab_lock  # noqa: E402
import lab_share  # noqa: E402
import store  # noqa: E402

ROOT = os.environ.get('LAB_ROOT', '/content/magi')
OUT, PLAN, REPORT, HOLDER = f'{ROOT}/lab_out', 'colab_lab.json', 'lab_report.tar.gz', 'upload-lab'
LOG = '/content/magi_runner.log'  # tools/colab_cell.py が、この実行の表示を書いているファイル


def gather(dst: str) -> list:
    """保管場所に足すものを dst に作る。戻り値 = [(ファイル名, 総合点, run の id, 条件の名前), ...]（点の高い順）。"""
    import tpu_train as T
    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{OUT}/*/result.json'))
    plan = T.read_plan()
    T.note_unfinished()
    top = [(f"adapter_try_{plan.get('tag', 'lab')}_{i}.safetensors", score, rid, v['name']) for i, (score, rid, v) in enumerate(T.ranking(runs)[:plan.get('keep', 3)], 1)]
    for fn, _, rid, name in top:
        shutil.copy2(f'{OUT}/{rid}/{name}/adapter_model.safetensors', f'{dst}/{fn}')
    with open(f'{OUT}/rank.json', 'w', encoding='utf-8') as f:
        json.dump(top, f, ensure_ascii=False)
    with tarfile.open(f'{dst}/{REPORT}', 'w:gz') as t:
        for p in glob.glob(f'{OUT}/*.txt') + glob.glob(f'{OUT}/*.json') + glob.glob(f'{OUT}/*/*.json'):
            t.add(p, os.path.relpath(p, OUT))
    return top


def save() -> bool:
    """いまの成果を保管場所に足す。失敗しても学習は止めない（次の run のあとで、もう一度まとめて置く）。
    何台かで分けて回すとき（TPU_SHARE）は台 0 だけが置く（ほかの台の点と重みも受け取っているので、全体の上位を置ける）。"""
    if (lab_share.share() or (0, 1))[0] != 0:
        return True
    work, lock = f'{ROOT}/lab_save', [sys.executable, f'{HERE}/colab_lock.py']
    try:
        if subprocess.run([*lock, 'wait-free', '20']).returncode or subprocess.run([*lock, 'take', HOLDER]).returncode:
            return False
        try:
            store.pull(work)
            top = gather(work)
            store.push(work, 'Colab の学習の成果（点の表と上位の重み）')
        finally:
            subprocess.run([*lock, 'drop', HOLDER])
        print('💾 成果を保管場所に置きました:', ' / '.join(f'{rid}/{name} {score:+.2f}' for _, score, rid, name in top), flush=True)
        with open(f'{OUT}/unfinished.json', encoding='utf-8') as f:
            lack = json.load(f)
        if lack:
            print(f'⚠️ まだ終わっていない組があります。この順位で候補を選ばないでください: {json.dumps(lack, ensure_ascii=False)}', flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ 成果を保管場所に置けませんでした: {type(e).__name__}: {str(e)[:300]}', flush=True)
        return False


def show_log() -> None:
    """記録の写しを札と同じ場所に置く（途中を、画面を見られない側が読めるように）。ほかの Colab や取り込みの札が立っていれば触らない。"""
    if not colab_lock.is_held(colab_lock.read()):
        colab_lock.write(colab_lock.make('lab', 'lab', held=False), log_path=LOG)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-hours', type=float, default=3.0, help='この時間を過ぎたら、学習を打ち切って成果を置く')
    a = ap.parse_args(argv)
    t0 = time.time()
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle', 'six'])
    store.pull(f'{ROOT}/lab_in')
    if shutil.which('nvidia-smi'):
        os.environ['TPU_GPU'] = '1'
    os.environ.update(TPU_PLAN=PLAN, TPU_PACK=os.path.join(store._side(f'{ROOT}/lab_in'), store.PACK), TPU_OUT=OUT, TPU_TMP=f'{ROOT}/lab',
                      TPU_LIMIT_H=str(a.max_hours - (time.time() - t0) / 3600), XLA_PYTHON_CLIENT_MEM_FRACTION='0.92', PYTHONUNBUFFERED='1')
    print(f'材料を取りました {time.time() - t0:.0f} 秒', flush=True)
    p, mark, saved, shown = subprocess.Popen([sys.executable, '-u', f'{HERE}/tpu_train.py']), f'{OUT}/top.tar', None, time.time()  # top.tar は run が終わるたびに作り直される
    while True:
        over, now = p.poll() is not None, os.path.getmtime(mark) if os.path.exists(mark) else None
        if now != saved and save():
            saved = now
        if over or time.time() - shown > colab_lock.BEAT_S:
            show_log()
            shown = time.time()
        if over:
            break
        time.sleep(10)
    if lab_share.share() and lab_share.share()[0] == 0:  # 最後の run の、ほかの台の分も入れて置き直す
        import tpu_train as T
        plan = T.read_plan()
        runs = sorted(os.path.basename(os.path.dirname(x)) for x in glob.glob(f'{OUT}/*/result.json'))
        lack = lab_share.wait_for(OUT, runs, lab_share.tag(plan), 60 * min(30.0, float(plan.get('share_wait_min', 120))))
        if lack:
            print(f'⚠️ ほかの台の結果が届かないまま置きます: {lack}', flush=True)
        save()
    print(f'🕒 終わり（{(time.time() - t0) / 60:.0f} 分）終了コード {p.returncode}', flush=True)
    return p.returncode


if __name__ == '__main__':
    raise SystemExit(main())
