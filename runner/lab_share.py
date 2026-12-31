"""1 つの計画（tools/colab_lab.json など）を、Colab の何台かで分けて回すときの受け渡し。環境変数 TPU_SHARE=k/M（台 k、全部で M 台）。

  - 台 k は、各 run の条件のうち 番号 % M == k のものだけを学ぶ（mine）。1 台（TPU_SHARE なし）のときは今と同じ。
  - run が終わるたびに、その run の点（result.json を result_part_<k>.json の名前で）と重みを、台 k だけが書く非公開の
    データセット <KAGGLE_USERNAME>/magi-lab-<札>-<k> に置く（publish）。保管場所（magi-store）と札は使わない＝本番に触れず、台どうしで待ち合わない。
  - from_best・from・mixes で前の run を読む run は、ほかの台の点と重みがそろうまで取り直して待つ（wait_for）。
    そろってから選ぶので、選ばれる条件は 1 台で回したときと同じ。待ちの上限を過ぎたら、その run は選ばずに止まる
    （計画の run に "partial_ok": true があれば、届いた分だけで選んで進む。tpu_train.ready）。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import tarfile
import time

PACK = 'share.pack'  # 拡張子を .tar にしない（Kaggle がアーカイブを勝手に展開するため。store.py と同じ）


def share() -> tuple[int, int] | None:
    """TPU_SHARE=k/M → (k, M)。無い・1 台なら None。"""
    s = os.environ.get('TPU_SHARE', '').strip()
    if not s:
        return None
    k, m = (int(x) for x in s.split('/'))
    if not 0 <= k < m:
        raise ValueError(f'TPU_SHARE={s}: 台の番号は 0 から {m - 1}')
    return (k, m) if m > 1 else None


def mine(variants: list) -> list:
    sh = share()
    return list(variants) if sh is None else [v for i, v in enumerate(variants) if i % sh[1] == sh[0]]


def needs(run: dict) -> list:
    """この run が点や重みを読む、前の run。"""
    out = list(run.get('from_best') or [])
    for v in run.get('variants') or []:
        out += [r for r in v.get('from') or [] if r not in out]
    return out


def tag(plan: dict) -> str:
    return os.environ.get('TPU_SHARE_TAG') or str(plan.get('tag') or 'lab')


def slug(t: str, k: int) -> str:
    import store
    return f"{store._dataset().split('/')[0]}/magi-lab-{t}-{k}"


def _part(rid_dir: str, k: int) -> str:
    return os.path.join(rid_dir, f'result_part_{k}.json')


def publish(out: str, rids: list, t: str, kaggle=None) -> None:
    """自分の台の、終わった run 全部（点と重み）を 1 つのファイルにして、自分のデータセットの新しい版にする。"""
    import store
    kaggle = kaggle or store._kaggle
    k = share()[0]
    side = os.path.join(out, f'_share_{k}')
    shutil.rmtree(side, ignore_errors=True)
    os.makedirs(side)
    with tarfile.open(os.path.join(side, PACK), 'w') as tf:
        for rid in rids:
            d = os.path.join(out, rid)
            if not os.path.exists(os.path.join(d, 'result.json')):
                continue
            tf.add(os.path.join(d, 'result.json'), f'{rid}/result_part_{k}.json')
            for v in json.load(open(os.path.join(d, 'result.json'), encoding='utf-8'))['run']['variants']:
                if os.path.isdir(os.path.join(d, v['name'])):
                    tf.add(os.path.join(d, v['name']), f"{rid}/{v['name']}")
    with open(os.path.join(side, 'dataset-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({'title': f'magi-lab-{t}-{k}', 'id': slug(t, k), 'licenses': [{'name': 'other'}]}, f)
    try:
        kaggle('datasets', 'version', '-p', side, '-m', f'run {rids[-1] if rids else "-"}', '-q', timeout=1800)
    except RuntimeError as e:
        if 'not found' not in str(e).lower() and '404' not in str(e):
            raise
        kaggle('datasets', 'create', '-p', side, '-q', timeout=1800)  # 初めての台（非公開で作られる）
    shutil.rmtree(side, ignore_errors=True)


def fetch(out: str, t: str, kaggle=None) -> None:
    """ほかの台のデータセットを取り、まだ無い run の点と重みを out に足す（自分の台のものと名前は重ならない）。"""
    import store
    kaggle = kaggle or store._kaggle
    k, m = share()
    for j in range(m):
        if j == k:
            continue
        tmp = os.path.join(out, f'_peer_{j}')
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            kaggle('datasets', 'download', slug(t, j), '-p', tmp, '--force', '-q', timeout=1800)
        except RuntimeError as e:
            print(f'ℹ️ 台 {j} のものはまだありません: {str(e)[:160]}', flush=True)
            continue
        for p in glob.glob(os.path.join(tmp, '**', PACK), recursive=True):
            with tarfile.open(p) as tf:
                for mem in tf.getmembers():
                    if os.path.isabs(mem.name) or '..' in mem.name.split('/'):
                        continue
                    if not os.path.exists(os.path.join(out, mem.name)):
                        tf.extract(mem, out)
        shutil.rmtree(tmp, ignore_errors=True)


def missing(out: str, rids: list) -> list:
    """そろっていない (run, 台)。"""
    k, m = share()
    return [(r, j) for r in rids for j in range(m)
            if not os.path.exists(os.path.join(out, r, 'result.json') if j == k else _part(os.path.join(out, r), j))]


def wait_for(out: str, rids: list, t: str, limit_s: float, kaggle=None, sleep=time.sleep) -> list:
    """rids の点がほかの台からも届くまで取り直す。戻り値 = 上限まで待っても届かなかった (run, 台)。"""
    t0 = time.time()
    while True:
        fetch(out, t, kaggle)
        lack = missing(out, rids)
        if not lack or time.time() - t0 > limit_s:
            return lack
        print(f'⏳ ほかの台の結果を待ちます: {lack}', flush=True)
        sleep(120)


def results(rid_dir: str) -> list:
    """run の点のファイル（自分の台の result.json と、ほかの台の result_part_*.json）。"""
    return sorted(glob.glob(os.path.join(rid_dir, 'result.json')) + glob.glob(os.path.join(rid_dir, 'result_part_*.json')))
