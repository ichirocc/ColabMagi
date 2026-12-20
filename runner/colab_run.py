"""Colab から Kaggle と同じステージを動かす（Kaggle の週の GPU 枠・12 時間上限を使わない別の計算場所）。

  python runner/colab_run.py --stages cpo,loop,gate      # 強化ラウンド（合格せず次の作戦があれば、時間内で続ける）
  python runner/colab_run.py --stages gate               # 判定だけ
  python runner/colab_run.py --stages train,loop,gate    # 一から学習

Kaggle との共存:
- 入出力は同じ保管場所 magi-store。ステージが 1 つ終わるたびに保存するので、Colab が切れても終わった分は残る
  （次に同じセルを実行すると、終わっていないステージから続ける）。
- 同時に書き換えないよう、開始前に Kaggle 側のノートブックが動いていないことを確かめ、札（colab_lock）を立てる。
- 本番は書き換えない（合格しても承認待ち pending_promotion/ に置くだけ）。
- GPU が 1 枚だと判定役 LLM（7B）が載らない。その場合は「合格」にせず、Kaggle（T4 2 枚）での再判定に回す。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colab_lock  # noqa: E402
import kaggle_gpu  # noqa: E402
import store  # noqa: E402

PIP = ['transformers>=4.56', 'peft', 'accelerate', 'datasets', 'huggingface-hub', 'sentencepiece', 'gguf', 'safetensors', 'sacrebleu']
ROUND = 'cpo,loop,gate'


def next_stages(stages: list, res: dict, rc: int) -> str:
    """次に続けて動かすステージ（'' = ここで終わり）。Actions の自動続行（kaggle_gpu.next_stages）と同じ規則。"""
    if rc != 0:
        return ''
    return kaggle_gpu.next_stages(dict(res, stages=stages), 0)


MARK = os.path.join('magi_flags', 'colab_chain.json')
MARK_MAX_AGE_S = 24 * 3600  # 古い印では再開しない（その間に Kaggle 側で別の実行が進んでいるかもしれない）


def read_mark(work: str) -> dict:
    try:
        return json.load(open(os.path.join(work, MARK), encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def write_mark(work: str, mark: dict) -> None:
    os.makedirs(os.path.join(work, 'magi_flags'), exist_ok=True)
    json.dump(mark, open(os.path.join(work, MARK), 'w', encoding='utf-8'), ensure_ascii=False)


def resume_queue(requested: str, mark: dict, now: float | None = None) -> list:
    """前回、同じ依頼の途中で切れていたら残りのステージ。そうでなければ依頼どおり。"""
    rest = [s for s in (mark.get('rest') or []) if s]
    fresh = (now if now is not None else time.time()) - float(mark.get('ts') or 0) < MARK_MAX_AGE_S
    if mark.get('requested') == requested and rest and fresh:
        return rest
    return [s for s in requested.split(',') if s]


def _gpu_count() -> int:
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
        return len([ln for ln in out.splitlines() if ln.startswith('GPU ')])
    except OSError:
        return 0


def _kaggle_busy() -> str:
    """Kaggle 側の翻訳ノートブックが動いていれば、その状態の文字列。"""
    try:
        s = store._kaggle('kernels', 'status', store._dataset().rsplit('/', 1)[0] + '/' + kaggle_gpu.KERNEL_SLUG)
    except RuntimeError as e:
        s = str(e)
    return s.strip() if any(w in s.lower() for w in ('running', 'queued')) else ''


def _tee(cmd: list, log_path: str, env: dict) -> int:
    with open(log_path, 'a', encoding='utf-8') as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
        for ln in p.stdout:
            sys.stdout.write(ln); sys.stdout.flush()
            lf.write(ln)
        return p.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default=ROUND)
    ap.add_argument('--max-hours', type=float, default=8.0, help='この時間を過ぎたら、新しいラウンドは始めない')
    ap.add_argument('--root', default='/content/magi')
    ap.add_argument('--skip-pip', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    n_gpu = _gpu_count()
    if n_gpu == 0:
        print('❌ GPU がありません。Colab のメニュー「ランタイム → ランタイムのタイプを変更」で GPU（T4 など）を選んでください')
        return 2
    if not a.skip_pip:  # Kaggle と同じ: 1 回の pip でまとめて入れる（Colab 標準の kaggle は古いので一緒に更新）
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle', 'six', *PIP])
    busy = _kaggle_busy()
    if busy:
        print(f'⛔ Kaggle 側で翻訳の学習が動いています（{busy}）。同時には動かしません。終わってからもう一度実行してください')
        return colab_lock.BUSY_RC
    stages = [s.strip() for s in a.stages.split(',') if s.strip()]
    holder = f'colab-{int(t0)}'
    prev = colab_lock.read()
    if colab_lock.is_held(prev):
        print(f"⚠️ 前の Colab の札が残っています（{prev.get('stages')}・期限 {prev.get('until_utc')}）。切れた実行の続きなら問題ありません。"
              '別の Colab がいま動いているなら、このセルを止めてください', flush=True)
    colab_lock.write(colab_lock.make(holder, ','.join(stages)))
    state = {'stages': ','.join(stages), 'stop': False}

    def _beat():  # 長いステージ（一から学習・判定）でも札が切れないよう、動いている間は期限を延ばし続ける
        while not state['stop']:
            for _ in range(colab_lock.BEAT_S // 5):
                if state['stop']:
                    return
                time.sleep(5)
            colab_lock.write(colab_lock.make(holder, state['stages']))
    threading.Thread(target=_beat, daemon=True).start()
    work, logs = f'{a.root}/work', f'{a.root}/logs'
    for d in (work, logs):
        os.makedirs(d, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', MAGI_FP16='0', MAGI_FLAG_DIR=f'{work}/magi_flags',
               MAGI_MODEL_REVISION=kaggle_gpu.MODEL_REVISION, MAGI_SEMANTIC_REQUIRED='1')
    env.setdefault('CUDA_VISIBLE_DEVICES', '0')
    if n_gpu >= 2:
        env['MAGI_DDP_DEVICES'] = ','.join(str(i) for i in range(n_gpu))
    print(f'GPU: {n_gpu} 枚 / ステージ: {stages} / 新しいラウンドを始めるのは開始から {a.max_hours} 時間まで', flush=True)
    rc, hop, full_log = 0, 0, f"{logs}/{time.strftime('%Y%m%d_%H%M', time.gmtime())}_colab-{'-'.join(stages)}_{holder}.txt"
    requested, queue, done_all = ','.join(stages), list(stages), []
    try:
        store.pull(work)
        queue = resume_queue(requested, read_mark(work))
        if queue != stages:
            print(f'⏯️ 前回の続きから再開します: {queue}（{requested} のうち終わった分は保存済み）', flush=True)
        while queue and hop < 36:
            hop += 1
            st = queue[0]
            res_json = f'{a.root}/result_{hop}.json'
            # 1 ステージずつ動かす。ステージが終わると保管場所に保存され、そのとき「残り」の印も一緒に保存される
            env['MAGI_CHAIN_MARK'] = json.dumps({'requested': requested, 'rest': queue[1:], 'holder': holder, 'ts': int(time.time())})
            rc = _tee([sys.executable, '-u', f'{HERE}/run_stage.py', '--stage', st, '--work-dir', work,
                       '--out-dir', f'{a.root}/out', '--extract-dir', f'{a.root}/data', '--result-json', res_json], full_log, env)
            res = json.load(open(res_json, encoding='utf-8')) if os.path.isfile(res_json) else {}
            print('RESULT', json.dumps(dict(res, returncode=rc, where='colab'), ensure_ascii=False), flush=True)
            if rc != 0 or st not in (res.get('done') or []):
                print(f'❌ {st} が終わりませんでした（終了コード {rc}）。もう一度このセルを実行すると、このステージからやり直します')
                break
            done_all.append(st)
            queue = queue[1:]
            if res.get('promoted'):
                print('✅ ゲート合格。本番には反映していません（承認待ち）')
                queue = []
            elif res.get('round_stop'):
                queue = []
            elif not queue:
                nxt = next_stages([st], res, rc)
                if nxt and (time.time() - t0) / 3600 > a.max_hours:
                    print(f'⏹️ {a.max_hours} 時間を過ぎたので、次（{nxt}）は始めません。もう一度このセルを実行すると次のラウンドを始めます')
                elif nxt:
                    requested, queue = nxt, nxt.split(',')
            state['stages'] = ','.join(queue)
        try:  # ログ全体を保管場所に残す（Kaggle の実行と同じ logs/）。最後まで終わっていれば「残り」の印も消す
            store.pull(work)
            if os.path.isfile(full_log):
                os.makedirs(f'{work}/logs', exist_ok=True)
                shutil.copy2(full_log, f'{work}/logs/{os.path.basename(full_log)}')
            if not queue:
                write_mark(work, {'requested': requested, 'rest': [], 'holder': holder, 'ts': int(time.time())})
            store.push(work, f"colab {','.join(done_all) or '-'}: 実行ログ")
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ ログの保存を省略: {type(e).__name__}: {str(e)[:200]}')
    finally:
        state['stop'] = True
        colab_lock.write(colab_lock.make(holder, '', held=False))
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
