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
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colab_lock  # noqa: E402
import colab_next  # noqa: E402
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


def regate_only(work: str) -> str:
    """前回の判定が「測れなかった条件がある」だけで止まり、候補がそのときのままなら、学習はやり直さず判定だけをやり直す。
    戻り値は理由（'' = 当てはまらない）。判定役 LLM が環境の都合で動かなかったときに、同じ候補を測り直すため。"""
    sem = os.path.join(work, 'stat_eval_semantic_adapter_reboot_v2.json')
    adp = os.path.join(work, 'adapter_reboot_v2', 'adapter_model.safetensors')
    try:
        if not (os.path.isfile(sem) and os.path.isfile(adp)) or os.path.getmtime(sem) < os.path.getmtime(adp):
            return ''
        d = json.load(open(sem, encoding='utf-8'))
        fails = [str(x) for x in ((d.get('guard') or {}).get('fails') or [])]
        if fails and all('未測定' in x for x in fails):
            return fails[0]
    except (OSError, ValueError):
        pass
    return ''


REGATE_DONE = 'magi_flags/regate_done.json'


def regate_token(work: str, rules_path: str) -> str:
    """判定の規則を変えたあと、同じ候補を判定だけやり直すための 1 回きりの合図（rules の colab.regate_token）。
    まだ使っていない合図があり、候補が前回の判定のときのままなら、その合図を返す（'' = 当てはまらない）。"""
    try:
        tok = str((json.load(open(rules_path, encoding='utf-8')).get('colab') or {}).get('regate_token') or '')
        if not tok:
            return ''
        done_p = os.path.join(work, REGATE_DONE)
        done = json.load(open(done_p, encoding='utf-8')).get('token') if os.path.isfile(done_p) else ''
        rep = os.path.join(work, 'stat_eval_2000_reboot_v2.json')
        adp = os.path.join(work, 'adapter_reboot_v2', 'adapter_model.safetensors')
        if tok == done or not (os.path.isfile(rep) and os.path.isfile(adp)) or os.path.getmtime(rep) < os.path.getmtime(adp):
            return ''
        return tok
    except (OSError, ValueError):
        return ''


def round_hours(max_hours: float, rules_path: str) -> float:
    """新しいラウンドを始めてよいのは開始から何時間までか。ノートの MAX_HOURS と、rules の colab.new_round_within_hours（音声の Colab と
    交代で使うための取り決め）の短いほう。"""
    try:
        v = (json.load(open(rules_path, encoding='utf-8')).get('colab') or {}).get('new_round_within_hours')
    except (OSError, ValueError):
        v = None
    return min(max_hours, float(v)) if v else max_hours


def mark_regate_done(work: str, tok: str) -> None:
    os.makedirs(os.path.join(work, 'magi_flags'), exist_ok=True)
    json.dump({'token': tok, 'ts': int(time.time())}, open(os.path.join(work, REGATE_DONE), 'w', encoding='utf-8'))


def _code_sha() -> str:
    """いま動いているコードの版（どの修正が入った実行かをログから分かるように）。"""
    try:
        return subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip() or '?'
    except OSError:
        return '?'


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


class _Tee:
    """画面とログファイルの両方に書く。1 行ごとに書き出すので、10 分ごとの写し（ファイル渡し）が途中の行まで読める。"""

    def __init__(self, stream, path: str):
        self._s, self._f = stream, open(path, 'a', encoding='utf-8')

    def write(self, x: str) -> int:
        self._s.write(x)
        try:
            self._f.write(x)
        except (OSError, ValueError):
            pass
        return len(x)

    def flush(self) -> None:
        self._s.flush()
        try:
            self._f.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, k):
        return getattr(self._s, k)


def _tee(cmd: list, env: dict) -> int:
    """子プロセスの出力を 1 行ずつ sys.stdout（= 画面とログ）へ流す。"""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
    for ln in p.stdout:
        sys.stdout.write(ln)
        sys.stdout.flush()
    return p.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default=ROUND)
    ap.add_argument('--max-hours', type=float, default=8.0, help='この時間を過ぎたら、新しいラウンドは始めない')
    ap.add_argument('--root', default='/content/magi')
    ap.add_argument('--skip-pip', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    rules_path = os.path.join(os.path.dirname(HERE), 'pipeline', 'reboot_v2_rules.json')
    a.max_hours = round_hours(a.max_hours, rules_path)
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
    os.environ['MAGI_HOLDER'] = holder   # 続けて動かす音声に、終わった翻訳の札の名前を伝える（colab_next.py）
    prev = colab_lock.read()
    if colab_lock.is_held(prev) and colab_lock.is_asr(prev):
        print(f"⛔ 音声の Colab が動作中です（期限 {prev.get('until_utc')}）。無料の Colab は GPU 1 枚なので同時には動かしません。"
              '音声が終わってから、もう一度このセルを実行してください', flush=True)
        return colab_lock.BUSY_RC
    if colab_lock.is_held(prev) and colab_lock.is_upload(prev):
        # 新しいデータの取り込み（数分）が保管場所を書いている → 終わるのを待ってから始める（新しいデータで学習するため）
        print(f"⏳ 新しいデータを保管場所へ取り込み中です（{prev.get('holder')}）。終わるまで待ってから始めます（最長 {colab_lock.UPLOAD_TTL_S // 60} 分）", flush=True)
        colab_lock.wait_free(colab_lock.UPLOAD_TTL_S + 60, poll_s=20)
        prev = colab_lock.read()
        print('✅ 取り込みが終わりました。始めます', flush=True)
    if colab_lock.is_held(prev):
        print(f"⚠️ 前の Colab の札が残っています（{prev.get('stages')}・期限 {prev.get('until_utc')}）。切れた実行の続きなら問題ありません。"
              '別の Colab がいま動いているなら、このセルを止めてください', flush=True)
    work, logs = f'{a.root}/work', f'{a.root}/logs'
    for d in (work, logs):
        os.makedirs(d, exist_ok=True)
    full_log = f"{logs}/{time.strftime('%Y%m%d_%H%M', time.gmtime())}_colab-{'-'.join(stages)}_{holder}.txt"
    real_stdout = sys.stdout
    sys.stdout = _Tee(real_stdout, full_log)  # ここから先の表示（このスクリプト自身の案内も）はログにも残す
    print(f"🕒 開始 {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC / {holder} / コード {_code_sha()}", flush=True)
    state = {'stages': ','.join(stages), 'now': '', 'done': [], 'stop': False}
    kick = threading.Event()

    def _publish(held: bool = True) -> None:
        """札を書く（期限の延長）。実行ログの写しも同じ場所に置く = 画面を見られない側へのファイル渡し。"""
        lock = colab_lock.make(holder, state['stages'], held=held)
        lock.update(stage_now=state['now'], done=list(state['done']), started=int(t0), log_name=os.path.basename(full_log))
        colab_lock.write(lock, log_path=full_log)

    _publish()

    def _beat():  # 長いステージ（一から学習・判定）でも札が切れないよう、動いている間は期限を延ばし続ける
        while not state['stop']:
            kick.wait(colab_lock.BEAT_S)  # 10 分ごと。ステージの変わり目は kick ですぐ
            kick.clear()
            if state['stop']:
                return
            try:
                _publish()
            except Exception as e:  # noqa: BLE001  札の更新の失敗で学習を止めない
                print(f'⚠️ 札の更新を省略: {type(e).__name__}: {str(e)[:160]}', flush=True)
    threading.Thread(target=_beat, daemon=True).start()
    env = dict(os.environ, PYTHONUNBUFFERED='1', MAGI_FP16='0', MAGI_FLAG_DIR=f'{work}/magi_flags',
               MAGI_MODEL_REVISION=kaggle_gpu.MODEL_REVISION, MAGI_SEMANTIC_REQUIRED='1')
    env.setdefault('CUDA_VISIBLE_DEVICES', '0')
    if n_gpu >= 2:
        env['MAGI_DDP_DEVICES'] = ','.join(str(i) for i in range(n_gpu))
    print(f'GPU: {n_gpu} 枚 / ステージ: {stages} / 新しいラウンドを始めるのは開始から {a.max_hours} 時間まで', flush=True)
    rc, hop, failed = 0, 0, False
    requested, queue, done_all = ','.join(stages), list(stages), []
    try:
        store.pull(work)
        queue = resume_queue(requested, read_mark(work))
        if queue != stages:
            print(f'⏯️ 前回の続きから再開します: {queue}（{requested} のうち終わった分は保存済み）', flush=True)
        elif requested == ROUND:
            _why = regate_only(work)
            _tok = '' if _why else regate_token(work, rules_path)
            if _tok:
                mark_regate_done(work, _tok)
                requested, queue = 'gate', ['gate']
                print(f'🔁 判定の規則が変わりました（{_tok}）。候補は同じなので、学習はせず判定だけをやり直します', flush=True)
            if _why:
                requested, queue = 'gate', ['gate']
                print(f'🔁 前回の判定は測れなかった条件で止まりました（{_why[:80]}）。候補は同じなので、学習はせず判定だけをやり直します', flush=True)
        while queue and hop < 36:
            hop += 1
            st = queue[0]
            res_json = f'{a.root}/result_{hop}.json'
            # 1 ステージずつ動かす。ステージが終わると保管場所に保存され、そのとき「残り」の印も一緒に保存される
            env['MAGI_CHAIN_MARK'] = json.dumps({'requested': requested, 'rest': queue[1:], 'holder': holder, 'ts': int(time.time())})
            state['now'] = st
            kick.set()
            print(f"▶️ ステージ {st} 開始 {time.strftime('%H:%M:%S', time.gmtime())} UTC（開始から {(time.time() - t0) / 60:.0f} 分）", flush=True)
            rc = _tee([sys.executable, '-u', f'{HERE}/run_stage.py', '--stage', st, '--work-dir', work,
                       '--out-dir', f'{a.root}/out', '--extract-dir', f'{a.root}/data', '--result-json', res_json], env)
            res = json.load(open(res_json, encoding='utf-8')) if os.path.isfile(res_json) else {}
            print('RESULT', json.dumps(dict(res, returncode=rc, where='colab'), ensure_ascii=False), flush=True)
            if rc != 0 or st not in (res.get('done') or []):
                print(f'❌ {st} が終わりませんでした（終了コード {rc}）。もう一度このセルを実行すると、このステージからやり直します')
                failed = True
                break
            done_all.append(st)
            state['done'] = list(done_all)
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
            if not failed:
                colab_next.mark(colab_next.SAVED)
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ ログの保存を省略: {type(e).__name__}: {str(e)[:200]}')
    except BaseException as e:  # 止めた（■）・例外で終わるときも、理由をログの写しに残す
        print(f"⏹️ 中断: {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-1500:]}", flush=True)
        raise
    finally:
        print(f"🕒 終了 {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC（{(time.time() - t0) / 60:.0f} 分）/ 済み {done_all} / 終了コード {rc}", flush=True)
        state['stop'], state['now'], state['stages'] = True, '', ''
        kick.set()
        try:
            _publish(held=False)  # 札を下ろす。最後までのログの写しも置く
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ 札を下ろせませんでした（90 分で自動的に無効になります）: {type(e).__name__}: {str(e)[:160]}')
        sys.stdout.flush()
        sys.stdout = real_stdout
    return rc


if __name__ == '__main__':
    if sys.argv[1:2] == ['--after']:   # 翻訳が終わったあとの続き（colab_next.py）
        raise SystemExit(colab_next.after(int(sys.argv[2]), sys.argv[3:]))
    colab_next.clear_marks()
    colab_next.save_pip()
    _rc = main()
    colab_next.hand_over(_rc, sys.argv[1:])
    colab_next.release(_rc)
    raise SystemExit(_rc)
