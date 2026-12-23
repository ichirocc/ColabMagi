"""翻訳の Colab が終わったあと、同じ Colab で音声の学習を続けて動かす（利用者が ▶ を押すのを 1 回にするため）。

- 続けるかどうかは rules の colab.then_asr で決める。翻訳が終わった時点の最新のコードと設定を取り直してから読むので、
  翻訳が動いている間に切り替えても効く。
- 音声の中身は音声のノートブック（asr_colab_run.ipynb）と同じ: 音声のブランチを取ってきて asr/colab_asr.py run を動かす。
  PID とログの置き場所も同じ。画面（翻訳のノートブックのセル）にも流し、「⏹ 学習を止める」ボタンは音声にも効く。
  下ろしたばかりの札は古いまま読まれることがあるので、終わった翻訳の札の名前を --after で渡す（音声の担当との取り決め）。
- 音声の準備がまだのとき（go が false）は、wait_until（UTC）まで 2 分ごとに最新の設定を見て待つ。間に合わなければ、始めずに終わる。
- 翻訳が失敗で終わっていたら、音声のあとに最新のコードで 1 回だけやり直す（途中保存から続く）。
- `python runner/colab_next.py` = 音声の学習だけを動かす（tools/colab_remote.json の stages を asr にしたとき。続けるかどうかの設定には関係なく動く）。
"""
from __future__ import annotations

import calendar
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colab_lock  # noqa: E402

CONTENT = '/content'
SAVED, ASR_SAVED = 'magi_saved', 'asr_saved'   # 翻訳・音声の結果を保管場所へ保存し終えた印（音声の印は asr/colab_asr.py が置く）
RELEASE = 'magi_release'                 # この Colab に用がなくなった印。ノートブックはこれを見て GPU を返す
URL = 'https://github.com/ichirocc/ColabMagi.git'
RAM_DISK = '/dev/shm/magi_fast_cache'   # 翻訳の作業場所（RAM 上）。残すと音声の学習データの先読みに使えるメモリが減る
NEED_GB = 60                             # 音声の学習に要るディスクの空き
OURS = re.compile(r'^(MAGI_|PYTORCH_|HF_|PYTHONPATH$|CUDA_VISIBLE_DEVICES$)')   # 音声には渡さない環境変数


def pip_list() -> dict:
    """いま入っている Python の部品と版。"""
    r = subprocess.run([sys.executable, '-m', 'pip', 'list', '--format=json', '--disable-pip-version-check'], capture_output=True, text=True)
    try:
        return {re.sub(r'[-_.]+', '-', p['name']).lower(): p['version'] for p in json.loads(r.stdout)}
    except (ValueError, KeyError, TypeError):
        return {}


def save_pip() -> None:
    """何も入れていない最初の状態を 1 回だけ書き留める（同じ Colab で 2 回目に動かしたときは上書きしない）。"""
    p = f'{CONTENT}/magi_pip_before.json'
    try:
        if not os.path.exists(p):
            have = pip_list()
            if have:
                json.dump(have, open(p, 'w'))
    except OSError as e:   # 書き留められなくても、翻訳の学習はそのまま始める
        print(f'ℹ️ 部品の一覧を書き留められませんでした: {e}', flush=True)


def pip_diff(before: dict, now: dict) -> tuple:
    """(元の版で入れ直すもの, 消すもの)。"""
    return [f'{k}=={v}' for k, v in sorted(before.items()) if now.get(k) != v], sorted(k for k in now if k not in before)


def undo_pip() -> None:
    """翻訳のために入れた・上げた部品を、始める前の版に戻す（音声がいつもと同じ環境から始められるように）。失敗しても続ける。"""
    try:
        before = json.load(open(f'{CONTENT}/magi_pip_before.json'))
    except (OSError, ValueError):
        return
    back, gone = pip_diff(before, pip_list())
    if len(back) > 60:   # 一覧が取れていないときなど。大量の入れ直しはしない
        print(f'ℹ️ 部品は戻さずに進みます（違いが {len(back)} 件）', flush=True)
        return

    def pip(*a) -> bool:
        return subprocess.run([sys.executable, '-m', 'pip', *a], capture_output=True, text=True).returncode == 0
    if gone:
        pip('uninstall', '-y', *gone)
    put = ['install', '-q', '--no-deps']
    if back and not pip(*put, *back):   # 1 つでも手に入らない版（Colab 独自のもの）があると、まとめては入らない → 1 つずつ
        back = [x for x in back if not pip(*put, x)]
        if back:
            print(f'ℹ️ 元の版に戻せなかった部品（そのまま続けます）: {" ".join(back)}', flush=True)
    print(f'🧹 部品を始める前の版に戻しました（違いは {len(pip_diff(before, pip_list())[0])} 件）', flush=True)


def refresh() -> bool:
    """自分のコードを、ブランチの最新に入れ替える。取れなければ今のまま。"""
    root = os.path.dirname(HERE)

    def git(*a) -> subprocess.CompletedProcess:
        return subprocess.run(['git', '-C', root, *a], capture_output=True, text=True, timeout=120)
    try:
        br = git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()
        return bool(br) and br != 'HEAD' and git('fetch', '-q', 'origin', br).returncode == 0 and git('reset', '-q', '--hard', 'FETCH_HEAD').returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def conf() -> dict:
    try:
        c = json.load(open(os.path.join(os.path.dirname(HERE), 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8'))
        return (c.get('colab') or {}).get('then_asr') or {}
    except (OSError, ValueError):
        return {}


def swap(argv: list) -> None:
    """プロセス番号はそのままで、新しいコードの colab_run.py に入れ替わる（ノートブックは番号で動作中かを見ている）。"""
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, '-u', os.path.join(HERE, 'colab_run.py'), *argv])


def mark(name: str) -> None:
    open(f'{CONTENT}/{name}', 'w').close()


def clear_marks() -> None:
    for x in (SAVED, RELEASE):
        if os.path.exists(f'{CONTENT}/{x}'):
            os.remove(f'{CONTENT}/{x}')


def release(rc: int) -> None:
    """翻訳と、続けて動かした音声の両方を保存し終えたら、GPU を返してよい印を置く（つないだままだと、何もしていなくてもユニットが減り続ける）。
    保存できなかったものがあれば置かない: 途中経過がこの Colab にだけ残っているかもしれない。"""
    have = set(os.listdir(CONTENT)) if os.path.isdir(CONTENT) else set()
    if rc == 0 and SAVED in have and (ASR_SAVED in have or 'asr_runner.pid' not in have):
        mark(RELEASE)


def hand_over(rc: int, argv: list) -> None:
    """翻訳が終わった直後に呼ぶ。続ける設定なら、最新のコードで after() へ移る（戻らない）。"""
    if os.environ.get('MAGI_RETRY') or rc in (2, colab_lock.BUSY_RC):   # GPU なし・ほかが使用中は、続けても同じ
        return
    refresh()
    if conf().get('enabled'):
        swap(['--after', str(rc), *argv])


def follow(p: subprocess.Popen, log: str, poll_s: float = 3.0, grace_s: float = 240) -> int:
    """音声の記録を画面にも流しながら終わりを待つ。止めるボタンが押されたら音声にも伝え、ドライブへの最後の写しが済むのを待ってから止まる。"""
    pos, stop = 0, None

    def tell(sig) -> None:
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
    while True:
        try:
            done = p.poll() is not None
            with open(log, 'rb') as f:
                f.seek(pos)
                b = f.read()
            pos += len(b)
            if b:
                sys.stdout.write(b.decode('utf-8', 'replace'))
                sys.stdout.flush()
            elif done:
                break
            if stop and time.time() - stop > grace_s:
                tell(signal.SIGKILL)
            time.sleep(0 if done else poll_s)
        except KeyboardInterrupt:
            if stop is None:
                stop = time.time()
                tell(signal.SIGINT)
    if stop:
        raise KeyboardInterrupt
    return p.returncode


def gpu_used_mb() -> int:
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True)
        return max(int(x) for x in r.stdout.split())
    except (OSError, ValueError):
        return 0


def make_room(ok: bool, wait_s: float = 120) -> None:
    """翻訳のプロセスが GPU に残っていないことを確かめ、メモリとディスクを空ける。ok = 翻訳が最後まで終わって保存も済んでいる。"""
    t = time.time()
    while gpu_used_mb() > 1500 and time.time() - t < wait_s:
        time.sleep(5)
    if gpu_used_mb() > 1500:   # 翻訳の子が残っている（このファイルと同じフォルダのコードを動かしているものだけを止める）
        subprocess.run(['pkill', '-9', '-f', os.path.join(HERE, 'run_stage.py')])
        time.sleep(10)
    shutil.rmtree(RAM_DISK, ignore_errors=True)
    for d in [f'{CONTENT}/magi_fast_cache'] + ([f'{CONTENT}/magi'] if ok else []):   # 取り直せるもの → 保管場所に保存済みのもの
        if shutil.disk_usage(CONTENT).free < NEED_GB * 1e9:
            shutil.rmtree(d, ignore_errors=True)
    print(f'GPU の使用中メモリ {gpu_used_mb()} MB / ディスクの空き {shutil.disk_usage(CONTENT).free / 1e9:.0f} GB', flush=True)


def run_asr(cfg: dict) -> int:
    code = f'{CONTENT}/asr_code/ColabMagi'
    shutil.rmtree(os.path.dirname(code), ignore_errors=True)
    os.makedirs(os.path.dirname(code))
    if subprocess.run(['git', 'clone', '-q', '-b', cfg['branch'], cfg.get('url', URL), code]).returncode:
        print('⚠️ 音声のコードを取れませんでした。音声のノートブックから始めてください', flush=True)
        return 1
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle'], check=False)
    log, rc = f'{CONTENT}/asr_runner.log', 1
    cmd = [sys.executable, '-u', f'{code}/asr/colab_asr.py', 'run', '--max-hours', str(cfg.get('max_hours', 6))]
    if os.environ.get('MAGI_HOLDER'):
        cmd += ['--after', os.environ['MAGI_HOLDER']]
    env = {k: v for k, v in os.environ.items() if not OURS.match(k)}
    for k in range(4):   # ほかが使用中と読めたとき（札の行き違いなど）は、少し待ってやり直す
        with open(log, 'wb') as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        with open(f'{CONTENT}/asr_runner.pid', 'w') as f:
            f.write(str(p.pid))
        rc = follow(p, log)
        if rc != colab_lock.BUSY_RC or k == 3:
            break
        print('⏳ 1 分待ってから、もう一度始めます', flush=True)
        time.sleep(60)
    return rc


def wait_go(poll_s: float = 120, sleep=time.sleep, now=time.time) -> dict:
    """音声の担当の「始めてよい」（go）を待つ。待っている間に設定が切られたか、時間切れなら {}。"""
    told = False
    while True:
        cfg = conf()
        if not cfg.get('enabled'):
            return {}
        if cfg.get('go', True):
            return cfg
        until = cfg.get('wait_until') or '1970-01-01T00:00Z'
        if now() >= calendar.timegm(time.strptime(until, '%Y-%m-%dT%H:%MZ')):
            print('⏹️ 音声の学習データの準備が間に合わなかったので、ここで終わります', flush=True)
            return {}
        if not told:
            print(f'⏳ 翻訳は終わりました。音声の学習データの準備ができるのを待っています（{until[11:16]} UTC まで）。画面はこのまま開いておいてください', flush=True)
            told = True
        sleep(poll_s)
        refresh()


def after(rc: int, argv: list) -> int:
    cfg = wait_go()
    if not cfg:
        release(rc)
        return rc
    print(f'\n➡️ 翻訳は{"終わりました" if rc == 0 else f"途中で止まりました（終了コード {rc}。音声のあとにやり直します）"}。'
          f'続けて同じ Colab で音声の学習を始めます（最長 {cfg.get("max_hours", 6)} 時間）。画面はこのまま開いておいてください', flush=True)
    make_room(rc == 0)
    undo_pip()
    r = run_asr(cfg)
    print(f'🏁 音声の学習のプロセスが終わりました（終了コード {r}）', flush=True)
    if rc and cfg.get('retry', True):
        print('🔁 翻訳を、最新のコードでもう一度動かします（途中保存から続きます）', flush=True)
        os.environ['MAGI_RETRY'] = '1'
        undo_pip()
        refresh()
        swap(argv)
    release(rc)
    return rc


def main() -> int:
    print('➡️ 音声の学習を始めます', flush=True)
    os.environ.pop('MAGI_HOLDER', None)   # 前に終わった翻訳は無い
    return run_asr(conf())


if __name__ == '__main__':
    raise SystemExit(main())
