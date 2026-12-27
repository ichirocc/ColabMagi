"""Kaggle の TPU の順番待ちに先に並ぶための起動役（ユーザー 2026-12-22 20:10「TPU の残り 19 時間 58 分」の画面）。

TPU は順番が来るまで 1 日以上かかる（12-20 22:03 に並んだお試しは 12-22 11:05 に動いた）。そこで先に並んでおき、
動き始めたときに GitHub の最新のコードを取ってきて runner/tpu_train.py を実行する。待っている間に学習のコードを直せる。
tools/tpu_train.json の ready が true になるまでは最大 60 分待ち、それでも準備がなければ何もせずに終わる（TPU の枠を無駄にしない）。
magi-store は読むだけで、本番には一切触れない。失敗しても終了コードは 0 にする（Kaggle はエラー終了だと出力を残さないことがある）。"""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

REPO, BRANCH = 'ichirocc/ColabMagi', os.environ.get('TPU_BRANCH', 'claude/project-thread-tompli')
OUT = '/kaggle/working' if os.path.isdir('/kaggle/working') else '/tmp/tpu_out'
DST = '/tmp/cm'
WAIT_S, EVERY_S = 3600, 120


def fetch(dst: str = DST) -> bool:
    """GitHub の公開ブランチの今の中身を dst に展開する（git が無い環境でも動く）。"""
    url = f'https://codeload.github.com/{REPO}/tar.gz/refs/heads/{BRANCH}'
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                data = r.read()
            tmp = dst + '.new'
            shutil.rmtree(tmp, ignore_errors=True)
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                top = t.getnames()[0].split('/')[0]
                t.extractall(tmp, filter='data')
            shutil.rmtree(dst, ignore_errors=True)
            shutil.move(os.path.join(tmp, top), dst)
            return True
        except Exception as e:  # noqa: BLE001
            print(f'コードを取れません（{i + 1} 回目）: {type(e).__name__}: {str(e)[:200]}', flush=True)
            time.sleep(15 * (i + 1))
    return False


def job(dst: str = DST) -> dict:
    try:
        with open(os.path.join(dst, 'tools', 'tpu_train.json'), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main() -> dict:
    t0 = time.time()
    while True:
        cfg = job() if fetch() else {}
        if cfg.get('ready'):
            break
        if time.time() - t0 > WAIT_S:
            return {'status': 'not_ready'}
        print(f'学習の準備がまだです。{EVERY_S} 秒後にもう一度見ます', flush=True)
        time.sleep(EVERY_S)
    print('TPU の学習を始めます:', cfg.get('run', ''), flush=True)
    rc = subprocess.run([sys.executable, '-u', os.path.join(DST, 'runner', 'tpu_train.py')], cwd=DST,
                        env={**os.environ, 'TPU_OUT': OUT}).returncode
    return {'status': 'ok' if rc == 0 else 'failed', 'rc': rc, 'run': cfg.get('run', '')}


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    try:
        res = main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        res = {'status': 'boot_error', 'error': traceback.format_exc()[-1500:]}
    res['elapsed_s'] = round(time.time() - t)
    with open(os.path.join(OUT, 'tpu_boot.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False)
    print('TPU_BOOT', json.dumps(res, ensure_ascii=False), flush=True)
