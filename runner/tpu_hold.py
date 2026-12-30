"""Kaggle の TPU の順番待ちに、中身を決める前に並んでおく起動役（持ち主 2026-12-27 18:44「予約を入れる。具体的な内容は後から考えます」）。

Kaggle に日時の予約は無く、並んで順番を待つ（これまでは 1 日から 2 日）。動き始めたら GitHub の tools/tpu_job.json を読み、
ready が true なら branch のコードを取って cmd を動かす。false のままなら WAIT_S まで待ち、それでも決まっていなければ何もせずに終わる（TPU の枠を減らさない）。
保管場所は読むだけ。添付のデータは、並んだときの版のままなので、保管場所の材料を替えたときは並び直す。計画のファイル名を
前の版（tpu_hold.json）から変えてあるのは、古い材料のまま並んでいた版が、もし動いても何も始めないようにするため。失敗しても終了コードは 0（Kaggle はエラー終了だと出力を残さないことがある）。
"""
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
import traceback
import urllib.request

REPO, PLAN_BRANCH = 'ichirocc/ColabMagi', 'claude/project-thread-eqbu74'
OUT = '/kaggle/working'
SRC = '/tmp/cm'
WAIT_S, EVERY_S = 3600, 60


def get(url: str, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.read()
        except OSError as e:
            print(f'GitHub から取れません（{i + 1} 回目）: {type(e).__name__}', flush=True)
            time.sleep(15 * (i + 1))
    raise OSError(url)


def code(branch: str, dst: str = SRC) -> None:
    """GitHub の公開ブランチの今の中身を dst に展開する。"""
    shutil.rmtree(dst, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(get(f'https://codeload.github.com/{REPO}/tar.gz/refs/heads/{branch}'))) as t:
        top = t.getnames()[0].split('/')[0]
        t.extractall(dst + '.new', filter='data')
    shutil.move(os.path.join(dst + '.new', top), dst)


def plan() -> dict:
    code(PLAN_BRANCH)
    with open(os.path.join(SRC, 'tools', 'tpu_job.json'), encoding='utf-8') as f:
        return json.load(f)


def main() -> dict:
    t0 = time.time()
    while not (p := plan()).get('ready'):
        if time.time() - t0 > WAIT_S:
            return {'status': 'not_ready'}
        print('中身がまだ決まっていません。待ちます', flush=True)
        time.sleep(EVERY_S)
    code(p['branch'])
    print('始めます:', p.get('name', ''), flush=True)
    rc = subprocess.run(p['cmd'], cwd=SRC, env={**os.environ, 'TPU_OUT': OUT}).returncode
    return {'status': 'ok' if rc == 0 else 'failed', 'rc': rc, 'name': p.get('name', '')}


if __name__ == '__main__':
    t = time.time()
    try:
        res = main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        res = {'status': 'boot_error', 'error': traceback.format_exc()[-1500:]}
    res['elapsed_s'] = round(time.time() - t)
    with open(os.path.join(OUT, 'tpu_hold_result.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False)
    print('TPU_HOLD', json.dumps(res, ensure_ascii=False), flush=True)
