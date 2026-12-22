"""本物の GPU（Kaggle の T4）で、音声の学習を始めから判定まで短く通す（30 分以内。GPU 枠は台帳で予約する）。

  python asr/gpu_trial.py kernel DIR --sha SHA   Kaggle に送るノートブックを作る
  python asr/gpu_trial.py show OUT               終わった記録の要点と合否を出す（文は出さない。通らなければ終了コード 1）

  ・本物の実行プログラム（kaggle_asr.GPU_ENTRY）を、本物の保管場所とデータで、そのまま短くして動かす。確かめるのは CPU では通せない所:
    GPU の損失、VRAM の測定、重みの平均（GPU と RAM の両方の置き場）、保存して止めて続きから再開、上 6 層 → 12 層 → 全 24 層、
    合否判定、仕上げの学習（Stage 3 の 2 段）
  ・Colab に合わせて、GPU は 1 枚だけ、torch は Colab と同じ版を使う
  ・保管場所には何も書き戻さない（別の名前のノートブックで動かし、できた重みは終わりに消す）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca, kaggle_asr as ka  # noqa: E402

SLUG = 'magi-asr-ne-trial'
LIMIT_S = 27 * 60  # これを過ぎたら自分で終わる（予約 0.5 時間）
COLAB_TORCH = ['torch==2.14.1+cu130', 'torchaudio==2.11.0+cu130', 'torchvision==0.29.1+cu130']
SHORT = ['--max-steps', '16', '--val-every', '8', '--val-limit', '24', '--save-every', '8']
SHORT3 = ['--max-steps', '8', '--val-every', '4', '--val-limit', '24', '--save-every', '4']

HEAD = f'''
import threading
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
def _late():
    print('🛑 時間切れ（試しはここまで）', flush=True)
    subprocess.call(['pkill', '-9', '-f', 'code/asr/'])
    shutil.rmtree(f'{{OUT}}/store', ignore_errors=True)
    os._exit(0)
_t = threading.Timer({LIMIT_S}, _late); _t.daemon = True; _t.start()
'''
PATCH = f'''
    sh([sys.executable, '-m', 'pip', 'install', '-q', '--extra-index-url', 'https://download.pytorch.org/whl/cu130', *{COLAB_TORCH!r}])
    tp = f'{{W}}/code/asr/train_asr.py'
    ts = open(tp, encoding='utf-8').read()
    for x, y in (('total_memory >= 20 * 2**30', 'total_memory >= (10 if a.train_layers == 12 else 20) * 2**30'),  # 12 層は GPU（L4 と同じ）、24 層は RAM（T4 と同じ）
                 ('time.time() - self.last_log > 120', 'time.time() - self.last_log > 15')):
        assert ts.count(x) == 1, x
        ts = ts.replace(x, y)
    open(tp, 'w', encoding='utf-8').write(ts)
'''


def edit(src: str) -> str:
    def swap(a: str, b: str):
        nonlocal src
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    swap("res = {'sha': SHA, 'ok': False}\n", "res = {'sha': SHA, 'ok': False}\n" + HEAD)
    swap('    # Kaggle の torch / torchaudio はそのまま', PATCH + '    # Kaggle の torch / torchaudio はそのまま')
    swap('    elif free > need + 8e9:\n', '    elif False:\n')            # 使うのは数百件だけなので、写さずに読む
    swap('        if avail > need * 1.6 + 8e9:\n', '        if False:\n')
    swap('    status = train_loop(STATE, targs_s1, deadline)\n', f'''    targs_s1 += {SHORT!r}
    print('🔎 1 歩で止める:', train_loop(STATE, targs_s1, time.time() + 30), sorted(os.listdir(STATE)), flush=True)
    status = train_loop(STATE, targs_s1, deadline)
''')
    swap('layers < FULL and best > 0.20', 'layers < FULL')
    swap("'--out', cand_eval, '--prev', prev_eval]", "'--out', cand_eval, '--prev', prev_eval, '--limit', '48']")
    swap("'--prev-out', prev3]", "'--prev-out', prev3, '--limit', '48']")
    swap("f'{ADOPTED}/model.ckpt'] + extra + more\n", f"f'{{ADOPTED}}/model.ckpt'] + extra + more + {SHORT3!r}\n")
    i = src.rindex('sys.exit(0)')
    return src[:i] + "shutil.rmtree(f'{OUT}/store', ignore_errors=True)\n" + src[i:]


def kernel(kdir: str, sha: str):
    ka.gpu_kernel(kdir, sha, with_store=True, budget_h=3.0, with_rl=True)
    p, m = f'{kdir}/entry.py', f'{kdir}/kernel-metadata.json'
    src, meta = edit(open(p, encoding='utf-8').read()), json.load(open(m, encoding='utf-8'))
    compile(src, p, 'exec')
    open(p, 'w', encoding='utf-8').write(src)
    meta.update(id=f"{meta['id'].split('/')[0]}/{SLUG}", title=SLUG)
    json.dump(meta, open(m, 'w', encoding='utf-8'), indent=1)


def show(out: str) -> int:
    text = ka.kernel_log_text(sorted(glob.glob(f'{out}/*.log'))[0])
    print('\n'.join(ln for ln in ca.key_lines(text, 400).split('\n') if not re.search('[\u0900-\u097f]', ln)))
    for t in dict.fromkeys(re.findall(r'Traceback \(most recent call last\):\n.*?\n(?=\S)[^\n]*', text, re.S)):  # 落ちた場所（同じものは 1 回だけ）
        print('---\n' + t[-3500:])
    print('\n'.join(ln[:300] for ln in text.split('\n') if re.search(r'ERROR: pip|Driver Version|^nvidia-|^numba|^cuda-', ln)))
    last = [ln for ln in text.split('\n') if ln.startswith('RESULT ')]
    res = json.loads(last[-1][7:]) if last else {}
    done = {'GPU で損失と最適化が動く': '✅ GPU の試運転' in text, '12 層に増やす': '🔧 学習する層を 6 -> 12' in text,
            '保存して止めて、続きから': bool(re.search(r'⏯️ 再開: epoch', text)) and '📐 重みの平均を使います（続きから' in text,
            '全 24 層に増やす': '🔧 学習する層を 12 -> 24' in text, '合否判定': bool(res.get('decision')),
            '仕上げの学習 1': isinstance((res.get('stage3') or {}).get('s3a'), dict), '仕上げの学習 2': isinstance((res.get('stage3') or {}).get('s3b'), dict)}
    print('かかった時間', res.get('elapsed_h', '?'), '時間 / エラー', str(res.get('error', 'なし'))[:300])
    for k, v in done.items():
        print('✅' if v else '❌', k)
    return 0 if all(done.values()) else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('kernel'); p1.add_argument('dir'); p1.add_argument('--sha', required=True)
    p2 = sub.add_parser('show'); p2.add_argument('out')
    a = ap.parse_args()
    raise SystemExit(show(a.out) if a.cmd == 'show' else kernel(a.dir, a.sha))
