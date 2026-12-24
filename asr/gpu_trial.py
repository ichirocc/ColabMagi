"""本物の GPU（Kaggle の T4 2 枚）で、ネパール語の仕上げの学習を始めから判定まで短く通す（22 分以内。GPU 枠は台帳で予約する）。
--ja を付けると、日本語の写しの学習（asr/ja_train.py）を、材料の読み込みから、保存して止めて続きから、最良の重みができるまで（17 分以内）。

  python asr/gpu_trial.py kernel DIR --sha SHA [--ja]   Kaggle に送るノートブックを作る
  python asr/gpu_trial.py show OUT [--ja]               終わった記録の要点と合否を出す（文は出さない。通らなければ終了コード 1）

  ・本物の実行プログラム（kaggle_asr.GPU_ENTRY）を、本物の保管場所とデータで、そのまま短くして動かす。確かめるのは CPU では通せない所:
    GPU の損失、2 枚での学習、1 回 240 秒ぶんが VRAM に入るか、重みを混ぜた出発点、保存して止めて続きから、合否判定を、これから学ぶ段の全部で
  ・新しい音の混ぜ方（後ろの話し声）がある段から先に動かす。時間切れになっても、いちばん確かめたい所は済んでいる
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
from asr import colab_asr as ca, ja_train, kaggle_asr as ka  # noqa: E402

SLUG, JA_SLUG = 'magi-asr-ne-trial', 'magi-asr-ja-trial'
LIMIT_S, JA_LIMIT_S = 22 * 60, 17 * 60  # これを過ぎたら自分で終わる（予約 0.4 時間と 0.33 時間）
SHORT = ['--max-steps', '8', '--val-every', '4', '--val-limit', '24', '--save-every', '4']
JA_SHORT = ['--max-steps', '40', '--val-every', '20', '--val-limit', '48', '--save-every', '20']  # 1 歩の時間も測る

HEAD = '''
import threading


def _late():
    print('🛑 時間切れ（試しはここまで）', flush=True)
    subprocess.call(['pkill', '-9', '-f', 'code/asr/'])
    for d in ('store', 'ck'):
        shutil.rmtree(f'{OUT}/{d}', ignore_errors=True)
    res.update(late=True, elapsed_h=round((time.time() - T_START) / 3600, 2))
    json.dump(res, open(f'{OUT}/result.json', 'w'), ensure_ascii=False)
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)
    os._exit(0)
_t = threading.Timer(__LIMIT_S__, _late); _t.daemon = True; _t.start()
'''
PATCH = '''
    tp = f'{W}/code/asr/train_asr.py'
    ts = open(tp, encoding='utf-8').read()
    x = 'time.time() - self.last_log > 120'
    assert ts.count(x) == 1, x
    open(tp, 'w', encoding='utf-8').write(ts.replace(x, 'time.time() - self.last_log > 5'))
'''


def swapped(src: str, pairs: list[tuple[str, str]]) -> str:
    for a, b in pairs:
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    return src


def start(limit_s: int) -> list[tuple[str, str]]:
    """どちらの試しにも入れるもの: 時間切れで自分で終わる見張りと、進み具合を細かく書くこと。"""
    return [("res = {'sha': SHA, 'ok': False}\n", "res = {'sha': SHA, 'ok': False}\n" + HEAD.replace('__LIMIT_S__', str(limit_s))),
            ('    # Kaggle の torch / torchaudio はそのまま', PATCH + '    # Kaggle の torch / torchaudio はそのまま')]


def edit_ja(src: str) -> str:
    """学習を JA_SHORT の歩数にし、始めに 1 歩で保存して止める回を足す。できた重みは終わりに消す。"""
    src = swapped(src, start(JA_LIMIT_S) + [
        ("    for attempt in range(5):\n", f'''    first = [sys.executable, '-u', f'{{W}}/code/asr/train_asr.py', '--data', data, '--base', base, '--ckpt-dir', ck, '--devices', str(devices), '--heartbeat', hb]
    supervise(first + {ja_train.TRAIN_ARGS + JA_SHORT!r} + ['--deadline', str(time.time() + 1)], wall_ts=end, hb=hb, env=env)
    print('🔎 1 歩で止めた:', sorted(os.listdir(ck)), flush=True)
    for attempt in range(5):
'''),
        (repr(ja_train.TRAIN_ARGS) + ', wall_ts', repr(ja_train.TRAIN_ARGS + JA_SHORT) + ', wall_ts')])
    i = src.rindex('sys.exit(0)')
    return src[:i] + "shutil.rmtree(f'{OUT}/ck', ignore_errors=True)\n" + src[i:]


def edit(src: str) -> str:
    def swap(a: str, b: str):
        nonlocal src
        src = swapped(src, [(a, b)])
    src = swapped(src, start(LIMIT_S))
    swap('    elif free > need + 8e9:\n', '    elif False:\n')            # 使うのは数百件だけなので、写さずに読む
    swap('        if avail > need * 1.6 + 8e9:\n', '        if False:\n')
    swap('        for name, more in S3_ARGS:\n', "        for name, more in sorted(S3_ARGS, key=lambda x: '--p-behind' not in x[1]):\n")
    swap('            st3 = train_loop(S3, calmer(targs, S3), dl3)\n', f'''            targs += {SHORT!r}
            if not res['stage3']:
                print('🔎 1 歩で止める:', train_loop(S3, list(targs), time.time() + 30), sorted(os.listdir(S3)), flush=True)
            st3 = train_loop(S3, calmer(targs, S3), dl3)
''')
    swap("'--prev-out', prev3]", "'--prev-out', prev3, '--limit', '48']")
    swap('    if os.path.exists(ad_ck) and time.time()', '    if False and time.time()')   # アプリ形式への書き出しは CPU の仕事
    i = src.rindex('sys.exit(0)')
    return src[:i] + "shutil.rmtree(f'{OUT}/store', ignore_errors=True)\n" + src[i:]


def kernel(kdir: str, sha: str, ja: bool = False):
    if ja:
        code = edit_ja(ja_train.entry(ja_train.GPU_ENTRY, sha, 5.4))
        compile(code, 'entry.py', 'exec')
        return ja_train.kernel(kdir, JA_SLUG, code, [ja_train.DATA_SLUG], True)
    ka.gpu_kernel(kdir, sha, with_store=True, budget_h=3.0, with_rl=True, with_extra=True, with_talk=True)
    p, m = f'{kdir}/entry.py', f'{kdir}/kernel-metadata.json'
    src, meta = edit(open(p, encoding='utf-8').read()), json.load(open(m, encoding='utf-8'))
    compile(src, p, 'exec')
    open(p, 'w', encoding='utf-8').write(src)
    meta.update(id=f"{meta['id'].split('/')[0]}/{SLUG}", title=SLUG)
    json.dump(meta, open(m, 'w', encoding='utf-8'), indent=1)


def show(out: str, ja: bool = False) -> int:
    text = ka.kernel_log_text(sorted(glob.glob(f'{out}/*.log'))[0])
    print('\n'.join(ln for ln in ca.key_lines(text, 400).split('\n') if not re.search('[\u0900-\u097f]', ln)))
    for t in dict.fromkeys(re.findall(r'Traceback \(most recent call last\):\n.*?\n(?=\S)[^\n]*', text, re.S)):  # 落ちた場所（同じものは 1 回だけ）
        print('---\n' + t[-3500:])
    print('\n'.join(ln[:300] for ln in text.split('\n') if re.search(r'ERROR: pip|Driver Version|^nvidia-|^numba|^cuda-', ln)))
    last = [ln for ln in text.split('\n') if ln.startswith('RESULT ')]
    res = json.loads(last[-1][7:]) if last else {}
    done = {'GPU で損失と最適化が動く': '✅ GPU の試運転' in text, '保存して止めて、続きから': '⏯️ 再開: epoch' in text,
            '2 枚のまま': '1 枚に切り替えて' not in text, 'メモリ不足なし': '💥 OOM' not in text,
            **({'日本語の材料と元の重みから、最良の重みまで': bool(res.get('ok')) and (res.get('train') or {}).get('state') == 'DONE'} if ja else
               {f'仕上げの学習 {n} の判定': isinstance((res.get('stage3') or {}).get(n), dict) for n, _ in ka.S3_ARGS})}
    print('かかった時間', res.get('elapsed_h', '?'), '時間 / エラー', str(res.get('error', 'なし'))[:300])
    for k, v in done.items():
        print('✅' if v else '❌', k)
    return 0 if all(done.values()) else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('kernel'); p1.add_argument('dir'); p1.add_argument('--sha', required=True); p1.add_argument('--ja', action='store_true')
    p2 = sub.add_parser('show'); p2.add_argument('out'); p2.add_argument('--ja', action='store_true')
    a = ap.parse_args()
    raise SystemExit(show(a.out, a.ja) if a.cmd == 'show' else kernel(a.dir, a.sha, a.ja))
