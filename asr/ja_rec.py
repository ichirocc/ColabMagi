"""アプリが保存した録音（asr_*.m4a）で、日本語の認識モデルがどこを間違えるかを調べる。Colab の CPU で、学習の裏で動く。

  python -m asr.ja_rec --src /content/drive/MyDrive --out /content/drive/MyDrive/MagiASR/ja_rec.txt

録音は利用者の私物。学習には使わない。音声はこの Colab から出さず、文字にした結果は利用者のドライブの 1 つのファイルにだけ書く。
画面・ログ・公開の場所に出すのは件数だけ。今のアプリのモデルのほかに、作りの違う 3 つのモデルで同じ録音を文字にし、食い違う所を誤りの候補にする。
最後の列は、音の近さで介護の用語を直す方法（asr/sound_repair.py）が、この録音で何を直すか。基準はゆるめにして、確率の差と音の違いも書く。
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import time

import numpy as np

SR = 16000


def find(src):
    out = subprocess.run(['find', src, '-maxdepth', '5', '-name', 'asr_*.m4a', '-not', '-name', '*_noise.m4a'], capture_output=True, text=True).stdout
    return sorted({os.path.basename(p): p for p in out.splitlines()}.values(), key=os.path.basename)


def level(x):
    """声の大きさ（dBFS）と、声と背景の差（dB）のおおよそ。"""
    n = len(x) // 480
    if n < 5:
        return -99.0, 0.0
    f = 10 * np.log10(np.mean(x[:n * 480].reshape(n, 480) ** 2, axis=1) + 1e-10)
    return float(np.percentile(f, 90)), float(np.percentile(f, 90) - np.percentile(f, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--work', default='ja_rec_work')
    ap.add_argument('--models', default='parakeet,kanaria,haas')
    ap.add_argument('--whisper', default=os.environ.get('JA_REC_WHISPER', 'large-v3'))
    ap.add_argument('--max-min', type=float, default=90)
    a = ap.parse_args()
    t0 = time.time()
    files = find(a.src)
    print('録音', len(files), '本', flush=True)
    if not files:
        return
    os.makedirs(os.path.join(a.work, 'wav'), exist_ok=True)
    random.Random(0).shuffle(files)      # 時間切れで途中までになっても、偏らないように
    import soundfile as sf
    rows = []
    for p in files:
        w = os.path.join(a.work, 'wav', os.path.basename(p)[:-4] + '.wav')
        if subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', p, '-ac', '1', '-ar', str(SR), w], capture_output=True).returncode == 0:
            x = sf.read(w, dtype='float32')[0]
            if len(x) >= 0.3 * SR:
                rows.append({'name': os.path.basename(p), 'wav': os.path.abspath(w), 'sec': len(x) / SR, 'level': level(x)})
    print('読めた録音', len(rows), '本', '%.0f 分' % (sum(r['sec'] for r in rows) / 60), flush=True)
    from faster_whisper import WhisperModel
    wm = WhisperModel(a.whisper, device='cpu', compute_type='int8', cpu_threads=4)
    out_abs = os.path.abspath(a.out)
    os.chdir(a.work)
    from asr import ja_compare as jc
    from asr.sound_repair import SoundTerms
    fs = [(m, jc.MODELS[m][0]()) for m in a.models.split(',')]

    app = dict(fs).get('parakeet')
    sound = app and SoundTerms(app.vocab)

    def save(done):
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        with open(out_abs + '.part', 'w', encoding='utf-8') as f:
            f.write('\t'.join(['録音', '秒', '声dB', '差dB', '言語'] + [m for m, _ in fs] + ['whisper', '用語の直し']) + '\n')
            for r in sorted(done, key=lambda r: r['name']):
                f.write('\t'.join([r['name'], '%.1f' % r['sec'], '%.0f' % r['level'][0], '%.0f' % r['level'][1], r['lang']] + r['text']) + '\n')
        os.replace(out_abs + '.part', out_abs)

    done = []
    for r in rows:
        if time.time() - t0 > a.max_min * 60:
            print('時間の上限で区切ります', flush=True)
            break
        clean = lambda s: ' '.join(s.split())
        try:
            r['text'] = [clean(f(r['wav'])) for _, f in fs]
            x = sf.read(r['wav'], dtype='float32')[0]      # 配列で渡す（ファイル名だと、PyAV の版の違いで開けないことがある）
            seg, info = wm.transcribe(x, beam_size=5, condition_on_previous_text=False)
            top = sorted(info.all_language_probs or [(info.language, info.language_probability)], key=lambda x: -x[1])[:2]
            r['lang'] = ' '.join('%s%.0f' % (l, 100 * q) for l, q in top)
            if info.language != 'ja':        # 日本語として聞くとどうなるかも見る
                seg, _ = wm.transcribe(x, beam_size=5, condition_on_previous_text=False, language='ja')
            r['text'].append(clean(''.join(s.text for s in seg)))
            pieces, h = app.pieces(r['wav']) if app else ([], None)
            r['text'].append(' '.join('%s→%s(%.1f,%.2f)' % f for f in sound.repair(app.ctc(h), pieces, theta=-20)[1]) if pieces else '')
        except Exception as e:  # noqa: BLE001  1 本の失敗で全部を止めない
            print('読めない録音を飛ばします:', type(e).__name__, flush=True)
            continue
        done.append(r)
        if len(done) % 25 == 0:
            save(done)
            print(len(done), '本、%.0f 分経過' % ((time.time() - t0) / 60), flush=True)
    save(done)
    print('終わり', len(done), '本、%.0f 分' % ((time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
