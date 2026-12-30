"""アプリが保存した録音（asr_*.m4a）で、日本語の認識モデルがどこを間違えるかを調べる。Colab の CPU で、学習の裏で動く。

  python -m asr.ja_rec --src /content/drive/MyDrive --out /content/drive/MyDrive/MagiASR/ja_rec.txt

録音は利用者の私物。学習には使わない。音声はこの Colab から出さず、文字にした結果は利用者のドライブの 1 つのファイルにだけ書く。
画面・ログ・公開の場所に出すのは件数だけ。今のアプリのモデルのほかに、作りの違う 3 つのモデルで同じ録音を文字にし、食い違う所を誤りの候補にする。
「用語の直し」の列は、音の近さで介護の用語を直す方法（asr/sound_repair.py）が、この録音で何を直すか。基準はゆるめにして、確率の差と音の違いも書く。
「アプリの判定」の列は、今のモデルの文をアプリがどう扱うか（app_rule）。モデルが雑音に字を書いても、アプリが捨てていれば害はない。
「ネパール語のモデル」の列は、新しいネパール語のモデル（parakeet-ne-v1）が書いた文と確かさ。日本語の声に何も書かなければ、アプリで先に聞かせてよい。
--sheet を付けると、アプリの採点の道具（MagiTranslator の tools/asr_eval）で使える表も書く。途中で切れたら、同じ指示をもう一度出せば残りだけを調べる。
"""
from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import time

import numpy as np

SR = 16000


def find(src):
    out = subprocess.run(['find', src, '-maxdepth', '5', '-name', 'asr_*.m4a', '-not', '-name', '*_noise.m4a'], capture_output=True, text=True).stdout
    return sorted({os.path.basename(p): p for p in out.splitlines()}.values(), key=os.path.basename)


HEAD = ['録音', '秒', '声dB', '差dB', '言語']
LAST = ['アプリの判定', 'ネパール語のモデル']      # あとから足した列。前の版の結果には、これだけを足す


def columns(models):
    return HEAD + models + ['whisper', '用語の直し'] + LAST


def app_rule(text, score):
    """アプリが 2 つの言語で聞いているとき、今のモデルの文をそのまま使うか（magi.432 の Recognizer.parakeetFirstInDual と同じ基準）。
    使わないときは、Whisper も聞いて決める。"""
    if not text:
        return '空'
    return '%s(%.2f)' % ('使う' if score >= -0.3 and re.search('[\u3041-\u30ff\u3400-\u9fff]', text) else 'Whisperが決める', score)


class Reazon:
    """ReazonSpeech-k2-v2（Apache-2.0、Zipformer）。軽いので、GPU の無い機械で票を増やすのに使う。"""

    def __init__(self):
        import sherpa_onnx
        from asr import ja_compare as jc
        f = {n: jc.get(f'{jc.HF}/reazon-research/reazonspeech-k2-v2/resolve/main/{n}', f'reazon/{n}')
             for n in ('encoder-epoch-99-avg-1.int8.onnx', 'decoder-epoch-99-avg-1.onnx', 'joiner-epoch-99-avg-1.int8.onnx', 'tokens.txt')}
        e, d, j, t = f.values()
        self.r = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=e, decoder=d, joiner=j, tokens=t, num_threads=os.cpu_count() or 2, sample_rate=SR, feature_dim=80)

    def __call__(self, path):
        import soundfile as sf
        x, _ = sf.read(path, dtype='float32')
        s = self.r.create_stream()
        s.accept_waveform(SR, np.pad(x, SR * 9 // 10))       # 公開の実行例と同じく、前後に 0.9 秒の無音を足す
        self.r.decode_stream(s)
        return s.result.text


def before(path, models):
    """前に途中まで調べた結果 → (使うモデル, {録音の名前: 行})。結果があれば、モデルはその列に合わせる（同じ録音を調べ直さない）。
    終わりの列（LAST）が無い前の版のファイルなら、その列を空で足す。"""
    try:
        lines = [x.split('\t') for x in open(path, encoding='utf-8').read().split('\n') if x]
        had = lines[0][len(HEAD):lines[0].index('whisper')]
    except (OSError, IndexError, ValueError):
        return models, {}
    if lines[0] not in [columns(had)[:len(columns(had)) - n] for n in range(len(LAST) + 1)]:
        return models, {}
    return had, {x[0]: (x + [''] * len(LAST))[:len(columns(had))] for x in lines[1:]}


def draft(now, others):
    """正しい文の下書きと、そう書いた理由。今のアプリのモデルの文 now と、ほかのモデルの文 others = {名前: 文} から決める。"""
    from asr.ja_compare import bare
    same = [t for t in others.values() if bare(t) == bare(now)]
    if len(same) == len(others):
        return now, '全部のモデルが同じ'
    for t in others.values():
        if bare(t) != bare(now) and sum(bare(u) == bare(t) for u in others.values()) >= 2:
            return t, '推定: ほかの 2 つ以上が同じ文'
    if same:
        return now, '推定: 今のモデルと、ほかの %d つが同じ文' % len(same)
    return '', 'ばらばら: ' + ' / '.join('%s=%s' % x for x in others.items())


def sheet(rows, models, path):
    """アプリの tools/asr_eval と同じ列の表（file, hyp, ref, note）。日本語の録音だけ。ref は下書きで、空の行は採点で数えられない。"""
    n = {}
    with open(path, 'w', encoding='utf-8') as f:
        f.write('file\thyp\tref\tnote\n')
        for x in sorted(rows):
            text = dict(zip(models + ['whisper'], x[len(HEAD):]))
            if not x[4].startswith('ja') or not any(text.values()):
                continue
            now = text.pop('parakeet')
            ref, note = draft(now, text)
            n[note.split(':')[0]] = n.get(note.split(':')[0], 0) + 1
            f.write('\t'.join([x[0], now, ref, note]) + '\n')
    return n


def wrote(rows):
    """ネパール語のモデルが字を書いた録音の数。画面に出してよいのは数だけ。"""
    n = lambda xs: '%d 本のうち %d 本' % (len(xs), sum(x[-1] not in ('', '空') for x in xs))
    ja = [x[4].startswith('ja') for x in rows]
    return 'ネパール語の新しいモデルが字を書いた録音: 日本語に聞こえる %s、そのほかの %s' % (
        n([x for x, j in zip(rows, ja) if j]), n([x for x, j in zip(rows, ja) if not j]))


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
    ap.add_argument('--sheet', default='', help='アプリの採点の道具と同じ形の表の書き先')
    a = ap.parse_args()
    t0 = time.time()
    files, out_abs = find(a.src), os.path.abspath(a.out)
    models, old = before(out_abs, a.models.split(','))
    print('録音', len(files), '本（前に調べた', len(old), '本）', flush=True)
    files = [p for p in files if not old.get(os.path.basename(p), [''])[-1]]
    if not files:
        print(wrote(list(old.values())), flush=True)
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
    new = any(r['name'] not in old for r in rows)       # 無ければ、終わりの列だけを足す（ほかのモデルは要らない）
    if new:
        from faster_whisper import WhisperModel
        wm = WhisperModel(a.whisper, device='cpu', compute_type='int8', cpu_threads=os.cpu_count() or 4)
    a.sheet = a.sheet and os.path.abspath(a.sheet)
    os.chdir(a.work)
    from asr import ja_compare as jc
    from asr.sound_repair import SoundTerms, one_reading
    fs = [(m, Reazon() if m == 'reazon' else jc.MODELS[m][0]()) for m in models if new or m == 'parakeet']

    app = dict(fs).get('parakeet')
    sound = app and SoundTerms(app.vocab, one_reading())
    nepali = jc.Parakeet('app_model_ne', jc.NE_MODEL)

    def save(done):
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        lines = sorted({**old, **{x[0]: x for x in done}}.values())
        with open(out_abs + '.part', 'w', encoding='utf-8') as f:
            f.write('\n'.join('\t'.join(x) for x in [columns(models)] + lines) + '\n')
        os.replace(out_abs + '.part', out_abs)
        print(wrote(lines), flush=True)
        if a.sheet:
            print('日本語の録音:', sheet(lines, models, a.sheet), flush=True)

    done = []
    for r in rows:
        if time.time() - t0 > a.max_min * 60:
            print('時間の上限で区切ります', flush=True)
            break
        clean = lambda s: ' '.join(s.split())
        try:
            pieces, h = app.pieces(r['wav']) if app else ([], None)
            now = clean(''.join(app.vocab[i] for i, _ in pieces).replace('▁', ' ')) if app else ''
            ne = clean(nepali(r['wav']))
            last = [app_rule(now, app.score) if app else '-', '%s(%.2f)' % (ne, nepali.score) if ne else '空']
            if r['name'] in old:
                done.append(old[r['name']][:-len(LAST)] + last)
                continue
            r['text'] = [now if m == 'parakeet' else clean(f(r['wav'])) for m, f in fs]
            x = sf.read(r['wav'], dtype='float32')[0]      # 配列で渡す（ファイル名だと、PyAV の版の違いで開けないことがある）
            seg, info = wm.transcribe(x, beam_size=5, condition_on_previous_text=False)
            top = sorted(info.all_language_probs or [(info.language, info.language_probability)], key=lambda x: -x[1])[:2]
            r['lang'] = ' '.join('%s%.0f' % (l, 100 * q) for l, q in top)
            if info.language != 'ja':        # 日本語として聞くとどうなるかも見る
                seg, _ = wm.transcribe(x, beam_size=5, condition_on_previous_text=False, language='ja')
            r['text'].append(clean(''.join(s.text for s in seg)))
            r['text'] += [' '.join('%s→%s(%.1f,%.2f)' % f for f in sound.repair(app.ctc(h), pieces, theta=-20)[1]) if pieces else ''] + last
        except Exception as e:  # noqa: BLE001  1 本の失敗で全部を止めない
            print('読めない録音を飛ばします:', type(e).__name__, flush=True)
            continue
        done.append([r['name'], '%.1f' % r['sec'], '%.0f' % r['level'][0], '%.0f' % r['level'][1], r['lang']] + r['text'])
        if len(done) % 25 == 0:
            save(done)
            print(len(done), '本、%.0f 分経過' % ((time.time() - t0) / 60), flush=True)
    save(done)
    print('終わり', len(done), '本、%.0f 分' % ((time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
