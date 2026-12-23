"""日本語の認識モデルを公開の音声で比べる（アプリの今のモデル = Parakeet_ja_v4 と、入れ替え候補）。CPU だけで動く。

  python -m asr.ja_compare prep   --out ev                                    評価の音声を作る
  python -m asr.ja_compare run    --ev ev --model haas --shard 0/2 --out x.json   1 つのモデルで全部を文字にする
  python -m asr.ja_compare report --ev ev x.json ...                          表を出す（要 jacer）

評価の音声: conv = 会話文（SpeechBSD の日本語 test）／ short = 2 秒以下の短い発話（同 test・dev、本物の声）／ read = 読み上げ（FLEURS）／
cafe・home = 会話文にカフェ・生活音を重ねたもの（SNR 10・0 dB）／ quiet = 小さい声（−50 dBFS、部屋の音あり）／ noise = 声の無い音だけ（正解は空）
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import io
import json
import os
import random
import sys
import tarfile
import time
import unicodedata
import urllib.request

import numpy as np
import soundfile as sf

SR = 16000
HF = 'https://huggingface.co'
BSD_WAV = 'https://lotus.kuee.kyoto-u.ac.jp/~sshimizu/data/speechBSD_wav_20221026.tar.gz'
BSD_TXT = 'https://raw.githubusercontent.com/ku-nlp/speechBSD/main/txt/%s.json'
FLEURS = HF + '/datasets/google/fleurs/resolve/main/data/ja_jp/'
BENCH = HF + '/datasets/third-intelligence/asr-ja-bench/resolve/v2.0/data/speech-bsd/'
NOISE = HF + '/datasets/third-intelligence/asr-ja-noise-bench/resolve/v1.0/'
APP_MODEL = 'https://github.com/ichirocc/MagiTranslator/releases/download/models-v1/Parakeet_ja_v4.zip'
NE_MODEL = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ne-v1/Parakeet_ne_v1.zip'
TAIL = np.zeros(SR // 2, np.float32)        # アプリは部分の後ろに 0.5 秒の無音を足して認識する（parakeetTailPad）


def get(url: str, path: str | None = None, tries: int = 4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                if path is None:
                    return r.read()
                os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                with open(path, 'wb') as f:
                    while b := r.read(1 << 20):
                        f.write(b)
                return path
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def jsonl(b: bytes) -> list[dict]:
    return [json.loads(x) for x in b.decode('utf-8').splitlines() if x.strip()]


# ---- prep ----
def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def fit(noise: np.ndarray, n: int, rng: random.Random) -> np.ndarray:
    """雑音を長さ n に合わせる（短ければ繰り返す）。"""
    if len(noise) < n:
        noise = np.tile(noise, n // len(noise) + 1)
    a = rng.randrange(len(noise) - n + 1)
    return noise[a:a + n]


def mix(x, noise, snr):
    """声のあるところの大きさを基準に重ねる。割れるときは全体を下げる。"""
    f = np.sqrt(np.mean(x[:len(x) // 320 * 320].reshape(-1, 320) ** 2, axis=1) + 1e-12)
    level = float(np.sqrt(np.mean(f[f > f.max() * 0.05] ** 2)))
    y = x + noise * (level / rms(noise) * 10 ** (-snr / 20))
    return y / max(1.0, np.abs(y).max() / 0.99)


def prep(out: str):
    rng = random.Random(20261222)
    os.makedirs(out + '/wav', exist_ok=True)
    rows = []

    def add(kind, name, x, text):
        p = f'wav/{kind}_{name}.wav'
        sf.write(f'{out}/{p}', np.clip(x, -1, 1).astype(np.float32), SR, subtype='PCM_16')
        rows.append({'set': kind, 'wav': p, 'text': text, 'dur': round(len(x) / SR, 3)})

    # SpeechBSD: 音声は 1 つの大きな塊なので、流しながら日本語の test・dev だけ取り出す
    keep = {x['id']: x for x in jsonl(get(BENCH + 'samples.jsonl'))}        # 正解の誤りを直した一覧（test）
    text = {}
    for part in ('test', 'dev'):
        for sc in json.loads(get(BSD_TXT % part)):
            for u in sc['conversation']:
                sid = u['ja_wav'][:-4]
                t = u['ja_sentence']
                if part == 'test':
                    if sid not in keep:
                        continue
                    for a, b, new in sorted(keep[sid].get('patch', []), reverse=True):
                        t = t[:a] + new + t[b:]
                text[sid] = (part, t)
    bsd = {}
    with urllib.request.urlopen(BSD_WAV, timeout=120) as r, tarfile.open(fileobj=r, mode='r|gz') as tar:
        for m in tar:
            sid = os.path.basename(m.name)[:-4]
            if m.isfile() and sid in text:
                x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype='float32')     # 流しながらだと、読んだ所へは戻れない
                assert sr == SR
                bsd[sid] = x
                if len(bsd) == len(text):
                    break
    print('SpeechBSD', len(bsd), 'of', len(text), flush=True)
    ids = sorted(bsd)
    rng.shuffle(ids)
    short = [i for i in ids if len(bsd[i]) <= 2 * SR]
    conv = [i for i in ids if text[i][0] == 'test' and len(bsd[i]) > 2 * SR][:400]
    for i in short:
        add('short', i, bsd[i], text[i][1])
    for i in conv:
        add('conv', i, bsd[i], text[i][1])

    # 雑音
    files = collections.defaultdict(list)
    for x in jsonl(get(NOISE + 'data/noise.jsonl')):
        files[x['source']].append(x['file'])
    src = {'cafe': 'WHAM! noise', 'home': 'ESC-50', 'music': 'Free Music Archive'}
    noise = {}
    for k, s in src.items():
        noise[k] = []
        for f in rng.sample(sorted(files[s]), 40):
            get(NOISE + f, 'tmp.flac')
            x, sr = sf.read('tmp.flac', dtype='float32')
            if sr == SR and rms(x) > 1e-4:
                noise[k].append((os.path.basename(f)[:-5], x))
    for i in conv[:200]:
        x = bsd[i]
        for k in ('cafe', 'home'):
            n = fit(rng.choice(noise[k])[1], len(x), rng)
            for snr in (10, 0):
                add(f'{k}{snr}', i, mix(x, n, snr), text[i][1])
        room = np.random.default_rng(len(x)).standard_normal(len(x)).astype(np.float32)
        y = mix(x, room, 20)
        add('quiet', i, y * (10 ** (-50 / 20) / rms(y)), text[i][1])
    for k in noise:
        for name, x in noise[k]:
            add('noise', f'{k}_{name}', x[:8 * SR] * (10 ** (-30 / 20) / rms(x[:8 * SR])), '')

    # FLEURS（読み上げ）
    ref = {r[1]: r[2] for r in csv.reader(get(FLEURS + 'test.tsv').decode('utf-8').splitlines(), delimiter='\t', quoting=csv.QUOTE_NONE)}
    get(FLEURS + 'audio/test.tar.gz', 'fleurs.tgz')
    with tarfile.open('fleurs.tgz') as tar:
        ms = sorted((m for m in tar if m.isfile() and os.path.basename(m.name) in ref), key=lambda m: m.name)
        for m in sorted(rng.sample(ms, 150), key=lambda m: m.offset):      # 前から順に（戻ると、最初から解き直しになる）
            x, sr = sf.read(tar.extractfile(m), dtype='float32')
            assert sr == SR
            add('read', os.path.basename(m.name)[:-4], x, ref[os.path.basename(m.name)])
    with open(out + '/list.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for k, v in collections.Counter(r['set'] for r in rows).items():
        print(k, v, '本 %.2f 時間' % (sum(r['dur'] for r in rows if r['set'] == k) / 3600))


# ---- モデル ----
class Parakeet:
    """アプリの今の処理（ParakeetJa.java・tools/parakeet_ja/reference_decode.py）と同じ手順: 80 帯の log-mel → int8 の encoder → TDT の貪欲法。
    ネパール語の新しいモデル（url=NE_MODEL）も同じ形。そちらは RNN-T で、durations が空（次のフレームへ進むのは空きのときだけ）。"""

    def __init__(self, d='app_model', url=APP_MODEL):
        import onnxruntime as ort
        import zipfile
        if not os.path.isdir(d):
            zipfile.ZipFile(get(url, d + '.zip')).extractall(d)
        d = os.path.dirname(glob.glob(d + '/**/config.json', recursive=True)[0])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.enc, self.dec, self.joint = (ort.InferenceSession(f'{d}/{n}.int8.onnx', so, providers=['CPUExecutionProvider']) for n in ('encoder', 'decoder', 'joint'))
        self.c = c = json.load(open(d + '/config.json'))
        self.vocab = [x.rstrip('\n') for x in open(d + '/vocab.txt', encoding='utf-8')]
        self.fb = np.fromfile(d + '/mel_fb.bin', np.float32).reshape(c['features'], c['n_fft'] // 2 + 1)
        self.ctc_b = np.fromfile(d + '/ctc_b.bin', np.float32)
        self.ctc_w = np.fromfile(d + '/ctc_w.bin', np.float32).reshape(len(self.ctc_b), -1)
        w = np.fromfile(d + '/window.bin', np.float32)
        self.win = np.zeros(c['n_fft'], np.float32)
        a = (c['n_fft'] - len(w)) // 2
        self.win[a:a + len(w)] = w

    def mel(self, x, speech=None):
        """speech=(始め, 終わり) を渡すと、声の大きさをそろえる計算をその間だけで行い、外側の足した無音は 0 にする（アプリの設定 parakeetValidLength）。"""
        c = self.c
        x = np.concatenate([x[:1], x[1:] - c['preemph'] * x[:-1]]).astype(np.float32)
        xp = np.pad(x, c['n_fft'] // 2, mode='reflect' if c['pad_mode'] == 'reflect' else 'constant')
        n = 1 + (len(xp) - c['n_fft']) // c['hop']
        i = np.arange(c['n_fft'])[None] + c['hop'] * np.arange(n)[:, None]
        p = np.abs(np.fft.rfft(xp[i] * self.win[None], axis=1)) ** c['mag_power']
        t = len(x) // c['hop'] + 1
        m = np.log(self.fb @ p.T.astype(np.float32) + c['log_zero_guard'])[:, :t]
        a, b = (0, t) if speech is None else (speech[0] // c['hop'], min(t, speech[1] // c['hop'] + 1))
        mu = m[:, a:b].mean(axis=1, keepdims=True)
        m = (m - mu) / (np.sqrt(((m[:, a:b] - mu) ** 2).sum(axis=1, keepdims=True) / max(1, b - a - 1)) + 1e-5)
        m[:, :a] = m[:, b:] = 0
        return m.astype(np.float32)

    def encode(self, f):
        e, n = self.enc.run(None, {k.name: v for k, v in zip(self.enc.get_inputs(), (f[None], np.array([f.shape[1]], np.int64)))})[:2]
        return e[:, :, :int(n[0])]

    def decode(self, e, less=0.0):
        """書いた字の番号とフレーム。self.score = 書いた字の対数確率の平均（アプリが文を使うかどうかを決める数字）。
        less = 空き（何も書かない）の点数から引く数。アプリは 0。"""
        c = self.c
        blank, V, h = c['blank'], c['vocab_size'], np.zeros((c['pred_layers'], 1, c['pred_hidden']), np.float32)
        g, h2, c2 = self.dec.run(None, {'targets': np.array([[blank]], np.int32), 'h_in': h, 'c_in': h})
        toks, t, same, logp = [], 0, 0, []
        while t < e.shape[2]:
            y = self.joint.run(None, {'encoder_frame': e[:, :, t:t + 1].transpose(0, 2, 1), 'pred': g})[0].reshape(-1)
            y[blank] -= less
            k, step = int(np.argmax(y[:V + 1])), c['durations'][int(np.argmax(y[V + 1:]))] if c['durations'] else 0
            if k != blank:
                toks.append((k, t))
                logp.append(-np.log(np.exp(y[:V + 1] - y[k]).sum()))
                g, h2, c2 = self.dec.run(None, {'targets': np.array([[k]], np.int32), 'h_in': h2, 'c_in': c2})
                same += 1
            if step > 0 or k == blank or same >= 10:
                t += max(1, step)
                same = 0
        self.score = float(np.mean(logp)) if logp else 0.0
        return toks

    def pieces(self, path):
        """書いた字の番号とフレーム、encoder の出力。"""
        x, _ = sf.read(path, dtype='float32')
        e = self.encode(self.mel(np.concatenate([x, TAIL])))
        return self.decode(e), e[0].T

    def text(self, toks):
        return ''.join(self.vocab[i] for i in toks).replace('▁', ' ').strip()

    def ctc(self, h):
        """CTC の対数確率 [フレーム][語彙 + 空き]。"""
        z = h @ self.ctc_w.T + self.ctc_b
        z -= z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def __call__(self, path):
        return self.text(i for i, _ in self.pieces(path)[0])


class Haas:
    """Haas-ja-v1.5（Apache-2.0）を sherpa-onnx 用に int8 へ変えたもの。"""

    def __init__(self, repo='sakurasui/Haas-ja-v1.5-sherpa-onnx-int8'):
        import sherpa_onnx
        f = {n: get(f'{HF}/{repo}/resolve/main/{n}', f'haas/{n}') for n in ('encoder.int8.onnx', 'decoder.onnx', 'joiner.onnx', 'tokens.txt')}
        self.r = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f['encoder.int8.onnx'], decoder=f['decoder.onnx'], joiner=f['joiner.onnx'],
                                                               tokens=f['tokens.txt'], num_threads=4, model_type='nemo_transducer', feature_dim=128)

    def __call__(self, path):
        x, sr = sf.read(path, dtype='float32')
        s = self.r.create_stream()
        s.accept_waveform(sr, np.concatenate([x, TAIL]))
        self.r.decode_stream(s)
        return s.result.text


class Kanaria:
    """Kanaria v1.0（Apache-2.0）。前後の余白も含めて、公開の実行例のまま使う。"""

    def __init__(self):
        for n in ('encoder.q8.onnx', 'decoder.onnx', 'joiner.onnx', 'tokens.txt', 'model.json'):
            get(f'{HF}/Parakeet-Inc/kanaria/resolve/v1.0/onnx/v1_0/{n}', f'kanaria_v1/onnx/v1_0/{n}')
        get(f'{HF}/Parakeet-Inc/kanaria/resolve/main/examples/v1_0/python/kanaria.py', 'kanaria_v1/kanaria_example.py')
        sys.path.insert(0, 'kanaria_v1')
        import kanaria_example
        self.m = kanaria_example.Kanaria('kanaria_v1/onnx/v1_0', search='beam')

    def __call__(self, path):
        return self.m(path)


MODELS = {'parakeet': (Parakeet, '今のアプリ（Parakeet DeNA 版 int8）'), 'haas': (Haas, 'Haas-ja-v1.5 int8'), 'kanaria': (Kanaria, 'Kanaria v1.0 int8')}


def load(ev):
    return jsonl(open(ev + '/list.jsonl', 'rb').read())


def run(ev, model, shard, out):
    k, n = map(int, shard.split('/'))
    rows = load(ev)[k::n]
    m = MODELS[model][0]()
    m(f"{ev}/{rows[0]['wav']}")         # 最初の 1 回は準備が入るので測らない
    res, t0 = {}, time.time()
    for i, r in enumerate(rows):
        t = time.time()
        res[r['wav']] = [m(f"{ev}/{r['wav']}"), round(time.time() - t, 3)]
        if i % 200 == 199:
            print(i + 1, '/', len(rows), '%.0f 秒' % (time.time() - t0), flush=True)
    json.dump({'model': model, 'res': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print('RTF %.3f' % (sum(v[1] for v in res.values()) / sum(r['dur'] for r in rows)))


# ---- report ----
def bare(s):
    return ''.join(c for c in unicodedata.normalize('NFKC', s) if unicodedata.category(c)[0] not in 'PSZC')


def report(ev, files):
    import jacer
    rows = load(ev)
    res = collections.defaultdict(dict)
    for f in files:
        d = json.load(open(f, encoding='utf-8'))
        res[d['model']].update(d['res'])
    models = [m for m in MODELS if m in res]
    for m in models:
        assert len(res[m]) == len(rows), (m, len(res[m]), len(rows))
    rng = np.random.default_rng(0)
    print('誤り率（%）: 表記まで一致 / 漢字と仮名の違いは許す / 読み。空 = 声があるのに何も書かなかった本数')
    for st in ('conv', 'short', 'read', 'cafe10', 'cafe0', 'home10', 'home0', 'quiet'):
        rs = [r for r in rows if r['set'] == st and bare(r['text'])]
        per = {}
        for m in models:
            hyp = [res[m][r['wav']][0] for r in rs]
            cs = {k: [jacer.error_counts(r['text'], h, k) for r, h in zip(rs, hyp)] for k in ('cer_strict', 'cer_flex', 'cer_kana')}
            per[m] = np.array([[c.errors, c.reference_chars] for c in cs['cer_kana']], float)
            v = [100 * sum(c.errors for c in x) / max(1, sum(c.reference_chars for c in x)) for x in cs.values()]
            line = f"{st:7s} {len(rs):4d} 本 {MODELS[m][1]}: {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}  空 {sum(not bare(h) for h in hyp)}"
            if m != models[0]:      # 読みの誤り率の差（今のアプリ − 候補）と、文を取り直したときの 95% の幅
                a, b = per[models[0]], per[m]
                i = rng.integers(0, len(rs), (2000, len(rs)))
                d = 100 * (a[i, 0].sum(1) / a[i, 1].sum(1) - b[i, 0].sum(1) / b[i, 1].sum(1))
                line += f"  今との差 {100 * (a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()):+.2f}（{np.percentile(d, 2.5):+.2f}〜{np.percentile(d, 97.5):+.2f}）"
            print(line)
    ns = [r for r in rows if r['set'] == 'noise']
    for m in models:
        wrote = collections.Counter(r['wav'].split('_')[1] for r in ns if bare(res[m][r['wav']][0]))
        print(f"声の無い音 {len(ns)} 本 {MODELS[m][1]}: 何か書いた {sum(wrote.values())} {dict(wrote)}  例 {[res[m][r['wav']][0] for r in ns if bare(res[m][r['wav']][0])][:6]}")
    for m in models:
        t = sum(res[m][r['wav']][1] for r in rows) / sum(r['dur'] for r in rows)
        print(f'速さ {MODELS[m][1]}: 音声 1 秒あたり {t:.3f} 秒（この機械の CPU 4 スレッド）')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--out', required=True)
    p = sub.add_parser('run'); p.add_argument('--ev', required=True); p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--shard', default='0/1'); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('--ev', required=True); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a.out)
    elif a.cmd == 'run':
        run(a.ev, a.model, a.shard, a.out)
    else:
        report(a.ev, a.files)


if __name__ == '__main__':
    main()
