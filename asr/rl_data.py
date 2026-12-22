"""Stage 3（仕上げ: 無音幻覚の抑制・介護重要語の強化・強化学習）用のデータを作る。Kaggle の CPU ノートブックで実行（GPU 枠は使わない）。

データ準備（prep_data.py / magi-asr-ne-data）とは別のノートブック・別の出力にする。あちらをやり直すと学習途中の
チェックポイントが使えなくなるため、Stage 3 の材料はここだけで作り、何度でも作り直せるようにしてある。

何を、なぜ作るか（アプリの実ログの失敗と、いまのモデルの誤りから逆算）:
  正例  rl_pos      ネパール語の介護の言い回し（アプリの言い回し集・用語集）を合成音声で。短い語句（短単位）と全文の両方。
                    声は息を伴う音（ख छ थ…）を正しく出せる 2 種だけ（google-medium 18 話者 / chitwan-medium）。
  負例  rl_neg      正解が空（何も書かないのが正しい）の音:
                      ja_tts   日本語の数字・カウント・短い返事・介護の声かけ（Piper 日本語 kokoro, CC0）
                               ← 実ログで「18」「40」「はい」がネパール語として書かれた（जु हाप्छी / डोङ जित / रआज）
                      ja_real  日本語の実音声の断片（FLEURS ja_jp, CC BY 4.0。話者が多い）
                      noise    本物の環境音（MUSAN の noise, CC BY 4.0。扉・足音・機械音など）
  評価（どれも学習に使わない材料。探索側 / 確認側に分ける。確認側は採否の判定専用）:
        eval_care2  取り置いた言い回し × 取り置いた話者 × 現場音（重要語の一致率・CER）
        eval_short  用語を 1 語だけ言った音声 × 取り置いた話者（短い語をそのまま書けるか）
        eval_foreign 日本語の実音声（FLEURS ja_jp の dev=探索 / test=確認）。全文と 1〜4 秒の断片。書いたら誤り
        eval_noise  取り置いた環境音。書いたら誤り
  rl_terms.json     報酬と評価で数える重要語（textnorm.CARE_TERMS_V2 のうち、言い回し集に実際に出てくるもの）
  rl_texts.jsonl    原稿の一覧（採用 / 除外と理由）。人が見直すため
  rl_report.json    件数・時間・除外理由（finished が Stage 3 の学習状態の鍵になる）

アプリの辞書（言い回し集・用語集）は「公開・共有しない」と明記されているので、このリポジトリには写さない。
MagiTranslator リポジトリの決まった版（APP_SHA）から実行時に読むだけにする。出力は非公開のノートブック出力に置く。

  python rl_data.py --out OUT --base-data DATA [--app-dir 手元の MagiTranslator] [--skip fleurs_ja,musan] [--max-sents N]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import augment, textnorm  # noqa: E402
from asr import prep_data as pd  # noqa: E402
from asr.rl_texts import APP_FILES, build_texts, h01, reward_terms  # noqa: E402

SR = 16000
APP_RAW = 'https://raw.githubusercontent.com/ichirocc/MagiTranslator'
APP_SHA = '8962de0acea5447cd829008688cec282dd583809'  # magi.410。版を固定（辞書が変わったら、ここを変えて作り直す）
FLEURS_JA = 'https://huggingface.co/datasets/google/fleurs/resolve/main/data/ja_jp'
PIPER_JA = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/ja/ja_JP/kokoro/medium/ja_JP-kokoro-medium'  # CC0
# 本家と、その写し 2 つ（中身は同じ 11GB）。12-21 の 2 回目の作り直しでは本家が止まっていて、環境音が 1 本も入らなかった
MUSAN = [f'https://{h}/resources/17/musan.tar.gz' for h in ('openslr.elda.org', 'www.openslr.org', 'openslr.trmal.net')]  # 速い順（12-23 に測った）
MUSAN_BYTES = 11086114085
# 息を伴う音・鼻母音を出せる声だけ（google-x_low は出せない: खुट्टा が「कुटा」に聞こえる。12-21 の机上検証）
NE_VOICES = ('google-medium', 'chitwan-medium')
HELDOUT_SPK = pd.HELDOUT_TTS_SPEAKERS  # {16, 17}: 評価だけに使う話者（Stage 1 と同じ）
MIN_S, MAX_S = 0.4, 12.0


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- 取得

def fetch_app(tmp: str, sha: str = APP_SHA, app_dir: str = '') -> dict[str, str]:
    files = {}
    for group in APP_FILES.values():
        for p in group:
            if app_dir:
                fp = os.path.join(app_dir, p)
            else:
                fp = os.path.join(tmp, 'app', p.replace('/', '__'))
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                pd.download(f'{APP_RAW}/{sha}/{p}', fp)
            with open(fp, encoding='utf-8') as f:
                files[p] = f.read()
    return files


def base_texts(base_data: str) -> tuple[set, set, set]:
    """Stage 1 のデータから (学習に入れてはいけない文, 評価側に回す文, すでに合成済みの文)。"""
    def texts(name):
        p = os.path.join(base_data, 'manifests', name + '.jsonl')
        out = set()
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line).get('text') or ''
                        out.add(textnorm.repair(t))
        return out
    exclude = texts('eval_explore') | texts('eval_confirm') | texts('eval_existing')
    return exclude, texts('eval_care'), texts('train_tts')


# ---------------------------------------------------------------- 合成音声

STYLE_NAMES = list(pd.STYLES)


def ne_voices(tmp: str) -> dict:
    from piper import PiperVoice
    voices = {}
    for name in NE_VOICES:
        path, nspk = pd.PIPER_VOICES[name]
        onnx = pd.download(f'{pd.PIPER}/{path}.onnx', f'{tmp}/{name}.onnx')
        pd.download(f'{pd.PIPER}/{path}.onnx.json', f'{tmp}/{name}.onnx.json')
        voices[name] = (PiperVoice.load(onnx, config_path=f'{tmp}/{name}.onnx.json'), nspk)
    return voices


def pick_voice(rng: random.Random, voices: dict, train_side: bool) -> tuple[str, int | None, str]:
    """学習側: google-medium の話者 0〜15（85%）か chitwan（15%）。評価側: google-medium の話者 16・17 だけ。"""
    style = rng.choice(STYLE_NAMES)
    if not train_side:
        return 'google-medium', rng.choice(sorted(HELDOUT_SPK)), style
    if 'chitwan-medium' in voices and rng.random() < 0.15:
        return 'chitwan-medium', None, style
    nspk = voices['google-medium'][1]
    return 'google-medium', rng.choice([s for s in range(nspk) if s not in HELDOUT_SPK]), style


def synth_ne(tmp: str, sw: pd.ShardWriter, texts: dict, report: dict, renders: int = 3, term_renders: int = 3,
             eval_renders: int = 2, seed: int = 31, max_sents: int = 0):
    import logging
    logging.getLogger('piper').setLevel(logging.ERROR)
    rng = random.Random(seed)
    voices = ne_voices(tmp)
    pos, care_raw, short_raw = [], [], []
    drop = {'dur': 0, 'error': 0}

    def render(item, train_side: bool):
        vn, spk, style = pick_voice(rng, voices, train_side)
        try:
            x = augment.trim_silence(pd.tts_one(voices[vn][0], spk, item['say'], pd.STYLES[style]))
        except Exception as e:  # noqa: BLE001  1 文の失敗で全体を止めない
            drop['error'] += 1
            if drop['error'] <= 5:
                log('⚠️ 合成に失敗:', repr(e)[:160])
            return None
        dur = len(x) / SR
        if not (MIN_S <= dur <= MAX_S):
            drop['dur'] += 1
            return None
        ent = sw.add_array(x)
        ent.update(dur=round(dur, 3), text=item['label'], voice=vn, spk=spk, style=style, trim=False)
        return ent

    sents = texts['sents'][:max_sents] if max_sents else texts['sents']
    terms = texts['terms'][:max(1, max_sents // 2)] if max_sents else texts['terms']
    t0 = time.time()
    for i, s in enumerate(sents):
        if s['side'] == 'eval':
            for _ in range(eval_renders):
                e = render(s, False)
                if e:
                    e.update(src='eval_care2', side=textnorm.care_side(s['label']))
                    care_raw.append(e)
        else:
            for _ in range(renders):
                e = render(s, True)
                if e:
                    e['src'] = 'tts_rl'
                    pos.append(e)
        if i % 500 == 0:
            log(f'合成（文）{i}/{len(sents)}（{time.time() - t0:.0f}s, 学習 {len(pos)}, 評価 {len(care_raw)}）')
    n_sent = len(pos)
    for i, t in enumerate(terms):
        for _ in range(term_renders):
            e = render(t, True)
            if e:
                e.update(src='tts_rl', short=True)
                pos.append(e)
        e = render(t, False)  # 同じ語を、学習に使わない話者で 1 回（短い語を書けるかの評価）
        if e:
            e.update(src='eval_short', short=True, side=textnorm.care_side(t['label']))
            short_raw.append(e)
        if i % 500 == 0:
            log(f'合成（語句）{i}/{len(terms)}（{time.time() - t0:.0f}s）')
    report['tts_ne'] = {'pos_sent': n_sent, 'pos_short': len(pos) - n_sent, 'eval_care2_raw': len(care_raw),
                        'eval_short_raw': len(short_raw), 'dropped': drop,
                        'hours': round(sum(r['dur'] for r in pos) / 3600, 2), 'sec': round(time.time() - t0)}
    return pos, care_raw, short_raw


def field_sim(sw: pd.ShardWriter, raw: list[dict], seed: int) -> list[dict]:
    """評価用の合成音声に、現場の音（残響・ピッ音・雑音）を固定乱数で足して保存し直す（Stage 1 の eval_care と同じ作り）。"""
    rng = np.random.default_rng(seed)
    out = []
    sw.f.flush()
    for e in raw:
        x, _ = sf.read(io.BytesIO(pd.read_entry_bytes(sw.root, e)), dtype='float32')
        y = augment.simulate(x, rng)
        ent = sw.add_array(y)
        ent.update({k: v for k, v in e.items() if k not in ('shard', 'off', 'len', 'dur')})
        ent['dur'] = round(len(y) / SR, 3)
        out.append(ent)
    return out


def synth_ja(tmp: str, sw: pd.ShardWriter, ja: list[tuple[str, str]], report: dict, seed: int = 41, limit: int = 0):
    """日本語の負例（正解は空）。Piper の日本語の声 kokoro（CC0・1 話者）。言い方を 4 通りに振る。"""
    import logging
    logging.getLogger('piper').setLevel(logging.ERROR)
    from piper import PiperVoice
    onnx = pd.download(f'{PIPER_JA}.onnx', f'{tmp}/ja_kokoro.onnx')
    pd.download(f'{PIPER_JA}.onnx.json', f'{tmp}/ja_kokoro.onnx.json')
    voice = PiperVoice.load(onnx, config_path=f'{tmp}/ja_kokoro.onnx.json')
    rng = random.Random(seed)
    out, drop = [], {'dur': 0, 'error': 0}
    reps = {'number': 3, 'count': 4, 'vital': 3, 'reply': 4, 'phrase': 1}
    t0 = time.time()
    items = ja[:limit] if limit else ja
    for i, (text, kind) in enumerate(items):
        for _ in range(reps.get(kind, 1)):
            style = dict(pd.STYLES[rng.choice(STYLE_NAMES)])
            try:
                x = augment.trim_silence(pd.tts_one(voice, None, text, style))
            except Exception as e:  # noqa: BLE001
                drop['error'] += 1
                if drop['error'] <= 5:
                    log('⚠️ 日本語の合成に失敗:', repr(e)[:160])
                continue
            dur = len(x) / SR
            if not (0.25 <= dur <= MAX_S):
                drop['dur'] += 1
                continue
            ent = sw.add_array(x)
            ent.update(dur=round(dur, 3), text='', src='tts_neg_ja', kind='ja_tts', sub=kind, say=text, trim=False)
            out.append(ent)
        if i % 500 == 0:
            log(f'合成（日本語）{i}/{len(items)}（{time.time() - t0:.0f}s, {len(out)} 件）')
    report['tts_ja'] = {'n': len(out), 'dropped': drop, 'hours': round(sum(r['dur'] for r in out) / 3600, 2),
                        'sec': round(time.time() - t0)}
    return out


# ---------------------------------------------------------------- 実音声の負例

def _fragments(x: np.ndarray, rng: np.random.Generator, n: int, lo: float, hi: float) -> list[np.ndarray]:
    out = []
    for _ in range(n):
        L = int(SR * rng.uniform(lo, hi))
        if len(x) <= L + SR // 4:
            continue
        a = int(rng.integers(0, len(x) - L))
        out.append(x[a:a + L])
    return out


def fleurs_ja(tmp: str, sw: pd.ShardWriter, report: dict, seed: int = 51, splits=('train', 'dev', 'test'),
              eval_full: int = 150, eval_frag: int = 250, limit: int = 0):
    """日本語の実音声（FLEURS ja_jp）。train → 負例（全文 12 秒以下＋断片）。dev → eval_foreign 探索側、test → 確認側。"""
    rng = np.random.default_rng(seed)
    neg, ev = [], []
    rep = {}
    for split in splits:
        tgz = pd.download(f'{FLEURS_JA}/audio/{split}.tar.gz', f'{tmp}/fleurs_ja_{split}.tar.gz')
        n = n_full = n_frag = 0
        with tarfile.open(tgz) as t:
            for m in t:
                if not m.isfile() or not m.name.endswith('.wav'):
                    continue
                if limit and n >= limit:
                    break
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')
                x = augment.trim_silence(pd.to16k(x, sr))
                n += 1
                if len(x) < SR:
                    continue
                if split == 'train':
                    if len(x) <= MAX_S * SR:
                        ent = sw.add_array(x)
                        ent.update(dur=round(len(x) / SR, 3), text='', src='neg_ja_real', kind='ja_real', sub='full', trim=False)
                        neg.append(ent)
                        n_full += 1
                    for fr in _fragments(x, rng, 2, 1.0, 5.0):
                        ent = sw.add_array(fr)
                        ent.update(dur=round(len(fr) / SR, 3), text='', src='neg_ja_real', kind='ja_real', sub='frag', trim=False)
                        neg.append(ent)
                        n_frag += 1
                else:
                    side = 'explore' if split == 'dev' else 'confirm'
                    if n_full < eval_full:
                        ent = sw.add_array(x)
                        ent.update(dur=round(len(x) / SR, 3), text='', src='eval_foreign', kind='ja_real', sub='full', side=side, trim=False)
                        ev.append(ent)
                        n_full += 1
                    if n_frag < eval_frag:
                        for fr in _fragments(x, rng, 1, 1.0, 4.0):
                            ent = sw.add_array(fr)
                            ent.update(dur=round(len(fr) / SR, 3), text='', src='eval_foreign', kind='ja_real', sub='frag', side=side, trim=False)
                            ev.append(ent)
                            n_frag += 1
        os.remove(tgz)
        rep[split] = {'utts': n, 'full': n_full, 'frag': n_frag}
        log(f'FLEURS ja_jp {split}: {rep[split]}')
    report['fleurs_ja'] = rep
    return neg, ev


class Resumed:
    """大きなファイルを保存せずに流し読みする。塊（32MB）を 4 つ先まで同時に取り、順に渡す（1 本の接続では配布元が遅い）。
    途中で切れた・遅すぎる塊は、同じファイルを置いた次の配布元につなぎ、続きの位置から取る。"""

    def __init__(self, urls: list[str], size: int, tries: int = 20, part: int = 32 << 20, ahead: int = 4):
        self.urls, self.size, self.tries, self.part, self.ahead = urls, size, tries, part, ahead
        self.pool, self.jobs, self.asked = ThreadPoolExecutor(ahead), collections.deque(), 0
        self.buf, self.at, self.pos = b'', 0, 0
        self.t0 = self.said = time.time()

    def _part(self, start: int) -> bytes:
        got, end, why = bytearray(), min(start + self.part, self.size), ''
        for i in range(self.tries):
            if i:
                time.sleep(min(60, 3 * i))
            t0, n0 = time.time(), len(got)
            try:
                q = urllib.request.Request(self.urls[i % len(self.urls)], headers={'Range': f'bytes={start + n0}-{end - 1}'})
                with urllib.request.urlopen(q, timeout=60) as r:
                    if r.status != 206:
                        raise OSError('続きの位置からの読み出しに対応していない')
                    while len(got) < end - start and (b := r.read(1 << 20)):
                        got += b
                        sec = time.time() - t0
                        if sec > 60 and (len(got) - n0) / sec < 300_000:
                            raise OSError(f'遅い（毎秒 {(len(got) - n0) / sec / 1000:.0f}kB）')
            except (OSError, http.client.HTTPException) as e:
                why = repr(e)[:150]
            if len(got) == end - start:
                return bytes(got)
        raise OSError(f'{self.tries} 回つないでも読み切れませんでした（{start + len(got):,} / {self.size:,} バイト）: {why}')

    def read(self, n: int) -> bytes:
        if self.at == len(self.buf):
            while self.asked < self.size and len(self.jobs) < self.ahead:
                self.jobs.append(self.pool.submit(self._part, self.asked))
                self.asked += self.part
            self.buf, self.at = self.jobs.popleft().result() if self.jobs else b'', 0
            if time.time() - self.said > 60:  # 黙っていると、番犬が「固まった」と見て打ち切る（12-23 は 90 分で打ち切られた）
                self.said = time.time()
                log(f'  書庫を読んでいます {self.pos / 1e9:.1f} / {self.size / 1e9:.1f}GB（毎秒 {self.pos / (self.said - self.t0) / 1e6:.1f}MB）')
        b = self.buf[self.at:self.at + n]
        self.at += len(b)
        self.pos += len(b)
        return b

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def musan_noise(tmp: str, sw: pd.ShardWriter, report: dict, seed: int = 61, per_file: int = 4, max_files: int = 0):
    """本物の環境音（MUSAN の noise。約 6 時間・930 ファイル）。約 11GB の書庫を保存せずに流し読みして noise/ だけ取り出す。
    ファイル名で 15% を取り置いて eval_noise にする（探索 / 確認は名前で半々）。"""
    rng = np.random.default_rng(seed)
    neg, ev = [], []
    n = 0
    t0 = time.time()
    src = Resumed(MUSAN, MUSAN_BYTES)
    try:
        with tarfile.open(fileobj=src, mode='r|gz') as t:
            for m in t:
                if not m.isfile() or '/noise/' not in m.name or not m.name.endswith('.wav'):
                    continue
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')
                x = pd.to16k(x, sr)
                if len(x) < SR // 2:
                    continue
                n += 1
                name = os.path.basename(m.name)
                peak = float(np.max(np.abs(x))) + 1e-9
                held = h01('musan:' + name) < 0.15
                frs = _fragments(x, rng, per_file, 1.5, 8.0) or [x[: int(MAX_S * SR)]]
                for fr in frs:
                    y = fr / peak * 10 ** (rng.uniform(-30, -6) / 20)  # 音量をばらつかせる（−30〜−6 dBFS）
                    ent = sw.add_array(y.astype(np.float32))
                    ent.update(dur=round(len(y) / SR, 3), text='', kind='noise_real', file=name, trim=False)
                    if held:
                        ent.update(src='eval_noise', side='explore' if int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 2 == 0 else 'confirm')
                        ev.append(ent)
                    else:
                        ent['src'] = 'neg_noise'
                        neg.append(ent)
                if max_files and n >= max_files:
                    break
    except (tarfile.TarError, EOFError, OSError) as e:  # 途中で切れても、そこまでに取れた分は使う
        report['musan_partial'] = repr(e)[:200]
    finally:
        src.close()
    report['musan'] = {'files': n, 'neg': len(neg), 'eval': len(ev), 'sec': round(time.time() - t0),
                       'hours': round(sum(r['dur'] for r in neg) / 3600, 2)}
    log('MUSAN noise:', report['musan'])
    return neg, ev


# ---------------------------------------------------------------- 仕上げの確認

def check_tokenizer(tok_dir: str, entries: list[dict], report: dict) -> list[dict]:
    """Stage 1 のトークナイザで書けない文字（unk）を含む正例は学習に入れない（書けない文字は学べない）。"""
    mp = os.path.join(tok_dir, 'tokenizer.model')
    if not os.path.exists(mp):
        report['tokenizer_check'] = 'tokenizer なし（確認を飛ばす）'
        return entries
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=mp)
    unk = sp.unk_id()
    keep, bad, chars = [], 0, {}
    cache = {}
    for e in entries:
        t = e.get('text') or ''
        if t not in cache:
            ids = sp.encode(t)
            cache[t] = unk in ids
            if cache[t]:
                for ch in set(t):
                    if ch != ' ' and unk in sp.encode(ch):
                        chars[ch] = chars.get(ch, 0) + 1
        if cache[t]:
            bad += 1
        else:
            keep.append(e)
    report['tokenizer_check'] = {'dropped': bad, 'unknown_chars': dict(sorted(chars.items(), key=lambda kv: -kv[1])[:30]),
                                 'texts': len(cache), 'texts_with_unk': sum(cache.values())}
    return keep


def review(out: str, baseline: str = '', n: int = 300, seed: int = 7) -> dict:
    """人（Claude）が見直すための抜き取り rl_review.json を作る。採否の判定専用（確認側）の発話は入れない。"""
    rng = random.Random(seed)

    def sample(name: str, k: int) -> list[dict]:
        p = os.path.join(out, 'manifests', name + '.jsonl')
        rows = [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()] if os.path.exists(p) else []
        rows = rng.sample(rows, min(k, len(rows)))
        keys = ('text', 'say', 'dur', 'voice', 'spk', 'style', 'short', 'kind', 'sub', 'terms', 'file')
        return [{kk: r[kk] for kk in keys if r.get(kk) not in (None, '')} for r in rows]

    rv = {'report': json.load(open(os.path.join(out, 'rl_report.json'), encoding='utf-8')),
          'rl_pos': sample('rl_pos', n), 'rl_neg': sample('rl_neg', n)}
    if baseline and os.path.exists(baseline):
        ev = {}
        for name, r in json.load(open(baseline, encoding='utf-8')).items():
            if not isinstance(r, dict) or 'per' not in r:
                continue
            rows = [p for p in r['per'] if p.get('side') == 'explore']
            ev[name] = dict({k: v for k, v in r.items() if k != 'per'}, per_explore=rng.sample(rows, min(400, len(rows))))
        rv['baseline'] = ev
    with open(os.path.join(out, 'rl_review.json'), 'w', encoding='utf-8') as f:
        json.dump(rv, f, ensure_ascii=False)
    return rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--review-only', default=None, metavar='BASELINE.json',
                    help='データは作らず、見直し用の抜き取り rl_review.json だけ作る（比較モデルの評価結果があれば渡す）')
    ap.add_argument('--tmp', default='/tmp/asr_rl')
    ap.add_argument('--base-data', default='', help='Stage 1 のデータ（manifests/ と tokenizer/ を読むだけ）')
    ap.add_argument('--app-dir', default='', help='手元の MagiTranslator（試験用。省くと決まった版をダウンロード）')
    ap.add_argument('--app-sha', default=APP_SHA)
    ap.add_argument('--skip', default='', help='試験用: tts_ne,tts_ja,fleurs_ja,musan を飛ばす')
    ap.add_argument('--max-sents', type=int, default=0, help='試験用: 合成する文数を絞る')
    ap.add_argument('--limit', type=int, default=0, help='試験用: 実音声・日本語の件数を絞る')
    a = ap.parse_args()
    if a.review_only is not None:
        rv = review(a.out, a.review_only)
        log('見直し用の抜き取り:', {k: (len(v) if isinstance(v, list) else list(v)) for k, v in rv.items() if k != 'report'})
        return
    os.makedirs(a.tmp, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    skip = set(a.skip.split(',')) - {''}
    report = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'app_sha': a.app_sha if not a.app_dir else 'local'}
    m = os.path.join(a.out, 'manifests')

    files = fetch_app(a.tmp, a.app_sha, a.app_dir)
    exclude, held, done = base_texts(a.base_data) if a.base_data else (set(), set(), set())
    texts = build_texts(files, exclude, held)
    report['texts'] = dict(texts['stats'], base_exclude=len(exclude), base_held=len(held),
                           already_in_stage1_tts=sum(1 for s in texts['sents'] if s['label'] in done))
    rt = reward_terms(texts['sents'])
    report['reward_terms'] = {'kept': len(rt['terms']), 'of': len(textnorm.CARE_TERMS_V2),
                              'no_support': sorted(k for k, n in rt['support'].items() if n < 2)}
    log('原稿:', json.dumps(report['texts'], ensure_ascii=False))
    log('重要語:', json.dumps(report['reward_terms'], ensure_ascii=False))
    with open(os.path.join(a.out, 'rl_terms.json'), 'w', encoding='utf-8') as f:
        json.dump(rt, f, ensure_ascii=False, indent=1)
    pd.write_jsonl(os.path.join(a.out, 'rl_texts.jsonl'), texts['inventory'])

    sw = pd.ShardWriter(a.out)
    pos, care2, short, neg, foreign, noise_ev = [], [], [], [], [], []
    if 'tts_ne' not in skip:
        pos, care_raw, short_raw = synth_ne(a.tmp, sw, texts, report, max_sents=a.max_sents)
        care2 = field_sim(sw, care_raw, seed=2234)
        short = field_sim(sw, short_raw, seed=3234)
        for e in pos:  # 報酬で数える重要語を、発話ごとに書いておく
            e['terms'] = [k for k, f in rt['terms'].items() if textnorm.has_term(e['text'], f)]
        pos = check_tokenizer(os.path.join(a.base_data, 'tokenizer') if a.base_data else '', pos, report)
    if 'tts_ja' not in skip:
        try:
            neg += synth_ja(a.tmp, sw, texts['ja'], report, limit=a.limit)
        except Exception as e:  # noqa: BLE001  日本語の合成（pyopenjtalk が要る）が動かなくても残りは作る
            report['tts_ja_error'] = repr(e)[:300]
            log('⚠️ 日本語の合成ができませんでした:', report['tts_ja_error'])
    if 'fleurs_ja' not in skip:
        try:
            n2, foreign = fleurs_ja(a.tmp, sw, report, limit=a.limit)
            neg += n2
        except Exception as e:  # noqa: BLE001  取れなくても残りは作る（報告に残す）
            report['fleurs_ja_error'] = repr(e)[:300]
            log('⚠️ FLEURS ja_jp を取れませんでした:', report['fleurs_ja_error'])

    def save():
        sw.f.flush()
        for name, rows in (('rl_pos', pos), ('rl_neg', neg), ('eval_care2', care2), ('eval_short', short), ('eval_foreign', foreign), ('eval_noise', noise_ev)):
            pd.write_jsonl(f'{m}/{name}.jsonl', rows)
        report['counts'] = {'rl_pos': len(pos), 'rl_neg': len(neg), 'eval_care2': len(care2), 'eval_short': len(short),
                            'eval_foreign': len(foreign), 'eval_noise': len(noise_ev),
                            'neg_by_kind': {k: sum(1 for e in neg if e.get('kind') == k) for k in sorted({e.get('kind') for e in neg})}}
        report['hours'] = {'rl_pos': round(sum(e['dur'] for e in pos) / 3600, 2), 'rl_neg': round(sum(e['dur'] for e in neg) / 3600, 2)}
        report['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        report['shards'] = sorted(os.listdir(os.path.join(a.out, 'shards')))
        report['shard_gb'] = round(sum(os.path.getsize(os.path.join(a.out, 'shards', s)) for s in report['shards']) / 1e9, 2)
        json.dump(report, open(os.path.join(a.out, 'rl_report.json'), 'w'), ensure_ascii=False, indent=1)
    save()  # 雑音の書庫（11GB）で止まっても、ここまでの分（約 1 時間 40 分ぶん）は使える
    if 'musan' not in skip:
        try:
            n3, noise_ev = musan_noise(a.tmp, sw, report, max_files=a.limit)
            neg += n3
        except Exception as e:  # noqa: BLE001
            report['musan_error'] = repr(e)[:300]
            log('⚠️ MUSAN を取れませんでした:', report['musan_error'])
    save()
    sw.close()
    log('完了', json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
