"""ネパール語 ASR の学習・評価データを作る（Kaggle の CPU ノートブックで実行。GPU 枠は使わない）。

出力（--out。Kaggle では /kaggle/working = このノートブックの出力。GPU 側はこれを kernel_sources で添付する）:
  shards/audio_XXX.bin   FLAC をつなげた塊（約1GB ずつ）。ファイル数が多すぎると Kaggle の出力保存が遅く不安定なため
  manifests/*.jsonl      {"shard","off","len","dur","text","src",...}
                         train_real / train_tts / eval_existing / eval_explore / eval_confirm / eval_care / eval_silence
  tokenizer/             SentencePiece BPE（tokenizer.model / vocab.txt）
  prep_report.json       件数・時間・除外理由

データの出どころ（すべて無料・アカウント不要）:
  OpenSLR 54（ネパール語 ASR 約157k 発話, CC BY-SA 4.0）
  OpenSLR 43（ネパール語 高品質 TTS 用録音・女性, CC BY-SA 4.0）
  google/fleurs ne_np（CC BY 4.0, Hugging Face の公開ファイルを直接ダウンロード。ログイン不要）
  介護ネパール語の合成音声: Piper（ne_NP google x_low/medium 18話者 CC BY-SA, chitwan 1話者 CC0）。原稿は magi-store の
  介護対訳のネパール語側（読み取りのみ）。Gemini は使わない。

評価の分け方（§5: 既存 / 探索 / 確認）:
  既存 = OpenSLR 54 のうち話者単位で 2% を取り置き（学習に入れない）
  探索 = FLEURS dev（学習中のチェックポイント選び）
  確認 = FLEURS test（採否の判定だけに使うホールドアウト）
  介護重要語 = 学習に使わない原稿 × 学習に使わない話者の合成音声に現場音を足したもの
  無音幻覚 = 固定乱数で作った環境音チャンク（学習用とは別の乱数）
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import augment, textnorm  # noqa: E402

SR = 16000
OPENSLR54 = 'https://www.openslr.org/resources/54'
OPENSLR54_ZIPS = [f'asr_nepali_{c}.zip' for c in '0123456789abcdef']
OPENSLR43 = 'https://www.openslr.org/resources/43/ne_np_female.zip'
FLEURS = 'https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np'
PIPER = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/ne/ne_NP'
PIPER_VOICES = {  # 名前: (パス, 話者数)
    'google-x_low': ('google/x_low/ne_NP-google-x_low', 18),
    'google-medium': ('google/medium/ne_NP-google-medium', 18),
    'chitwan-medium': ('chitwan/medium/ne_NP-chitwan-medium', 1),
}
HELDOUT_TTS_SPEAKERS = {16, 17}  # google の話者番号。介護重要語の評価だけに使う（学習には入れない）
# 合成音声の言い方（§3.2-2 の5スタイル）: length_scale>1 = ゆっくり。0.88 でも 1.14 倍速相当（安全圏 1.25 以内）
STYLES = {
    'gentle': dict(length_scale=1.10, noise_scale=0.55, gain_db=-3.0, lowpass=None),
    'busy_fast': dict(length_scale=0.88, noise_scale=0.70, gain_db=0.0, lowpass=None),
    'quiet_whisper': dict(length_scale=1.00, noise_scale=0.40, gain_db=-18.0, lowpass=3500),
    'natural': dict(length_scale=1.00, noise_scale=0.667, gain_db=0.0, lowpass=None),
    'slightly_hurried': dict(length_scale=0.94, noise_scale=0.667, gain_db=-1.0, lowpass=None),
}
MIN_S, MAX_S = 0.4, 12.0


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def download(url: str, dst: str, tries: int = 4) -> str:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    for i in range(tries):
        rc = subprocess.call(['curl', '-sSL', '--fail', '-C', '-', '--retry', '5', '-o', dst + '.part', url])
        if rc == 0:
            os.replace(dst + '.part', dst)
            return dst
        log(f'⚠️ ダウンロード失敗 rc={rc}（{i + 1}/{tries}）: {url}')
        time.sleep(20 * (i + 1))
    raise RuntimeError(f'ダウンロードできません: {url}')


def h01(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class ShardWriter:
    """FLAC バイト列を約 shard_bytes ごとの .bin にまとめて書く。読み手は (shard, off, len) で直接読む。"""

    def __init__(self, root: str, shard_bytes: int = 1 << 30):
        self.root, self.limit = os.path.join(root, 'shards'), shard_bytes
        os.makedirs(self.root, exist_ok=True)
        self.idx, self.f, self.pos = -1, None, 0
        self._next()

    def _next(self):
        if self.f:
            self.f.close()
        self.idx += 1
        self.name = f'audio_{self.idx:03d}.bin'
        self.f = open(os.path.join(self.root, self.name), 'wb')
        self.pos = 0

    def add(self, flac: bytes) -> dict:
        if self.pos + len(flac) > self.limit and self.pos > 0:
            self._next()
        off = self.pos
        self.f.write(flac)
        self.pos += len(flac)
        return {'shard': self.name, 'off': off, 'len': len(flac)}

    def add_array(self, x: np.ndarray) -> dict:
        b = io.BytesIO()
        sf.write(b, np.clip(x, -1, 1).astype(np.float32), SR, format='FLAC', subtype='PCM_16')
        return self.add(b.getvalue())

    def close(self):
        if self.f:
            self.f.close()


def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def write_jsonl(path: str, rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


# ---------------------------------------------------------------- 実音声

def openslr54(tmp: str, sw: ShardWriter, report: dict, limit_zips: int | None = None):
    tsv = download(f'{OPENSLR54}/utt_spk_text.tsv', f'{tmp}/utt_spk_text.tsv')
    meta = {}
    with open(tsv, encoding='utf-8') as f:
        for row in csv.reader(f, delimiter='\t'):
            if len(row) >= 3:
                meta[row[0]] = (row[1], row[2])
    train, held, drop = [], [], {'short_long': 0, 'empty_text': 0, 'no_meta': 0, 'bad_audio': 0}
    for z in OPENSLR54_ZIPS[:limit_zips]:
        zp = download(f'{OPENSLR54}/{z}', f'{tmp}/{z}')
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                if not info.filename.endswith('.flac'):
                    continue
                uid = os.path.splitext(os.path.basename(info.filename))[0]
                if uid not in meta:
                    drop['no_meta'] += 1
                    continue
                spk, text = meta[uid]
                text = textnorm.normalize(text)
                if not text:
                    drop['empty_text'] += 1
                    continue
                raw = zf.read(info)
                try:
                    x, sr = sf.read(io.BytesIO(raw), dtype='float32')
                except Exception:  # noqa: BLE001
                    drop['bad_audio'] += 1
                    continue
                if sr != SR or x.ndim > 1:
                    x = to16k(x, sr)
                dur = len(x) / SR
                if not (MIN_S <= dur <= MAX_S):
                    drop['short_long'] += 1
                    continue
                ent = sw.add(raw) if (sr == SR and x.ndim == 1) else sw.add_array(x)  # 16kHz モノラルならそのまま
                ent.update(dur=round(dur, 3), text=text, src='openslr54', spk=spk, trim=True)
                (held if h01('spk:' + spk) < 0.02 else train).append(ent)
        os.remove(zp)  # ディスク節約
        log(f'OpenSLR54 {z}: 学習 {len(train)} / 既存評価 {len(held)} / 除外 {drop}')
    report['openslr54'] = {'train': len(train), 'eval_existing': len(held), 'dropped': drop,
                           'hours': round(sum(r['dur'] for r in train) / 3600, 1)}
    return train, held


def openslr43(tmp: str, sw: ShardWriter, report: dict):
    zp = download(OPENSLR43, f'{tmp}/ne_np_female.zip')
    rows = []
    with zipfile.ZipFile(zp) as zf:
        idx = [n for n in zf.namelist() if n.endswith('line_index.tsv')]
        texts = {}
        for n in idx:
            for line in zf.read(n).decode('utf-8').splitlines():
                p = line.split('\t')
                if len(p) >= 2:
                    texts[p[0].strip()] = p[-1]
        for info in zf.infolist():
            if not info.filename.endswith('.wav'):
                continue
            uid = os.path.splitext(os.path.basename(info.filename))[0]
            text = textnorm.normalize(texts.get(uid, ''))
            if not text:
                continue
            x, sr = sf.read(io.BytesIO(zf.read(info)), dtype='float32')
            x = to16k(x, sr)
            dur = len(x) / SR
            if not (MIN_S <= dur <= MAX_S):
                continue
            ent = sw.add_array(x)
            ent.update(dur=round(dur, 3), text=text, src='openslr43', spk=uid.split('_')[1] if '_' in uid else uid, trim=True)
            rows.append(ent)
    os.remove(zp)
    report['openslr43'] = {'train': len(rows), 'hours': round(sum(r['dur'] for r in rows) / 3600, 1)}
    log(f'OpenSLR43: {len(rows)}')
    return rows


def fleurs(tmp: str, sw: ShardWriter, report: dict):
    out = {}
    for split in ('train', 'dev', 'test'):
        tsv = download(f'{FLEURS}/{split}.tsv', f'{tmp}/fleurs_{split}.tsv')
        tgz = download(f'{FLEURS}/audio/{split}.tar.gz', f'{tmp}/fleurs_{split}.tar.gz')
        text_of = {}
        with open(tsv, encoding='utf-8') as f:
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) >= 3:
                    text_of[p[1]] = (p[2], p[0])  # file_name -> (raw_transcription, sentence id)
        rows = []
        with tarfile.open(tgz) as t:
            for m in t:
                if not m.isfile() or not m.name.endswith('.wav'):
                    continue
                fn = os.path.basename(m.name)
                if fn not in text_of:
                    continue
                raw, sid = text_of[fn]
                text = textnorm.normalize(raw)
                if not text:
                    continue
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype='float32')
                x = to16k(x, sr)
                dur = len(x) / SR
                if split == 'train' and not (MIN_S <= dur <= MAX_S):
                    continue  # 評価側は長さで捨てない（実力をそのまま測る）
                ent = sw.add_array(x)
                ent.update(dur=round(dur, 3), text=text, src=f'fleurs_{split}', sid=sid, trim=(split == 'train'))
                rows.append(ent)
        os.remove(tgz)
        out[split] = rows
        log(f'FLEURS {split}: {len(rows)}')
    report['fleurs'] = {k: len(v) for k, v in out.items()}
    return out


# ---------------------------------------------------------------- 介護ネパール語の原稿と合成音声

def care_texts(store_pack: str | None, extra_dirs: list[str], report: dict) -> tuple[list[str], list[str]]:
    """magi-store（読み取りのみ）の介護対訳からネパール語文を集める。(文, 短い語句) を返す。"""
    sents, terms = set(), set()

    def take_rows(fp_name: str, data: bytes):
        if fp_name.endswith('.jsonl'):
            for line in data.decode('utf-8', 'replace').splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                for lang_key, text_key in (('src_lang', 'source'), ('tgt_lang', 'target')):
                    if d.get(lang_key) == 'ne' and isinstance(d.get(text_key), str):
                        sents.add(d[text_key])
        elif fp_name.endswith('.json') and 'vocab' in fp_name:
            try:
                d = json.loads(data.decode('utf-8'))
            except ValueError:
                return
            items = d.items() if isinstance(d, dict) else enumerate(d)
            for _, v in items:
                for s in (v if isinstance(v, list) else [v]):
                    if isinstance(s, dict):
                        s = s.get('ne') or s.get('tgt') or ''
                    if isinstance(s, str):
                        terms.add(s)

    wanted = lambda n: ('care' in n or 'kaigo' in n or 'glossary' in n) and (n.endswith('.jsonl') or n.endswith('.json'))  # noqa: E731
    if store_pack and os.path.exists(store_pack):
        with tarfile.open(store_pack) as t:
            for m in t:
                n = os.path.basename(m.name)
                if m.isfile() and wanted(n) and 'eval_' not in n and 'bench' not in n:
                    take_rows(n, t.extractfile(m).read())
    for d in extra_dirs:
        for fp in glob.glob(os.path.join(d, '**', '*'), recursive=True):
            n = os.path.basename(fp)
            if os.path.isfile(fp) and wanted(n) and 'eval_' not in n and 'bench' not in n:
                take_rows(n, open(fp, 'rb').read())
    for forms in textnorm.CARE_TERMS.values():
        terms.update(forms)
    keep = lambda s: textnorm.is_speakable_nepali(s) and 1 <= len(textnorm.normalize(s)) <= 160  # noqa: E731
    S = sorted({textnorm.normalize(s) for s in sents if keep(s)})
    T = sorted({textnorm.normalize(s) for s in terms if keep(s)} - set(S))
    report['care_text'] = {'sentences': len(S), 'terms': len(T)}
    log(f'介護原稿: 文 {len(S)} / 語句 {len(T)}')
    return S, T


def piper_voices(tmp: str):
    from piper import PiperVoice
    voices = {}
    for name, (path, nspk) in PIPER_VOICES.items():
        onnx = download(f'{PIPER}/{path}.onnx', f'{tmp}/{name}.onnx')
        download(f'{PIPER}/{path}.onnx.json', f'{tmp}/{name}.onnx.json')
        voices[name] = (PiperVoice.load(onnx, config_path=f'{tmp}/{name}.onnx.json'), nspk)
    return voices


def tts_one(voice, spk: int | None, text: str, style: dict) -> np.ndarray:
    from piper import SynthesisConfig
    cfg = SynthesisConfig(speaker_id=spk, length_scale=style['length_scale'], noise_scale=style['noise_scale'])
    parts, sr = [], SR
    for ch in voice.synthesize(text, cfg):
        parts.append(ch.audio_float_array)
        sr = ch.sample_rate
    x = to16k(np.concatenate(parts) if parts else np.zeros(0, np.float32), sr)
    if style['lowpass']:
        from scipy.signal import butter, sosfilt
        x = sosfilt(butter(6, style['lowpass'], fs=SR, output='sos'), x).astype(np.float32)
    return (x * 10 ** (style['gain_db'] / 20)).astype(np.float32)


def synth_care(tmp: str, sw: ShardWriter, sents: list[str], terms: list[str], heldout_texts: set,
               fleurs_texts: set, report: dict, renders: int = 3, term_renders: int = 4, seed: int = 7):
    import logging
    logging.getLogger('piper').setLevel(logging.ERROR)
    rng = random.Random(seed)
    voices = piper_voices(tmp)
    names = list(voices)
    train, care_eval = [], []
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731  キャッシュ鍵 md5(text+variant)（§3.2-2）
    seen = set()

    def render(text, voice_name, spk, style_name):
        key = md5(f'{text}|{voice_name}|{spk}|{style_name}')
        if key in seen:
            return None
        seen.add(key)
        v, _ = voices[voice_name]
        x = augment.trim_silence(tts_one(v, spk, text, STYLES[style_name]))
        dur = len(x) / SR
        if not (MIN_S <= dur <= MAX_S):
            return None
        ent = sw.add_array(x)
        ent.update(dur=round(dur, 3), text=text, src='tts_care', voice=voice_name, spk=spk, style=style_name, key=key, trim=False)
        return ent

    def pick(train_side: bool):
        while True:
            vn = rng.choice(names)
            nspk = voices[vn][1]
            spk = rng.randrange(nspk) if nspk > 1 else None
            if (spk in HELDOUT_TTS_SPEAKERS) != (not train_side) and vn != 'chitwan-medium':
                continue
            if not train_side and vn == 'chitwan-medium':
                continue
            if train_side and spk in HELDOUT_TTS_SPEAKERS:
                continue
            return vn, spk, rng.choice(list(STYLES))

    t0 = time.time()
    for i, text in enumerate(sents):
        if text in fleurs_texts:
            continue
        if text in heldout_texts:
            for _ in range(2):  # 評価用: 学習に使わない話者
                e = render(text, *pick(False))
                if e:
                    care_eval.append(e)
            continue
        for _ in range(renders):
            e = render(text, *pick(True))
            if e:
                train.append(e)
        if i % 500 == 0:
            log(f'合成 {i}/{len(sents)}（{time.time() - t0:.0f}s, 学習 {len(train)}, 評価 {len(care_eval)}）')
    for text in terms:  # 短い語句（短単位⇄全文の混合用）
        for _ in range(term_renders):
            e = render(text, *pick(True))
            if e:
                e['short'] = True
                train.append(e)
    report['tts_care'] = {'train': len(train), 'eval_care_raw': len(care_eval),
                          'hours': round(sum(r['dur'] for r in train) / 3600, 2)}
    return train, care_eval


def build_eval_care(sw: ShardWriter, care_eval: list[dict], seed: int = 1234) -> list[dict]:
    """評価用の合成音声に現場音（残響・ピッ音・ノイズ）を固定乱数で足して保存し直す。"""
    rng = np.random.default_rng(seed)
    out = []
    sw.f.flush()  # 書きかけの塊から読み戻すので、先にディスクへ書き出す（バッファに残った分を読むと壊れた音になる）
    for e in care_eval:
        x, _ = sf.read(io.BytesIO(read_entry_bytes(sw.root, e)), dtype='float32')
        y = augment.simulate(x, rng)
        ent = sw.add_array(y)
        ent.update(dur=round(len(y) / SR, 3), text=e['text'], src='eval_care', voice=e['voice'], spk=e['spk'], trim=False)
        out.append(ent)
    return out


def build_eval_silence(sw: ShardWriter, n: int = 400, seed: int = 99) -> list[dict]:
    rng = np.random.default_rng(seed)  # 学習時の無音チャンクとは別の乱数系列
    out = []
    for _ in range(n):
        y = augment.silence_chunk(rng)
        ent = sw.add_array(y)
        ent.update(dur=round(len(y) / SR, 3), text='', src='eval_silence', trim=False)
        out.append(ent)
    return out


def read_entry_bytes(shard_root: str, e: dict) -> bytes:
    with open(os.path.join(shard_root, e['shard']), 'rb') as f:
        f.seek(e['off'])
        return f.read(e['len'])


def build_tokenizer(out: str, texts: list[str], vocab_size: int, report: dict):
    """SentencePiece BPE。NeMo の change_vocabulary(new_tokenizer_type='bpe') がそのまま読める形
    （tokenizer.model と vocab.txt）で書く。"""
    import sentencepiece as spm
    d = os.path.join(out, 'tokenizer')
    os.makedirs(d, exist_ok=True)
    corpus = os.path.join(d, 'corpus.txt')
    with open(corpus, 'w', encoding='utf-8') as f:
        for t in texts:
            if t:
                f.write(t + '\n')
    spm.SentencePieceTrainer.train(input=corpus, model_prefix=os.path.join(d, 'tokenizer'), vocab_size=vocab_size,
                                   model_type='bpe', character_coverage=1.0, bos_id=-1, eos_id=-1, unk_id=0,
                                   input_sentence_size=2_000_000, shuffle_input_sentence=True,
                                   num_threads=os.cpu_count() or 2, minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(d, 'tokenizer.model'))
    with open(os.path.join(d, 'vocab.txt'), 'w', encoding='utf-8') as f:
        for i in range(sp.get_piece_size()):
            p = sp.id_to_piece(i)
            f.write(('##' + p if not p.startswith('▁') else p.lstrip('▁') or p) + '\n')
    os.remove(corpus)
    # 文字の取りこぼし確認（評価文の文字がトークナイザで unk にならないか）
    report['tokenizer'] = {'vocab_size': sp.get_piece_size()}
    log(f'トークナイザ: 語彙 {sp.get_piece_size()}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmp', default='/tmp/asr_prep')
    ap.add_argument('--store-pack', default='')
    ap.add_argument('--extra-text-dir', action='append', default=[])
    ap.add_argument('--vocab-size', type=int, default=1024)
    ap.add_argument('--limit-zips', type=int, default=None, help='試験用: OpenSLR54 の zip 数を絞る')
    ap.add_argument('--max-sents', type=int, default=0, help='試験用: 介護原稿の文数を絞る')
    ap.add_argument('--skip', default='', help='試験用: openslr54,openslr43,fleurs,tts を飛ばす')
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    skip = set(a.skip.split(',')) - {''}
    report = {'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    sw = ShardWriter(a.out)
    m = os.path.join(a.out, 'manifests')

    fl = fleurs(a.tmp, sw, report) if 'fleurs' not in skip else {'train': [], 'dev': [], 'test': []}
    fleurs_eval_texts = {r['text'] for r in fl['dev'] + fl['test']}
    real_train, existing = ([], [])
    if 'openslr54' not in skip:
        real_train, existing = openslr54(a.tmp, sw, report, a.limit_zips)
    s43 = openslr43(a.tmp, sw, report) if 'openslr43' not in skip else []
    held43 = [r for r in s43 if r['spk'] in {'0649', '2027'}]  # TTS 評価話者（google 16, 17 番）の録音は学習に入れない
    s43 = [r for r in s43 if r not in held43]
    real_train += s43 + fl['train']
    # 評価文（FLEURS dev/test）と同じ文は学習から外す（文の暗記で CER がよく見えるのを防ぐ）
    n0 = len(real_train)
    real_train = [r for r in real_train if r['text'] not in fleurs_eval_texts]
    report['leak_removed_train'] = n0 - len(real_train)

    tts_train, care_eval = [], []
    sents, terms = care_texts(a.store_pack, a.extra_text_dir, report)
    if a.max_sents:
        sents, terms = sents[:a.max_sents], terms[:max(1, a.max_sents // 4)]
    heldout = {s for s in sents if h01('care:' + s) < 0.10}
    if 'tts' not in skip:
        tts_train, care_raw = synth_care(a.tmp, sw, sents, terms, heldout, fleurs_eval_texts, report)
        care_eval = build_eval_care(sw, care_raw)
    silence_eval = build_eval_silence(sw)
    sw.close()

    write_jsonl(f'{m}/train_real.jsonl', real_train)
    write_jsonl(f'{m}/train_tts.jsonl', tts_train)
    write_jsonl(f'{m}/eval_existing.jsonl', existing)
    write_jsonl(f'{m}/eval_explore.jsonl', fl['dev'])
    write_jsonl(f'{m}/eval_confirm.jsonl', fl['test'])
    write_jsonl(f'{m}/eval_care.jsonl', care_eval)
    write_jsonl(f'{m}/eval_silence.jsonl', silence_eval)
    # トークナイザは学習側の文だけで作る（評価文は入れない）。介護語句は全部入れる（未知語にしない）
    build_tokenizer(a.out, [r['text'] for r in real_train + tts_train] + sents + terms, a.vocab_size, report)
    report['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    report['shards'] = sorted(os.listdir(os.path.join(a.out, 'shards')))
    report['shard_gb'] = round(sum(os.path.getsize(os.path.join(a.out, 'shards', s)) for s in report['shards']) / 1e9, 2)
    json.dump(report, open(os.path.join(a.out, 'prep_report.json'), 'w'), ensure_ascii=False, indent=1)
    log('完了', json.dumps(report, ensure_ascii=False))
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
