"""学習したネパール語の Parakeet（スマホ用の int8）を、アプリの実行部のまま、今の Whisper（asr/whisper_app.py）と同じ音で測り、対で比べる。

  python -m asr.parakeet_app fetch --out model --work w              Kaggle の非公開の保管場所から、採用中のスマホ用のファイルを model に取り出す。
         スマホ用のファイルがまだ無ければ、採用中のモデル（それも無ければ途中のいちばん良い保存）とトークナイザを w に置く（asr/export_onnx.py で直す）
  python -m asr.parakeet_app mix before_s3a model 0.9 --out w         保管場所の 2 つの重みを混ぜて w/best.ckpt に置く（asr/mix_eval.py で選んだ割合）
  python -m asr.parakeet_app seal model model.bin ／ open model.bin model   別の機械へ渡すための暗号化と、その逆（鍵は Kaggle の秘密から作る）
  python -m asr.whisper_app prep --shard 0/8 --out d [--rl 場所]      試験の音（Whisper のときと同じもの）
  python -m asr.parakeet_app run --data d --bin 実行ファイル --model model --out d/raw.tsv
  python -m asr.parakeet_app score --data d --raw d/raw.tsv --out s0.json [--ctc]     --ctc = アプリが照合に使う、もう 1 つの出力（CTC ヘッド）の文で数える
  python -m asr.parakeet_app report s*.json --whisper whisper_ne_app.json --out parakeet_ne_app.json

置き換えてよいかの線（利用者にまだ確かめていない案。結果を見る前に決めた）のうち、ここで測れるもの:
  1 FLEURS test の文字の誤り（アプリで見える形）が Whisper より 20% 以上少なく、対で比べた差の 95% の幅がすべて 0 より下
  2 介護の用語・短い言葉（確認側）が、Whisper より減らない
  3 無音・環境音だけの音に何か書くのは 5% 以下で、Whisper より増えない
  4 10 秒の声で、Whisper より遅くない（使用メモリは別に表示）
文も重みも、記録にも成果物にも出さない。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile

import numpy as np

from asr import ne_numbers, textnorm, whisper_app

APP_FILES = ['encoder.int8.onnx', 'decoder.int8.onnx', 'joint.int8.onnx', 'vocab.txt', 'mel_fb.bin', 'window.bin',
             'config.json', 'ctc_w.bin', 'ctc_b.bin']  # export_onnx.py と同じ（あちらは torch を読むので、ここに写す）


def fetch(out: str, work: str):
    from asr import kaggle_asr as ka
    pack, meta = ka.fetch_store('store'), {}
    if not pack:
        raise SystemExit(f'保管場所 {ka.STORE_SLUG} がまだありません')
    for d in (out, work + '/tokenizer'):
        os.makedirs(d, exist_ok=True)
    with tarfile.open(pack) as t:
        for m in t:
            p = os.path.normpath(m.name).split('/')
            to = (f'{out}/{p[2]}' if p[:2] == ['adopted', 'Parakeet_ne'] and len(p) == 3
                  else f'{work}/{p[0]}.ckpt' if p in (['adopted', 'model.ckpt'], ['state', 'best.ckpt'])
                  else f'{work}/tokenizer/{p[-1]}' if p[:-1] in (['tokenizer'], ['adopted', 'tokenizer']) else '')
            if m.isfile() and to:
                with open(to, 'wb') as f:
                    shutil.copyfileobj(t.extractfile(m), f, 1 << 24)
            elif p in (['state', 'train_state.json'], ['adopted', 'eval.json']):
                meta[p[1]] = json.load(t.extractfile(m))
    os.remove(pack)
    st = meta.get('train_state.json', {})
    print('学習の記録:', {k: st.get(k) for k in ('gs', 'train_layers', 'best_val', 'best_step')})
    for k, v in meta.get('eval.json', {}).items():
        if k.startswith('eval_') and isinstance(v, dict):
            print('学習側の判定のときの数字', k, {a: b for a, b in v.items() if isinstance(b, (int, float))})
    if os.path.exists(out + '/encoder.int8.onnx'):
        print('採用中のモデルを使います')
        return
    for name, what in (('adopted', '採用中のモデル（スマホ用のファイルがまだ無いので、ここで作ります）'),
                       ('state', '途中のいちばん良い保存（まだ採用したモデルがありません）')):
        if os.path.exists(f'{work}/{name}.ckpt'):
            os.replace(f'{work}/{name}.ckpt', work + '/best.ckpt')
            print(what + 'を使います')
            return
    raise SystemExit('保管場所に、測れるモデルがありません')


def mixed(a: str, b: str, x: float, work: str):
    from asr import mix_eval
    f = mix_eval.fetch_weights([a, b], work)
    mix_eval.blend(f[a], f[b], x, work + '/best.ckpt')


def _key() -> bytes:
    """この実行の中だけで使う鍵。Kaggle の秘密（公開の記録には出ない）と実行の番号から作る。"""
    return hashlib.scrypt(os.environ['KAGGLE_API_TOKEN'].encode(), salt=('parakeet_app ' + os.environ['GITHUB_RUN_ID']).encode(), n=2 ** 14, r=8, p=1, dklen=32)


def seal(src: str, dst: str):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as t:
        t.add(src, arcname='.', filter=lambda m: None if '_fp32' in m.name else m)
    nonce = os.urandom(12)
    with open(dst, 'wb') as f:
        f.write(nonce + AESGCM(_key()).encrypt(nonce, buf.getvalue(), None))


def unseal(src: str, dst: str):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    b = open(src, 'rb').read()
    with tarfile.open(fileobj=io.BytesIO(AESGCM(_key()).decrypt(b[:12], b[12:], None))) as t:
        t.extractall(dst, filter='data')


def pack(model: str, dst: str, folder: str = 'Parakeet_ne', licence: str = 'LICENSE.txt'):
    """アプリが取りに行く 1 つの zip にまとめる。時刻を入れず圧縮もしないので、中身が同じなら、いつ作っても同じ SHA-256 になる
    （アプリには先に SHA-256 を書いておき、あとで公開するファイルと合うかを確かめられる）。"""
    import zipfile
    files = {f: os.path.join(model, f) for f in APP_FILES}
    files['LICENSE.txt'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app_parakeet', licence)
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_STORED) as z:
        for f, src in files.items():
            i = zipfile.ZipInfo(folder + '/' + f, (1980, 1, 1, 0, 0, 0))
            i.create_system, i.external_attr = 3, 0o644 << 16
            i.file_size = os.path.getsize(src)
            with open(src, 'rb') as r, z.open(i, 'w') as w:
                shutil.copyfileobj(r, w, 1 << 24)
    with open(dst, 'rb') as f:
        print(os.path.basename(dst), 'SHA-256', hashlib.file_digest(f, 'sha256').hexdigest(), os.path.getsize(dst), 'バイト')


def score(data: str, raw: str, out: str, ctc: bool = False):
    got = {x[0]: x for x in (line.rstrip('\n').split('\t') for line in open(raw, encoding='utf-8'))}
    if ctc:
        got = {k: [k, x[3], x[2], '', '0'] for k, x in got.items()}
    res = []
    for r in json.load(open(data + '/list.json', encoding='utf-8')):
        xs = [got[f] for f in r['files']]
        hyp = textnorm.normalize(' '.join(x[1] for x in xs))
        d, n = textnorm.cer_counts(r['ref'], hyp)
        da, na = textnorm.cer_counts(ne_numbers.shown(r['ref']), ne_numbers.shown(hyp))
        hits = [h for _, h in textnorm.term_hits_v2(r['ref'], hyp)] if r['set'] == 'care' else []
        res.append({'id': r['id'], 'set': r['set'], 'side': r.get('side', ''), 'dur': r['dur'], 'd': d, 'n': n, 'da': da, 'na': na, 'chars': len(hyp),
                    'terms': [sum(hits), len(hits)], 'exact': int(hyp == r['ref']), 'hit': 0, 'lp': min(float(x[4]) for x in xs),
                    'ms': [sum(int(x[2].split(',')[i]) for x in xs) for i in range(3)] + [0]})
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def compare(new: list[dict], old: list[dict]) -> bool:
    """同じ音どうしで比べる。(新しい方, 今の Whisper) の組だけを使う。"""
    a, b = ({(r['set'], r['id'], r['side']): r for r in rs} for rs in (new, old))
    both, lost = [(a[k], b[k]) for k in sorted(a.keys() & b.keys())], len(b.keys() - a.keys())
    pick = lambda s, side=None: [(x, y) for x, y in both if x['set'] == s and side in (None, x['side'])]  # noqa: E731
    rng, ok = np.random.default_rng(0), {}
    fl = pick('fleurs')
    v = np.array([[x['da'], y['da'], y['na']] for x, y in fl], float)
    s = v[rng.integers(0, len(v), (5000, len(v)))].sum(1)
    lo, hi = np.percentile(100 * (s[:, 0] - s[:, 1]) / s[:, 2], [2.5, 97.5])
    n0, o0 = 100 * v[:, 0].sum() / v[:, 2].sum(), 100 * v[:, 1].sum() / v[:, 2].sum()
    ok['1 文字の誤り'] = n0 <= 0.8 * o0 and hi < 0
    print(f'1 文字の誤り: {n0:.2f}% / 今の Whisper {o0:.2f}%（{100 * (n0 / o0 - 1):+.0f}%、差の 95% の幅 {lo:+.2f}〜{hi:+.2f} 点、{len(fl)} 本）')
    care, short = pick('care', 'confirm'), pick('short', 'confirm')
    if care and short:
        t = [sum(r[i]['terms'][0] for r in care) for i in (0, 1)]
        e = [sum(r[i]['exact'] for r in short) for i in (0, 1)]
        ok['2 介護の用語と短い言葉'] = t[0] >= t[1] and e[0] >= e[1]
        print(f'2 介護の用語 {t[0]} / {t[1]}（{sum(x["terms"][1] for x, _ in care)} 語中）、短い言葉をそのまま {e[0]} / {e[1]}（{len(short)} 本中）')
    for name, rs in (('3 無音', pick('silence')), ('3 本物の環境音', pick('noise', 'confirm'))):
        if rs:
            w = [sum(r[i]['chars'] > 0 for r in rs) for i in (0, 1)]
            ok[name] = w[0] <= w[1] and w[0] <= 0.05 * len(rs)
            print(f'{name}に何か書いた: {w[0]} / {w[1]}（{len(rs)} 本中）')
    ten = [(sum(x['ms']), sum(y['ms'])) for x, y in fl if 9 <= x['dur'] < 11]
    m = [statistics.median(t[i] for t in ten) for i in (0, 1)]
    ok['4 速さ'] = m[0] <= m[1]
    print(f'4 10 秒の声の時間: {m[0]:.0f} ms / {m[1]:.0f} ms')
    for k, g in ok.items():
        print('✅' if g else '❌', k)
    missing = [k for k, rs in (('2（介護の用語と短い言葉）', care and short), ('3（本物の環境音）', pick('noise', 'confirm'))) if not rs]
    if missing:
        print('まだ測っていない線:', '、'.join(missing))
    if lost:  # 測る機械が 1 台止まったときなど。残った音だけで決めない
        print(f'❌ Whisper で測った音のうち {lost} 本が、新しいモデルの結果にありません（この比較では決めない）')
    return all(ok.values()) and not missing and not lost


def cut_line(rs: list[dict], lose: float = 0.005):
    """自信の低い文を捨てる線（アプリが日本語の Parakeet に使っている MIN_SCORE と同じ種類の値）を、探す側の音で決め、確かめる側の音で効き目を見る。
    lose = 捨ててよい声の割合。無音と FLEURS には側が無いので、番号が偶数の音を探す側にする。"""
    side = lambda r: r['side'] or ('explore' if int(r['id'][-1]) % 2 == 0 else 'confirm')  # noqa: E731
    voice, quiet = ([r for r in rs if r['chars'] and (r['set'] in ('silence', 'noise')) == q] for q in (False, True))
    lp = np.sort([r['lp'] for r in voice if side(r) == 'explore'])
    if not len(lp) or not quiet:
        return
    s = float(lp[int(lose * len(lp))])
    n = lambda xs: (sum(r['lp'] < s for r in xs), len(xs))  # noqa: E731
    print(f'\n== 自信の低い文を捨てる線 {s:.2f}（探す側の声の {100 * lose:.1f}% を失う値）を、確かめる側で見る ==')
    for name in ('silence', 'noise', 'fleurs', 'care', 'short'):
        a, b = n([r for r in (quiet if name in ('silence', 'noise') else voice) if r['set'] == name and side(r) == 'confirm'])
        if b:
            print(f'{name}: 書いた {b} 本のうち {a} 本を捨てる')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('fetch'); p.add_argument('--out', required=True); p.add_argument('--work', required=True)
    p = sub.add_parser('mix'); p.add_argument('a'); p.add_argument('b'); p.add_argument('x', type=float); p.add_argument('--out', required=True)
    for x in ('seal', 'open'):
        p = sub.add_parser(x); p.add_argument('src'); p.add_argument('dst')
    p = sub.add_parser('zip'); p.add_argument('model'); p.add_argument('dst'); p.add_argument('--folder', default='Parakeet_ne'); p.add_argument('--licence', default='LICENSE.txt')
    p = sub.add_parser('run')
    for x in ('--data', '--bin', '--model', '--out'):
        p.add_argument(x, required=True)
    p = sub.add_parser('score')
    for x in ('--data', '--raw', '--out'):
        p.add_argument(x, required=True)
    p.add_argument('--ctc', action='store_true')
    p = sub.add_parser('report'); p.add_argument('files', nargs='+'); p.add_argument('--whisper', required=True); p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'fetch':
        fetch(a.out, a.work)
    elif a.cmd == 'mix':
        os.makedirs(a.out, exist_ok=True)
        mixed(a.a, a.b, a.x, a.out)
    elif a.cmd in ('seal', 'open'):
        (seal if a.cmd == 'seal' else unseal)(a.src, a.dst)
    elif a.cmd == 'zip':
        pack(a.model, a.dst, a.folder, a.licence)
    elif a.cmd == 'run':
        sys.exit(subprocess.run([a.bin, a.model, a.data + '/list.txt', a.out]).returncode)
    elif a.cmd == 'score':
        score(a.data, a.raw, a.out, a.ctc)
    else:
        whisper_app.report(a.files, a.out)
        rs = [r for f in a.files for r in json.load(open(f))]
        if any(r.get('lp') for r in rs):
            cut_line(rs)
        print('\n== 今の Whisper と、同じ音で比べる（左が新しいモデル）==')
        print('置き換えの線:', 'すべて満たす' if compare(json.load(open(a.out)), json.load(open(a.whisper))) else 'まだ満たさない')


if __name__ == '__main__':
    main()
