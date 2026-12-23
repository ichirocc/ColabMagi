"""短い声を、公開したネパール語のモデルにどう渡すと、いちばん正しく書けるかを比べる（学習はしない。モデルのファイルも変えない）。

1〜2 秒の短い言葉は、半分ほどしか正しく書けず、8% は何も書かれない（asr/ne_errors.py）。アプリの渡し方だけで減らせる分があるかを見る。
  足す無音         アプリは後ろに 0.5 秒の 0 を足し、声の大きさをそろえる計算にもその 0 を入れる（設定 parakeetValidLength がオフのとき）。ほかの足し方と比べる
  何も書かないとき  空きの点数を下げて書き直す／もう 1 つの出力（CTC）の文を使う

  python -m asr.whisper_app prep --shard 0/8 --out d --rl 場所        試験の音（asr/parakeet_app.py と同じもの）
  python -m asr.ne_input run --data d --out i0.json
  python -m asr.ne_input report i*.json

決め方（結果を見る前に決めた）
  1 渡し方は、探索側の短い言葉（そのままの音と、アプリの切り出しに近い部屋の音つき）で「読みが合う」割合がいちばん高いものを、1 つずつ選ぶ。
    ただし介護の文と読み上げの誤りが今より増えず、声の無い音と日本語の声に何か書く割合が、今より 1 ポイントを超えて増えないこと。
    確認側では、選んだものだけを今と対で比べ、差の 95% の幅がすべて 0 より上なら採る
  2 書き直しは、探索側で「正しく増えた数」が「間違って増えた数」を上回り、声の無い音と日本語の声に何か書く割合が 1 ポイントを超えて増えないものだけを採る
記録に出すのは数だけ。確認側は発話ごとには見ない。
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np

from asr import textnorm
from asr.ne_errors import KINDS, kind

SR = 16000
HOW = {  # 名前: (前に足す秒, 後ろに足す秒, 声の大きさをそろえる計算に入れるか, 足すのは 0 でなく小さな雑音か)
    '今のアプリ': (0, .5, True, False), '計算に入れない': (0, .5, False, False), '足さない': (0, 0, True, False), '後ろ 1 秒': (0, 1, True, False),
    '前後 0.5 秒': (.5, .5, True, False), '前 1 秒と後ろ 0.5 秒': (1, .5, True, False), '後ろ 0.5 秒の雑音': (0, .5, True, True),
    '前後 0.5 秒の雑音': (.5, .5, True, True), '前 1 秒と後ろ 0.5 秒の雑音': (1, .5, True, True)}
LESS = (1, 2, 3, 4)
VOICE = {'short': '短い言葉', 'short_room': '短い言葉、前後に部屋の音', 'care': '介護の文', 'care_room': '介護の文、前後に部屋の音', 'fleurs': '読み上げ（本物の声）'}
NONE = {'silence': '無音・作った雑音', 'noise': '本物の環境音', 'foreign': '日本語の声'}


def quiet(n: int, x: np.ndarray, below: float, seed: int) -> np.ndarray:
    """部屋の音のような雑音（低い音ほど大きい）を n 点。大きさは x より below dB 下。"""
    f = np.fft.rfft(np.random.default_rng(seed).standard_normal(n)) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / SR), 50))
    y = np.fft.irfft(f, n)
    return (y * 10 ** (-below / 20) * np.sqrt(np.mean(x ** 2) / np.mean(y ** 2))).astype(np.float32)


def room(x: np.ndarray, seed: int) -> np.ndarray:
    """アプリの切り出しに近い形: 声の前に 1 秒、後ろに 0.7 秒の間があり、全体に、声より 25 dB 小さい部屋の音がある。"""
    y = quiet(len(x) + int(1.7 * SR), x, 25, seed)
    y[SR:SR + len(x)] += x
    return y


def given(x: np.ndarray, how: tuple) -> tuple[np.ndarray, tuple | None]:
    """モデルに渡す音と、大きさをそろえる計算に使う範囲（None = 全部）。"""
    a, b, count, noisy = how
    lead, n = int(a * SR), len(x) + int((a + b) * SR)
    y = quiet(n, x, 35, 0) if noisy and np.any(x) else np.zeros(n, np.float32)
    y[lead:lead + len(x)] = x
    return y, None if count else (lead, lead + len(x))


def run(data: str, out: str):
    from asr.ja_compare import NE_MODEL, Parakeet
    m, res = Parakeet('ne_model', NE_MODEL), []
    blank = m.c['blank']

    def heard(ref, ids):
        t = textnorm.normalize(m.text(ids))
        return [KINDS.index(kind(ref, t)) if ref else 0 if t else 5, textnorm.cer_counts(ref, t)[0] if ref else 0]

    for r in json.load(open(data + '/list.json', encoding='utf-8')):
        if len(r['files']) > 1 or r['set'] == 'fleurs' and zlib.crc32(r['id'].encode()) % 3:
            continue
        x, ref = np.fromfile(r['files'][0], '<f4'), r['ref'] or ''
        for s, y in ((r['set'], x), *([(r['set'] + '_room', room(x, zlib.crc32(r['id'].encode())))] if r['set'] in ('short', 'care') else [])):
            row = {'set': s, 'side': r.get('side', ''), 'id': r['id'], 'dur': r['dur'], 'n': len(ref), 'how': {}}
            for name, how in HOW.items():
                e = m.encode(m.mel(*given(y, how)))
                ids = [i for i, _ in m.decode(e)]
                v = row['how'][name] = {'got': [*heard(ref, ids), round(m.score, 3)]}
                if not ids:
                    for less in LESS:
                        ids = [i for i, _ in m.decode(e, less)]
                        v[str(less)] = [*heard(ref, ids), round(m.score, 3)]
                    lp = m.ctc(e[0].T)
                    k = lp.argmax(1)
                    at = [j for j in range(len(k)) if k[j] != blank and (not j or k[j] != k[j - 1])]
                    v['ctc'] = [*heard(ref, [int(k[j]) for j in at]), round(float(lp[at, k[at]].mean()), 3) if at else 0]
            res.append(row)
    json.dump(res, open(out, 'w'))
    print(len(res), '本')


def report(files: list[str]):
    rows = [r for f in files for r in json.load(open(f))]
    mean = lambda v: 100 * float(np.mean(v)) if len(v) else 0.0  # noqa: E731
    of = lambda s, side: [r for r in rows if r['set'] == s and r['side'] in (side, '')]  # noqa: E731
    now, best = next(iter(HOW)), {}
    for side, name in (('explore', '探索側'), ('confirm', '確認側')):
        print(f'\n######## {name}（読み上げと無音は分けていないので、どちらも同じ） ########')
        t = {}
        for s, what in VOICE.items():
            v = of(s, side)
            print(f'{what}（{len(v)} 本）: 読みが合う / 2 字までの違い / 何も書かない / 文字の誤り')
            for h in HOW:
                g = [r['how'][h]['got'] for r in v]
                t[h, s] = mean([x[0] <= 2 for x in g]), 100 * sum(x[1] for x in g) / max(1, sum(r['n'] for r in v))
                print(f'  {h}: {t[h, s][0]:.1f} / {mean([x[0] <= 3 for x in g]):.1f} / {mean([x[0] == 5 for x in g]):.1f} / {t[h, s][1]:.2f}%')
        for s, what in NONE.items():
            v = of(s, side)
            t.update({(h, s): (0, mean([r['how'][h]['got'][0] == 0 for r in v])) for h in HOW})
            print(f'{what}（{len(v)} 本）に何か書いた: ' + ' | '.join(f'{h} {t[h, s][1]:.1f}%' for h in HOW))
        if not best:
            ok = [h for h in HOW if all(t[h, s][1] <= t[now, s][1] + (1 if s in NONE else 0) for s in (*NONE, 'care', 'care_room', 'fleurs'))]
            best = {s: max(ok, key=lambda h: t[h, s][0]) for s in ('short', 'short_room')}  # noqa: B023
            print('探索側で選んだ渡し方（条件を満たすもの: ' + ' | '.join(ok) + '）:', {VOICE[s]: h for s, h in best.items()})
        for h in dict.fromkeys((now, *best.values())):
            print(f'-- {h}: 何も書かなかったときの書き直し（点数の下限ごと）。短い言葉・同じく部屋の音つき・介護の文・同じく部屋の音つきで 正しく増えた／間違って増えた 本数、書く割合の増え方（無音・環境音・日本語の声）')
            for key in (*map(str, LESS), 'ctc'):
                for low in (-9, -1, -.5):
                    new = lambda s: [x[key] for x in (r['how'][h] for r in of(s, side)) if key in x and x[key][0] < 5 and x[key][2] >= low]  # noqa: E731, B023
                    a = [new(s) for s in list(VOICE)[:4]]
                    print(f"  {'CTC の文' if key == 'ctc' else '空き -' + key}、{low} 以上: " + ' '.join(f'{sum(x[0] <= 2 for x in g)}／{sum(x[0] > 2 for x in g)}' for g in a) + ' | '
                          + ' '.join(f'+{100 * len(new(s)) / max(1, len(of(s, side))):.1f}' for s in NONE))
    print(f'\n######## 「{now}」と対で比べた差（読みが合う割合、95% の幅） ########')
    rng = np.random.default_rng(0)
    for side in ('explore', 'confirm'):
        for s, what in VOICE.items():
            for h in list(HOW)[1:]:
                d = np.array([(r['how'][h]['got'][0] <= 2) - (r['how'][now]['got'][0] <= 2) for r in of(s, side)], float)
                q = 100 * d[rng.integers(0, len(d), (4000, len(d)))].mean(1) if len(d) else [0]
                print(f'  {side} {what} {h}: {mean(d):+.1f}（{np.percentile(q, 2.5):+.1f}〜{np.percentile(q, 97.5):+.1f}）')
    for s in ('short', 'short_room'):
        print(f'\n長さごと（{VOICE[s]}、両側、読みが合う割合）')
        for lo, hi in ((0, 1), (1, 1.5), (1.5, 2), (2, 9)):
            v = [r for r in rows if r['set'] == s and lo <= r['dur'] < hi]
            print(f'  {lo}〜{hi} 秒（{len(v)} 本）: ' + ' | '.join(f"{h} {mean([r['how'][h]['got'][0] <= 2 for r in v]):.0f}%" for h in HOW))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run'); p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    run(a.data, a.out) if a.cmd == 'run' else report(a.files)


if __name__ == '__main__':
    main()
