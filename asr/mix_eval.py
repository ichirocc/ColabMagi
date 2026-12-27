"""学習前の重みと学習した重みを混ぜたモデルを、無料の CPU の機械で測る（学習はしない）。

  python -m asr.mix_eval data D R C                      # 評価に要る音だけを取り込む
  python -m asr.mix_eval run --a before_s3a --b model --x 0.8 --less "0 1 2 3" --data D --rl R --say C/count --real ev --out x3.json
  python -m asr.mix_eval report x1.json x2.json x3.json …      # 1 つ目 = いまアプリに入っているモデル、2 つ目 = 学習なしで直した候補、3 つ目から = 選ぶもの
  python asr/mix_eval.py blend A.ckpt B.ckpt --x 0.7 --out 出発点.ckpt      # 混ぜた重みを、学習の出発点に使える形で書く（kaggle_asr.START_MIX）

学び直したモデルは、学習に使った音に強くなるかわりに、ほかの音に少し弱くなることがある（12-23 の 3a では、FLEURS dev の誤りが 8.1% → 7.2% と下がったあと、
学習を続けるほど 7.5% まで戻った）。学習前 + x ×（学習後 − 学習前）と混ぜると、両方の良い所が残ることが多い（WiSE-FT, Wortsman ほか 2022）。

a と b は、保管場所の adopted/ にある重みの名前（before_s3a = 3a の前 = 学習前、model = いま採用中、trained_s3n = 数と会話の学び直しで判定に落ちたもの）。
less は、何も書かない（blank）の点数から引く数。採用したモデルは、雑音や日本語の声に何も書かないように学習したせいで、本物のふだんの会話でも、はっきりした声の
5 本に 1 本に何も書かなかった（12-23 の asr/ne_real.py。学習前のモデルは 40 本に 1 本）。割合を混ぜることと、この数を引くことは、どちらも学習なしで試せる。
本物の声（asr/ne_real.py の読み上げ・会話・数）と、数の言い方（asr/num_data.py の評価用。学習に使わない文と声）も、同じ機械で一緒に測る。

選び方は、測る前に次のとおり決めた（pick）。
  1 回目（12-23、学習なし）: いまのモデルと比べて、用語・短い言葉・本物の声の数の正答が 1 点より多く落ちず、無音・環境音に書いた割合が 1 点より多く増えず、FLEURS dev の
    誤りが増えず、日本語の声に書いた割合が 10% 以下のものの中で、会話の語の誤りがいちばん少ないもの → x 0.9、less 2。これが 2 つ目の「学習なしで直した候補」。
  2 回目（学び直したモデル）: 同じ条件（FLEURS dev は 0.3 点まで許す）を満たすものの中で、会話の語の誤りと、数の言い方の誤りの合計がいちばん少ないもの。
    そのうえで「確かめる側」で、学習なしの候補と比べて、会話か数の言い方のどちらかが確かに良くなり（差の 95% の幅がすべて良い側）、もう片方が確かに悪くはなって
    いないときだけ使う。そうでなければ、学習なしの候補のまま。→ 学び直した重みのまま（x 1.0）、less 1 = 第 2 版。
  3 回目（12-26 から。話し声の正解文を良くした s3v・s3w・s3x）: いまのモデルも、学習なしの候補の所も、第 2 版にする。条件は 2 回目と同じ。合計には、
    うしろで人が話している中の読み上げ（behind。会話の録音の 4 人の声を、読み上げの声より 5 dB 小さく重ねたもの）の語の誤りを、半分の重みで足す。
    「確かに良くなった」「確かに悪くはなっていない」も、会話・数の言い方・behind の 3 つで見る。
  4 回目（12-26 夜。第 2 版と s3x の間も混ぜる）: 3 回目では、会話が良くなるのに、用語が 1 点より多く落ちて使えなかった。用語の問題が 258 語しかなく、数語の
    違いで決まっていたので、介護の文は、混ぜ方を選ぶのにまだ使っていない「確かめる側」も足して数える。選んだものは、確かめる側だけで見ても、用語が 1 点より多く落ちて
    いないこと。ほかの条件は 3 回目と同じ。
  5 回目（12-27 朝。介護の文を倍にした s3y）: 決まりは 4 回目と同じ。
  6 回目（12-27。会話の正解文の、二重に書かれた語尾を直したあと。ne_real.clean）: これまでの候補を、直した物差しで測り直す。決まりは 4 回目と同じ。
    聞き取った文も受け取り、落ちた用語を 1 つずつ見る。
    → 第 2 版のまま。落ちた用語は、つづりの違いではなく、本当の聞き間違いだった（बेड → बेट、हात → हाट、प्याड → प्याट など、似た音の 1 字違い）。
  7 回目（12-27。公開のモデル kriti を混ぜる）: 正解文をモデルが書いた会話では、これ以上良くならないので、人の書き起こしで学んだ同じ形のモデル（asr/kriti.py）と
    混ぜる。決まりは 4 回目と同じで、そのうえ、一度も使っていない電話の会話（NepTel、CC BY 4.0、人が直した正解文）で確かに悪くなったものは使わない。
    → 第 2 版のまま。s3y に kriti を 0.3 混ぜると、会話 −1.1 点・うしろで人が話している中 −1.0 点・電話の会話 −4.3 点と、どれも確かに良くなるが、
      介護の用語が 93.6% → 91.1% に落ちる。
  8 回目（s3z = s3y と kriti を半分ずつ混ぜたものから、介護の文を学び直したもの。学ぶ前に決めた）: 決まりは 7 回目と同じ。
  9 回目（12-27 夜。公開のモデル ailab の、声を読む側だけを、第 2 版と s3y に混ぜる。測る前に決めた）: 決まりは 7 回目と同じ。
    → 第 2 版のまま。s3y に 0.15 混ぜたものは、用語・会話・電話・うしろで人が話している中がどれも少し良いが、「確かに良くなった」と言えるだけの差が無い（実行 52092811127）。
  10 回目（s3h = s3y に ailab を 0.3 混ぜたものから、人が書き起こした講義と国会の声も足して学び直したもの。学ぶ前に決めた）: 決まりは 7 回目と同じ。
    混ぜる相手は、第 2 版・s3y・ailab。同じ録音で 10 回選んでいるので、合格しても、差は少し割り引いて見る。不合格なら、同じ材料ではくり返さない。
    台本の文（script_data.py の学習に使わない文と声）も測るが、合否には使わない（機械の声で、訳を母語話者が確かめていない）。
    その前の小さな試し（s3t）は、合否ではなく向きを見る。混ぜたものの中に、第 2 版と比べて「会話 − 数の言い方 + behind ÷ 2」が良く、用語が 1 点より多く落ちず、
    台本の文の誤りも増えないものがあれば、全部のデータで学ぶ（s3h）。無ければ、全部では学ばず、原因を調べる。
  日本語の声を 10% まで許すのは、アプリでこのモデルが日本語の声を聞くのは、日本語のモデルの点数が低い 0〜5% の区間だけだから（最後は asr/lang_app.py で確かめる）。
x と less は「探す側」の音だけで選ぶ。記録に出すのは数字だけ（文は出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import ne_count, textnorm  # noqa: E402
from asr.ne_numbers import comparable  # noqa: E402

SETS = ['eval_explore', 'eval_care2', 'eval_short', 'eval_silence', 'eval_noise', 'eval_foreign']
SAY = 'eval_count'                          # 数の言い方（合成の声）
REAL = ['read', 'talk', 'number']           # asr/ne_real.py の本物の声
SCRIPT = 'eval_script'                      # 持ち主の台本を訳した文（合成の声）。選ぶときには使わない
PHONE = 'phone'                             # 本物の電話の会話（NepTel）。選ぶときには使わず、確かめるだけ
BEHIND, BEHIND_DB = 'behind', 5             # 読み上げの声のうしろで、会話の録音の 4 人が話しているもの


def mix(a: dict, b: dict, x: float) -> dict:
    """a + x (b − a)。どちらかにしか無い重みがあれば止める。"""
    if a.keys() != b.keys():
        raise ValueError(f'重みの名前が合いません: {sorted(a.keys() ^ b.keys())[:5]}')
    return {k: (a[k].float() + x * (b[k].float() - a[k].float())).to(b[k].dtype) if b[k].is_floating_point() else b[k] for k in b}


def whole(got: list[dict], base: dict) -> tuple[dict, dict]:
    """2 つの保存の重み。保存に無い所（学習していない入口の層など）は、元のモデル（base）から。声を読む側だけの保存（kriti.fetch_ailab）では、相手の重みのまま。"""
    from asr import asr_model as am
    a = {**base, **am.ckpt_weights(got[0])}
    return a, {**(a if got[1].get('only_part') else base), **am.ckpt_weights(got[1])}


def blend(a: str, b: str, x: float, out: str, base: str = '') -> None:
    """2 つの保存を混ぜた重みを、学習の出発点に使える形で書く。base = 元のモデル（.nemo）: 片方の保存に無い所（学習していない入口の層）は、ここから取る。"""
    import torch
    ka, kb = (torch.load(f, map_location='cpu', weights_only=False) for f in (a, b))
    start = {}
    if base:
        import nemo.collections.asr as nemo_asr
        start = nemo_asr.models.ASRModel.restore_from(base, map_location='cpu').state_dict()
    wa, wb = whole([ka, kb], start)
    torch.save({'state_dict': mix(wa, wb, x), 'asr_meta': kb.get('asr_meta', {}), 'global_step': 0}, out)
    print(f'{os.path.basename(a)} → {os.path.basename(b)} の割合 {x} で混ぜた重みを出発点にします', flush=True)


def entries(data: str, rl: str, say: str = '') -> dict:
    """{セット: 探す側の目録}。数の言い方と介護の文は、確かめる側も。"""
    from asr import asr_model as am
    out = {}
    for name in SETS:
        es = am.read_manifest(f'{data}/manifests/{name}.jsonl') or am.read_manifest(f'{rl}/manifests/{name}.jsonl', root=f'{rl}/shards')
        out[name] = es[::2] if name == 'eval_silence' else es if name == 'eval_care2' else [e for e in es if e.get('side', 'explore') == 'explore']  # 無音は側が無いので偶数番
        if not out[name]:
            raise SystemExit(f'{name} の目録がありません')
    if say:
        out[SAY] = am.read_manifest(f'{say}/manifests/{SAY}.jsonl', root=f'{say}/shards')
        learn = os.path.dirname(say) + '/learn'     # 台本の文は、学習に添えるデータと一緒にできる
        out[SCRIPT] = am.read_manifest(f'{learn}/manifests/{SCRIPT}.jsonl', root=f'{learn}/shards')
    return out


def fetch_data(data: str, rl: str, count: str) -> None:
    """目録を取り、そこに載っている音の塊だけを取る（学習用も含めた全部は 12GB ある）。"""
    from asr import kaggle_asr as ka
    learn = f'{count}/learn'
    where = {data: ka.DATA_SLUG, rl: ka.RL_SLUG, count: ka.EXTRA_SLUG, learn: ka.LEARN_SLUG}

    def get(dst: str, pattern: str) -> None:
        rc, out = ka._kaggle('kernels', 'output', f'{ka._user()}/{where[dst]}', '-p', dst, '--page-size', '200', '--file-pattern', pattern, tries=2)
        if rc:
            raise SystemExit(f'{where[dst]} を取れません: {out[-300:]}')
    for d in (data, rl):
        for s in ('shards', 'manifests', 'tokenizer'):
            os.makedirs(f'{d}/{s}', exist_ok=True)
        get(d, r'^(?!.*\.bin$)')
    for s in ('shards', 'manifests'):
        os.makedirs(f'{count}/count/{s}', exist_ok=True)
    get(count, rf'count/manifests/{SAY}\.jsonl$')
    os.makedirs(f'{learn}/shards', exist_ok=True)
    os.makedirs(f'{learn}/manifests', exist_ok=True)
    get(learn, rf'manifests/{SCRIPT}\.jsonl$')
    need = {data: set(), rl: set(), count: set(), learn: set()}
    for name, es in entries(data, rl, count + '/count').items():
        for e in es:
            need[count if name == SAY else learn if name == SCRIPT else rl if str(e.get('root', '')).startswith(rl) else data].add(('count/' if name == SAY else '') + 'shards/' + e['shard'])
    for d, names in need.items():
        get(d, '(' + '|'.join(re.escape(n) for n in sorted(names)) + ')$')
        lost = [n for n in names if not os.path.exists(f'{d}/{n}')]
        print(where[d], len(names), '個の塊を取りました', f'足りないもの {lost}' if lost else '', flush=True)
        if lost:
            raise SystemExit(1)


def fetch_weights(names: list[str], work: str) -> dict:
    """保管場所から、要る重みだけを取り出す。{名前: ファイル}"""
    from asr import kaggle_asr as ka
    if 'kriti' in names:                         # 公開のモデル（asr/kriti.py）
        from asr import kriti
        kriti.fetch(f'{work}/kriti.ckpt')
    if 'ailab' in names:                         # 公開のモデルの、声を読む側だけ
        from asr import kriti
        kriti.fetch_ailab(f'{work}/ailab.ckpt')
    for n in names:                              # Colab で並べて学んだ 1 本（try_<名前>）は、それぞれの置き場から
        if n.startswith('try_'):
            rc, out = ka._kaggle('datasets', 'download', f"{ka._user()}/magi-asr-try-{n[4:]}", '-f', 'best.ckpt', '-p', f'{work}/{n}', '-o', '-q')
            if rc:
                raise SystemExit(f'{n} を取れません: {out[-300:]}')
            got = f'{work}/{n}/best.ckpt'
            if not os.path.exists(got):          # 大きなファイルは zip で届くことがある
                import zipfile
                with zipfile.ZipFile(got + '.zip') as z:
                    z.extract('best.ckpt', f'{work}/{n}')
                os.remove(got + '.zip')
            os.replace(got, f'{work}/{n}.ckpt')
    want = {n: 'adopted/model.ckpt' if n == 'model' else f'adopted/model_{n}.ckpt' for n in names if n not in ('kriti', 'ailab') and not n.startswith('try_')}
    with tarfile.open(ka.fetch_store(work + '/store')) as t:
        have = {os.path.normpath(m.name): m for m in t}
        for n, p in want.items():
            with t.extractfile(have[p]) as r, open(f'{work}/{n}.ckpt', 'wb') as w:
                while buf := r.read(1 << 24):
                    w.write(buf)
    return {n: f'{work}/{n}.ckpt' for n in names}


def hear(recog, arrays: list, tag: str) -> list[list[str]]:
    """less の数ごとの、文の一覧。"""
    t, out = time.time(), None
    for s in range(0, len(arrays), 256):
        got = recog(arrays[s:s + 256])
        out = got if out is None else [a + b for a, b in zip(out, got)]
    print(tag, len(arrays), '本', f'{time.time() - t:.0f} 秒', flush=True)
    return [[textnorm.normalize(h) for h in hs] for hs in out]


def measure(recog, data: str, rl: str, say: str, limit: int = 0, texts: list | None = None) -> list[list[dict]]:
    """less の数ごとに、1 本ごとの数字。texts には、介護の文を（公開の場所には、暗号にしてから出す）。"""
    from asr import asr_model as am
    rows = []
    for name, ents in entries(data, rl, say).items():
        if limit:
            ents = ents[::max(1, len(ents) // limit)][:limit]
        audio = am.ShardAudio(ents, f'{data}/shards', None, train=False)
        for q, hyps in enumerate(hear(recog, [audio.audio(i) for i in range(len(ents))], name)):
            if q == len(rows):
                rows.append([])
            for i, (e, h) in enumerate(zip(ents, hyps)):
                want, got = comparable(e['text']), comparable(h)
                d, n = textnorm.cer_counts(want, got)
                if texts is not None and name == 'eval_care2':
                    texts.append({'set': name, 'i': i, 'q': q, 'ref': e['text'], 'hyp': h, 'side': e['side']})
                hits = [y for _, y in textnorm.term_hits_v2(e['text'], h)] if name == 'eval_care2' else []
                same = ne_count.numbers(h) == ne_count.numbers(e['text']) if name == SAY else got == want
                rows[q].append({'set': name, 'i': i, 'd': d, 'n': n, 'wrote': int(bool(h)), 'exact': int(same), 'terms': [sum(hits), len(hits)],
                                **({'side': e['side']} if name in (SAY, 'eval_care2') else {})})
    return rows


def people_behind(x: np.ndarray, voices: list[np.ndarray], seed: int) -> np.ndarray:
    """x のうしろに、voices から選んだ 4 人の声を、x より BEHIND_DB 小さく重ねる。"""
    from asr.augment import mix_at_snr
    rng, y = np.random.default_rng(seed), np.zeros(len(x), np.float32)
    for k in rng.choice(len(voices), 4, replace=False):
        z = voices[k]
        y += np.resize(np.roll(z, rng.integers(len(z))), len(x)) / np.sqrt(np.mean(z ** 2) + 1e-12)
    y = mix_at_snr(x, y, BEHIND_DB)
    return y / max(1, np.abs(y).max())


def measure_real(recog, ev: str, limit: int = 0, texts: list | None = None) -> list[list[dict]]:
    """本物の声。d と n は語で数える。探す側と確かめる側は、会話は録音で、数は話す人で、読み上げは 1 本おきに分ける。"""
    from asr import ne_real as nr
    from asr.ne_input import SR, room
    every, rows = list(enumerate(json.load(open(ev + '/list.json', encoding='utf-8')))), []
    sound = lambda r: np.fromfile(f"{ev}/{r['file']}", '<i2').astype(np.float32) / 32768  # noqa: E731
    for kind in REAL + [PHONE, BEHIND]:
        rs = [(i, r) for i, r in every if r['kind'] == ('read' if kind == BEHIND else kind) and r['dur'] < 27][::3 if kind == BEHIND else 1][:limit or None]
        voices = [sound(r) for _, r in every if r['kind'] == 'talk' and r['dur'] > 4] if kind == BEHIND else []
        xs = [people_behind(sound(r), voices, i) if voices else room(sound(r), i) for i, r in rs]
        xs = [np.concatenate([x, np.zeros(SR // 2, np.float32)]) for x in xs]
        parts = sorted({r['rec'] for _, r in rs}) if kind == 'talk' else []
        for q, hyps in enumerate(hear(recog, xs, kind)):
            if q == len(rows):
                rows.append([])
            for (i, r), h in zip(rs, hyps):
                a, b = nr.form(r['ref']).split(), nr.form(h).split()
                if texts is not None:
                    texts.append({'set': kind, 'i': i, 'q': q, 'ref': r['ref'], 'hyp': h})
                half = parts.index(r['rec']) if kind == 'talk' else r['who'] if kind == 'number' else i
                rows[q].append({'set': kind, 'i': i, 'd': nr.distance(a, b), 'n': len(a), 'wrote': int(bool(h)), 'exact': int(nr.said(h) == nr.said(r['ref'])),
                                'terms': [0, 0], 'side': 'confirm' if kind == PHONE else ('explore', 'confirm')[half % 2]})
    return rows


def table(rows: list[dict], side: str = 'explore') -> dict:
    """side は本物の声と数の言い方に効く（ほかは、もともと探す側だけを測る）。介護の文は、explore なら両方の側の合計、confirm なら確かめる側だけ。"""
    by = {s: [r for r in rows if r['set'] == s and r.get('side', side) == side] for s in SETS + REAL + [PHONE, BEHIND, SAY, SCRIPT]}
    care = by['eval_care2'] = [r for r in rows if r['set'] == 'eval_care2' and (side == 'explore' or r.get('side', side) == side)]

    def rate(name: str, k: str) -> float:
        return 100 * sum(r[k] for r in by[name]) / max(1, len(by[name]))

    def wrong(name: str) -> float:
        return 100 * sum(r['d'] for r in by[name]) / max(1, sum(r['n'] for r in by[name]))
    return {'dev': wrong('eval_explore'), 'care': wrong('eval_care2'), 'terms': 100 * sum(r['terms'][0] for r in care) / max(1, sum(r['terms'][1] for r in care)),
            'short': rate('eval_short', 'exact'), 'silence': rate('eval_silence', 'wrote'), 'noise': rate('eval_noise', 'wrote'),
            'foreign': rate('eval_foreign', 'wrote'), 'read': wrong('read'), 'talk': wrong('talk'), 'lost': 100 - rate('talk', 'wrote'), 'number': rate('number', 'exact'), 'say': rate(SAY, 'exact'),
            BEHIND: wrong(BEHIND), PHONE: wrong(PHONE), SCRIPT: wrong(SCRIPT)}


def diff(rows: list[dict], ref: list[dict], name: str = 'eval_explore', side: str = 'explore') -> tuple[float, float, float]:
    """同じ音どうしの差（点）と 95% の幅。数の言い方は正答の差（上がるほど良い）、ほかは誤りの差（下がるほど良い）。"""
    a, b = ([r for r in rs if r['set'] == name and r.get('side', side) == side] for rs in (rows, ref))
    if [(r['i'], r['n']) for r in a] != [(r['i'], r['n']) for r in b]:
        raise ValueError('比べる音が揃っていません')
    v = np.array([[x['exact'] - y['exact'], 1] if name == SAY else [x['d'] - y['d'], x['n']] for x, y in zip(a, b)], float)
    s = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].sum(1)
    lo, hi = np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5])
    return float(100 * v[:, 0].sum() / v[:, 1].sum()), float(lo), float(hi)


def pick(now: list[dict], spare: list[dict], res: dict):
    """res = {名前: 1 本ごとの数字}。使うものの名前を返す（決め方は上の説明の 4 回目）。None = spare（2 回目は学習なしの候補、3 回目からは第 2 版）のまま。"""
    base, ok = table(now), []
    for k, rows in res.items():
        t = table(rows)
        if all(t[n] >= base[n] - 1 for n in ('terms', 'short', 'number')) and all(t[n] <= base[n] + 1 for n in ('silence', 'noise')) \
                and t['dev'] <= base['dev'] + .3 and t['foreign'] <= 10:
            ok.append((t['talk'] - t['say'] + t[BEHIND] / 2, k))
    if not ok:
        return None
    best = min(ok)[1]
    if table(res[best], 'confirm')['terms'] < table(now, 'confirm')['terms'] - 1:
        return None
    ds = [diff(res[best], spare, n, 'confirm') for n in ('talk', BEHIND, SAY)]
    gain = [(-hi, -lo) for _, lo, hi in ds[:2]] + [ds[2][1:]]                    # どれも、上がるほど良い差にした 95% の幅
    if any(r['set'] == PHONE for r in spare) and diff(res[best], spare, PHONE, 'confirm')[1] > 0:                         # 電話の会話が、確かに悪くなった
        return None
    return best if any(lo > 0 for lo, _ in gain) and all(hi >= 0 for _, hi in gain) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('data'); p.add_argument('data'); p.add_argument('rl'); p.add_argument('count')
    p = sub.add_parser('run')
    for k in ('--a', '--b', '--x', '--data', '--rl', '--say', '--real', '--out'):
        p.add_argument(k, required=True)
    p.add_argument('--less', default='0')
    p.add_argument('--texts', default='', help='聞き取った文も、このファイルに書く')
    p.add_argument('--work', default='/tmp/mix')
    p.add_argument('--limit', type=int, default=0)
    p = sub.add_parser('blend'); p.add_argument('a'); p.add_argument('b'); p.add_argument('--x', type=float, required=True); p.add_argument('--out', required=True); p.add_argument('--base', default='')
    p = sub.add_parser('report'); p.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'blend':
        return blend(a.a, a.b, a.x, a.out, a.base)
    if a.cmd == 'data':
        return fetch_data(a.data, a.rl, a.count)
    if a.cmd == 'run':
        import torch
        from asr import asr_model as am, kaggle_asr as ka
        os.makedirs(a.work, exist_ok=True)
        f = fetch_weights([a.a, a.b], a.work)
        got = [torch.load(f[n], map_location='cpu', weights_only=False) for n in (a.a, a.b)]
        ka.fetch_base(a.work + '/base.nemo')
        model = am.build_model(a.work + '/base.nemo', f'{a.data}/tokenizer')
        am.apply_freeze(model, ka.FULL_LAYERS)
        for g in got:
            if g.get('vocab', list(model.joint.vocabulary)) != list(model.joint.vocabulary):
                raise SystemExit('文字の表が違うので、混ぜられません')
        base = {k: v.clone() for k, v in model.state_dict().items()}   # 保存に無い所（入口の層など）は、元のモデルの重み
        wa, wb = whole(got, base)
        am.load_trainable(model, mix(wa, wb, float(a.x)))
        less = [float(z) for z in a.less.split()]
        recog = lambda xs: am.transcribe(model, xs, batch_sec=60, device='cpu', less=less)  # noqa: E731  # 長い声を 240 秒分まとめると、メモリ 16GB で落ちる
        texts = [] if a.texts else None
        both = zip(less, measure(recog, a.data, a.rl, a.say, a.limit, texts), measure_real(recog, a.real, a.limit, texts))
        json.dump([{'x': float(a.x), 'less': z, 'a': a.a, 'b': a.b, 'rows': m + r} for z, m, r in both], open(a.out, 'w'))
        if a.texts:
            json.dump(texts, open(a.texts, 'w', encoding='utf-8'), ensure_ascii=False)
        return
    got = [json.load(open(p)) for p in a.files]
    print('どれも「探す側」の音。会話と読み上げは語の誤り、dev と介護の文は文字の誤り、数の言い方は数の並びが全部正しい割合')
    res = {}
    for i, g in enumerate(g for gs in got for g in gs):
        k, t = f'{g["a"]} → {g["b"]} の {g["x"]:.2f}、less {g["less"]:.1f}', table(g['rows'])
        res[k] = g['rows']
        print(f'{("【いま】", "【比べる相手】")[i] if i < 2 else ""}{k}: 会話 {t["talk"]:.1f}%（空 {t["lost"]:.1f}%） 読み上げ {t["read"]:.1f}%（うしろで人が話していると {t[BEHIND]:.1f}%） 本物の声の数 {t["number"]:.1f}% 数の言い方 {t["say"]:.1f}% ｜ '
              f'dev {t["dev"]:.2f}% 介護の文 {t["care"]:.2f}% 用語 {t["terms"]:.1f}% 台本の文 {t[SCRIPT]:.2f}% 短い言葉 {t["short"]:.1f}% ｜ 書いた: 無音 {t["silence"]:.1f}% 環境音 {t["noise"]:.1f}% 日本語 {t["foreign"]:.1f}%')
    names = [f'{g["a"]} → {g["b"]} の {g["x"]:.2f}、less {g["less"]:.1f}' for gs in got for g in gs]
    now, spare = names[:2]                       # 1・2 行目が同じモデル（いま = 比べる相手）なら、同じ名前になる
    rest = {k: v for k, v in res.items() if k not in (now, spare)}
    k = pick(res[now], res[spare], rest) or spare
    print('使うもの:', k)
    print(f'確かめる側の用語: {now} {table(res[now], "confirm")["terms"]:.1f}% → {table(res[k], "confirm")["terms"]:.1f}%')
    for ref in dict.fromkeys((now, spare)):
        for name in ('talk', PHONE, 'read', BEHIND, SAY) if ref != k else ():
            d, lo, hi = diff(res[k], res[ref], name, 'confirm')
            q = {SAY: 'say'}.get(name, name)
            print(f'確かめる側の{name}: {ref} {table(res[ref], "confirm")[q]:.1f}% → {table(res[k], "confirm")[q]:.1f}%（差 {d:+.1f} 点、95% の幅 {lo:+.1f}〜{hi:+.1f}）')


if __name__ == '__main__':
    main()
