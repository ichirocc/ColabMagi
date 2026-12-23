"""学習済みモデルが「どこを間違えるか」を発話ごとに書き出す（強化学習用データ作りの材料）。CPU でも動く＝GPU 枠を使わない。

出力（--out）:
  summary.json        セットごとの数字（CER・無音幻覚率・重要語一致率・CTC 側の数字・処理時間）
  mine_explore.json   探索用の発話ごとの中身（ref / hyp / CTC 側の hyp / 編集距離 / 長さ / 出どころ）
                      = FLEURS dev・OpenSLR54 取り置き・無音・介護重要語のうち「探索側」の半分
  train_sample.jsonl  学習データから抜き取った発話の結果。--second で別系統のモデル（IndicConformer）の結果も付ける
                      （2 つのモデルがそろって正解と食い違う発話は、正解ラベルのほうが怪しい）
  confirm_private.json 採否の判定専用（FLEURS test と、介護重要語・無音の「確認側」の半分）の発話ごとの中身。
                      データ作りには渡さない（見て直すと判定が甘くなるため）。数字だけ summary.json に入る
  by_length.json      長さ別（〜4 秒 / 4〜8 / 8〜12 / 12〜20 / 20 秒〜）の CER。確認セットも数字だけ入る

介護重要語セットの分け方: 原稿（文）の md5 で半分ずつ。同じ文の別話者・別の言い方は必ず同じ側に入る。
無音セットの分け方: 発話の名前（shard:off）の md5 で半分ずつ。

  python mine_asr.py --data D --base BASE.nemo --ckpt CKPT --out DIR [--second onnx-ctc:DIR] [--train-sample 2500]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import asr_model as am, eval_asr as ev, textnorm  # noqa: E402
from asr.ne_numbers import comparable  # noqa: E402

log = ev.log
PRIVATE_SETS = {'eval_confirm'}  # 発話ごとの中身をデータ作りに渡さないセット


care_side = textnorm.care_side  # 介護重要語セットの発話を 探索 / 確認 に分ける（原稿の文で決まる）


def uid(e: dict) -> str:
    """学習データの発話の名前（データを作り直さない限り変わらない）。重み付け・除外の指定に使う。"""
    return f"{e.get('shard', '')}:{e.get('off', '')}"


def pick_train_sample(data: str, n_real: int, n_tts: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    real = am.read_manifest(f'{data}/manifests/train_real.jsonl')
    by_src: dict[str, list[dict]] = {}
    for e in real:
        by_src.setdefault(e.get('src', '?'), []).append(e)
    # 出どころごとに比例配分。ただし少ない出どころ（FLEURS train など）も最低 200 件は見る
    total = max(1, len(real))
    for src, rows in sorted(by_src.items()):
        k = min(len(rows), max(200, int(round(n_real * len(rows) / total))))
        out += [rows[i] for i in rng.permutation(len(rows))[:k]]
    tts = am.read_manifest(f'{data}/manifests/train_tts.jsonl')
    out += [tts[i] for i in rng.permutation(len(tts))[:min(len(tts), n_tts)]]
    return out


def split_care(r: dict) -> tuple[dict, dict]:
    """介護重要語の結果を 探索側 / 確認側 に分けて、それぞれの数字を出す。"""
    sides = {'explore': [], 'confirm': []}
    for p in r['per']:
        sides[care_side(p.get('ref0') or p['ref'])].append(p)
    out = {}
    for side, per in sides.items():
        hits = [hit for p in per for _, hit in textnorm.term_hits(p['ref'], p['hyp'])]
        out[side] = {'n': len(per), 'per': per,
                     'cer': sum(p['d'] for p in per) / max(1, sum(p['n'] for p in per)),
                     'term_recall': (sum(hits) / len(hits)) if hits else None, 'term_n': len(hits)}
    return out['explore'], out['confirm']


def split_silence(r: dict) -> tuple[dict, dict]:
    """無音の結果を 探索側 / 確認側 に分ける（どの雑音で幻覚が出るかを見て対策するのは探索側だけ）。"""
    sides = {'explore': [], 'confirm': []}
    for p in r['per']:
        h = int(hashlib.md5(str(p.get('uid', '')).encode('utf-8')).hexdigest()[:8], 16)
        sides['explore' if h % 2 == 0 else 'confirm'].append(p)
    out = {}
    for side, per in sides.items():
        out[side] = {'n': len(per), 'per': per, 'hallucination_rate': sum(1 for p in per if p['hyp']) / max(1, len(per))}
        if per and 'hyp_ctc' in per[0]:
            out[side]['hallucination_rate_ctc'] = sum(1 for p in per if p['hyp_ctc']) / max(1, len(per))
    return out['explore'], out['confirm']


LEN_BINS = [(0, 4), (4, 8), (8, 12), (12, 20), (20, 1e9)]


def by_length(per: list[dict]) -> list[dict]:
    """長さ別の CER（学習は 12 秒までの音声なので、それより長い発話で崩れていないかを見る）。"""
    out = []
    for lo, hi in LEN_BINS:
        rows = [p for p in per if lo <= float(p.get('dur') or 0) < hi]
        if not rows:
            continue
        b = {'sec': f'{lo}-{hi if hi < 1e8 else ""}', 'n': len(rows), 'cer': sum(p['d'] for p in rows) / max(1, sum(p['n'] for p in rows)),
             'chars': sum(p['n'] for p in rows),
             # 出力が正解よりどれだけ短いか（後ろが切れていると 1 より小さくなる）
             'len_ratio': sum(len(p['hyp']) for p in rows) / max(1, sum(len(p['ref']) for p in rows))}
        if 'd_ctc' in rows[0]:
            b['cer_ctc'] = sum(p['d_ctc'] for p in rows) / max(1, sum(p['n'] for p in rows))
        out.append(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--base', default='')
    ap.add_argument('--ckpt', default='', help='学習済み部分の ckpt（--model を省いたとき nemo:CKPT として使う）')
    ap.add_argument('--model', default='', help='nemo:CKPT または onnx-ctc:DIR')
    ap.add_argument('--second', default='', help='別系統のモデル（例 onnx-ctc:/tmp/indic_ne）。学習データの抜き取りにだけかける')
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-sample', type=int, default=2500, help='学習データ（実音声）から抜き取る件数。0 = しない')
    ap.add_argument('--tts-sample', type=int, default=600)
    ap.add_argument('--limit', type=int, default=0, help='試験用: 各セットの件数を絞る')
    ap.add_argument('--skip-confirm', action='store_true', help='確認セット（FLEURS test）を測らない')
    ap.add_argument('--max-minutes', type=float, default=0, help='この分数を過ぎたら、残りを飛ばして書き出す')
    ap.add_argument('--seed', type=int, default=20261221)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    spec = a.model or f'nemo:{a.ckpt}'
    late = lambda: bool(a.max_minutes) and (time.time() - t0) / 60 > a.max_minutes  # noqa: E731
    recog = ev.make_recognizer(spec, a.base, a.data, with_ctc=spec.startswith('nemo:'))
    log(f'モデル準備 {time.time() - t0:.0f} 秒: {spec}')

    summary = {'model': spec, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'sets': {}}
    explore, private, lens = {}, {}, {}
    order = ['eval_explore', 'eval_care', 'eval_silence', 'eval_existing'] + ([] if a.skip_confirm else ['eval_confirm'])
    for name in order:
        if late():
            log(f'⏱️ 時間切れ: {name} 以降は測りません')
            summary.setdefault('skipped', []).append(name)
            continue
        r = ev.run(a.data, recog, a.limit, sets=[name], detail=True).get(name)
        if not r:
            continue
        summary['sets'][name] = {k: v for k, v in r.items() if k != 'per'}
        if name == 'eval_care':
            ex, cf = split_care(r)
            summary['sets']['eval_care_explore'] = {k: v for k, v in ex.items() if k != 'per'}
            summary['sets']['eval_care_confirm'] = {k: v for k, v in cf.items() if k != 'per'}
            explore['eval_care_explore'] = ex
            private['eval_care_confirm'] = cf
        elif name == 'eval_silence':
            ex, cf = split_silence(r)
            summary['sets']['eval_silence_explore'] = {k: v for k, v in ex.items() if k != 'per'}
            summary['sets']['eval_silence_confirm'] = {k: v for k, v in cf.items() if k != 'per'}
            explore['eval_silence_explore'] = ex
            private['eval_silence_confirm'] = cf
        elif name in PRIVATE_SETS:
            private[name] = r
        else:
            explore[name] = r
        if name != 'eval_silence':
            lens[name] = by_length(r['per'])
            log(name, '長さ別:', json.dumps(lens[name], ensure_ascii=False))
        json.dump(summary, open(f'{a.out}/summary.json', 'w'), ensure_ascii=False, indent=1)
        json.dump(explore, open(f'{a.out}/mine_explore.json', 'w'), ensure_ascii=False)
        json.dump(private, open(f'{a.out}/confirm_private.json', 'w'), ensure_ascii=False)
        json.dump(lens, open(f'{a.out}/by_length.json', 'w'), ensure_ascii=False, indent=1)

    if a.train_sample and not late():
        ents = pick_train_sample(a.data, a.train_sample, a.tts_sample, a.seed)
        if a.limit:
            ents = ents[:a.limit]
        ds = am.ShardAudio(ents, f'{a.data}/shards', None, train=False)
        arrays = []
        for i, e in enumerate(ents):  # 学習時と同じ下ごしらえ（前後の無音を切る印があれば切る）。現場音は足さない
            arrays.append(ds.audio(i))
        t = time.time()
        hyps, ctc = ev.recognize(recog, arrays, tag='train_sample')
        rows = []
        for k, (e, h) in enumerate(zip(ents, hyps)):
            d, n = textnorm.cer_counts(comparable(e['text']), comparable(h))
            row = {'uid': uid(e), 'src': e.get('src'), 'dur': e.get('dur'), 'ref': e['text'], 'hyp': h, 'd': d, 'n': n}
            if ctc is not None:
                row['hyp_ctc'] = ctc[k]
                row['d_ctc'] = textnorm.cer_counts(comparable(e['text']), comparable(ctc[k]))[0]
            for key in ('voice', 'spk', 'style', 'short', 'sid'):
                if key in e:
                    row[key] = e[key]
            rows.append(row)
        summary['train_sample'] = {'n': len(rows), 'sec': round(time.time() - t, 1),
                                   'cer': sum(r['d'] for r in rows) / max(1, sum(r['n'] for r in rows))}
        if a.second and not late():
            try:
                t = time.time()
                rec2 = ev.make_recognizer(a.second, a.base, a.data)
                h2, _ = ev.recognize(rec2, arrays, tag='train_sample(second)')
                for row, h in zip(rows, h2):
                    row['hyp2'] = h
                    row['d2'] = textnorm.cer_counts(comparable(row['ref']), comparable(h))[0]
                summary['train_sample']['second'] = a.second.split(':')[0]
                summary['train_sample']['cer2'] = sum(r['d2'] for r in rows) / max(1, sum(r['n'] for r in rows))
                summary['train_sample']['sec2'] = round(time.time() - t, 1)
            except Exception as e:  # noqa: BLE001  付録。失敗しても本体は残す
                log('⚠️ 別系統のモデルが動きませんでした:', repr(e)[:300])
                summary['train_sample']['second_error'] = repr(e)[:300]
        with open(f'{a.out}/train_sample.jsonl', 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        log('train_sample', summary['train_sample'])

    summary['elapsed_min'] = round((time.time() - t0) / 60, 1)
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), ensure_ascii=False, indent=1)
    log('要約:', json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
