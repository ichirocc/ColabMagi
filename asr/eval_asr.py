"""評価ゲート（仕様書 §5）。候補モデルを全評価セットで測り、前回の採用モデルと比べて採否を決める。

評価セット（prep_data.py が作る）:
  eval_confirm  FLEURS test（確認＝ホールドアウト。採否の CER はこれ）
  eval_explore  FLEURS dev（探索。学習中のチェックポイント選びに使ったので参考値）
  eval_existing OpenSLR54 の取り置き話者（既存。参考値）
  eval_care     介護重要語（学習に使わない原稿×話者の合成音声＋現場音）
  eval_silence  無音・環境音（正解は空。非空出力＝幻覚）

採用ルール: 確認セットの CER が悪化せず（差の点推定 ≤ +0.1pt かつ ブートストラップ 95% 上限 < +0.5pt）、
かつ「無音幻覚率」か「介護重要語の一致率」のどちらかが改善したときだけ採用。前回の採用モデルが無いとき
（最初の 1 回）は、CER が 100% 未満で計算できていれば採用（比較相手が無いので土台として残す）。

  python eval_asr.py --data D --model nemo:CKPT --base BASE.nemo --out result.json [--prev prev.json]
  python eval_asr.py --data D --model onnx-ctc:/path/to/indicconformer --out baseline.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import asr_model as am, ne_numbers, textnorm  # noqa: E402

SETS = ['eval_confirm', 'eval_explore', 'eval_existing', 'eval_care', 'eval_silence']
# Stage 3 用（rl_data.py が作る。--rl-data で場所を渡す）。どれも発話ごとに side = explore / confirm を持つ
SETS_RL = ['eval_care2', 'eval_short', 'eval_foreign', 'eval_noise']
EMPTY_SETS = {'eval_silence', 'eval_foreign', 'eval_noise'}  # 正解が空（何も書かないのが正しい）。書いた割合が誤り
BAD_VOICES = {'google-x_low'}  # 発音が欠ける合成の声（学習からも外す。train_asr.py --drop-voice）


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def make_recognizer(spec: str, base: str, data: str, with_ctc: bool = False):
    kind, _, path = spec.partition(':')
    if kind == 'nemo':
        import torch
        model = am.build_model(base, f'{data}/tokenizer', spec_aug_strength=1.0)
        am.apply_freeze(model, int(os.environ.get('ASR_TRAIN_LAYERS', '6')))
        ck = torch.load(path, map_location='cpu', weights_only=False)
        am.load_trainable(model, am.ckpt_weights(ck))
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(dev).eval()
        if with_ctc:  # (TDT の結果, CTC 側の結果)
            return lambda arrays: am.transcribe(model, arrays, device=dev, with_ctc=True)
        return lambda arrays: am.transcribe(model, arrays, device=dev)
    if kind == 'onnx-ctc':
        import onnx_asr
        q = 'int8' if os.path.exists(os.path.join(path, 'model.int8.onnx')) else None
        m = onnx_asr.load_model('nemo-conformer-ctc', path, quantization=q)
        return lambda arrays: [m.recognize(x, sample_rate=am.SR) for x in arrays]
    if kind == 'hf-whisper':  # 比較用: アプリが今使っているネパール語の Whisper（Whisper_ne_v3 の元 devrahulbanjara/whisper-small-nepali）
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        proc = WhisperProcessor.from_pretrained(path)
        wm = WhisperForConditionalGeneration.from_pretrained(path).eval()
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        wm.to(dev)
        torch.set_num_threads(max(1, os.cpu_count() or 1))

        def run(arrays, bs=16):
            out = []
            for i in range(0, len(arrays), bs):
                feats = proc([x for x in arrays[i:i + bs]], sampling_rate=am.SR, return_tensors='pt').input_features.to(dev)
                with torch.inference_mode():
                    ids = wm.generate(feats, language='ne', task='transcribe', max_new_tokens=200, num_beams=1)
                out += proc.batch_decode(ids, skip_special_tokens=True)
            return [t.strip() for t in out]
        return run
    raise ValueError(spec)


def recognize(recog, arrays, chunk: int = 256, tag: str = ''):
    """まとめて認識する。戻り値は (正規化した結果, CTC 側の結果 または None)。"""
    hyps, ctc = [], []
    t = time.time()
    for s in range(0, len(arrays), chunk):
        r = recog(arrays[s:s + chunk])
        if isinstance(r, tuple):
            hyps += r[0]
            ctc += r[1]
        else:
            hyps += r
        if len(arrays) > chunk:
            log(f'  {tag} {min(len(arrays), s + chunk)}/{len(arrays)}（{time.time() - t:.0f} 秒）')
    return [textnorm.normalize(h) for h in hyps], ([textnorm.normalize(h) for h in ctc] if ctc else None)


def score_set(name: str, ents: list[dict], hyps: list[str], ctc: list[str] | None = None, detail: bool = False) -> dict:
    per = []
    for k, (e, h) in enumerate(zip(ents, hyps)):
        d, n = textnorm.cer_counts(e['text'], h)
        row = {'d': d, 'n': n, 'hyp': h, 'ref': e['text']}
        if e.get('text0'):
            row['ref0'] = e['text0']  # 保存時の形（探索 / 確認の振り分け用）
        if ctc is not None:
            row['hyp_ctc'] = ctc[k]
            row['d_ctc'] = textnorm.cer_counts(e['text'], ctc[k])[0]
        if detail:  # 誤り分析用の付帯情報（採否の判定には使わない）
            row['dur'] = e.get('dur')
            row['uid'] = f"{e.get('shard', '')}:{e.get('off', '')}"
            for key in ('src', 'sid', 'voice', 'spk', 'style', 'short', 'kind', 'say', 'file'):
                if key in e:
                    row[key] = e[key]
        per.append(row)
    r = {'n': len(ents), 'per': per}
    for p, e in zip(per, ents):
        if e.get('side'):
            p['side'] = e['side']
        if name in SETS_RL and e.get('sub'):
            p['sub'] = e['sub']
    if name in EMPTY_SETS:
        r['hallucination_rate'] = sum(1 for p in per if p['hyp']) / max(1, len(per))
        if ctc is not None:
            r['hallucination_rate_ctc'] = sum(1 for p in per if p['hyp_ctc']) / max(1, len(per))
    else:
        r['cer'] = sum(p['d'] for p in per) / max(1, sum(p['n'] for p in per))
        # アプリで見える形（数詞 -> アラビア数字。MagiTranslator の NeNumberNormalizer と同じ）での CER。参考値で採否には使わない
        dn = [textnorm.cer_counts(ne_numbers.normalize(p['ref']), ne_numbers.normalize(p['hyp'])) for p in per]
        r['cer_app'] = sum(d for d, _ in dn) / max(1, sum(n for _, n in dn))
        if ctc is not None:
            r['cer_ctc'] = sum(p['d_ctc'] for p in per) / max(1, sum(p['n'] for p in per))
    if name in SETS_RL:  # 探索側 / 確認側 を分けて数える（採否は確認側。探索側は誤りを見て対策してよい）
        r['by_side'] = {}
        for side in ('explore', 'confirm'):
            rows = [p for p in per if p.get('side') == side]
            if not rows:
                continue
            b = {'n': len(rows)}
            if name in EMPTY_SETS:
                b['hallucination_rate'] = sum(1 for p in rows if p['hyp']) / len(rows)
                for sub in sorted({p.get('sub') for p in rows} - {None}):
                    rs = [p for p in rows if p.get('sub') == sub]
                    b[f'hallucination_rate_{sub}'] = sum(1 for p in rs if p['hyp']) / len(rs)
            else:
                b['cer'] = sum(p['d'] for p in rows) / max(1, sum(p['n'] for p in rows))
            if name == 'eval_care2':
                hits = [hit for p in rows for _, hit in textnorm.term_hits_v2(p['ref'], p['hyp'])]
                b['term_recall'] = (sum(hits) / len(hits)) if hits else None
                b['term_n'] = len(hits)
            if name == 'eval_short':
                b['exact'] = sum(1 for p in rows if p['hyp'] == p['ref']) / len(rows)
            r['by_side'][side] = b
    if name == 'eval_care':
        # 合成の声 google-x_low は息を伴う音（ख छ थ फ भ…）と鼻母音を出せない（खुट्टा が「कुटा」と聞こえる）ので、
        # 重要語の一致率はそれ以外の声だけで数える（聞こえたとおりに書くと不一致になる発話で採否を決めない）
        ok = [p for p, e in zip(per, ents) if e.get('voice') not in BAD_VOICES]
        hits = [hit for p in ok for _, hit in textnorm.term_hits(p['ref'], p['hyp'])]
        r['term_recall'] = (sum(hits) / len(hits)) if hits else None
        r['term_n'] = len(hits)
        r['cer_ok_voice'] = sum(p['d'] for p in ok) / max(1, sum(p['n'] for p in ok))
        r['n_ok_voice'] = len(ok)
        hits_all = [hit for p in per for _, hit in textnorm.term_hits(p['ref'], p['hyp'])]
        r['term_recall_all'] = (sum(hits_all) / len(hits_all)) if hits_all else None
    return r


def run(data: str, recog, limit: int = 0, sets: list[str] | None = None, detail: bool = False, rl_data: str = '') -> dict:
    """rl_data: Stage 3 用データの場所。あれば SETS_RL も測る（sets を省いたとき）。"""
    res = {}
    for name in (sets or (SETS + (SETS_RL if rl_data else []))):
        ents = am.read_manifest(f'{data}/manifests/{name}.jsonl') if data else []
        if not ents and rl_data:
            ents = am.read_manifest(f'{rl_data}/manifests/{name}.jsonl', root=f'{rl_data}/shards')
        if limit:
            ents = ents[:limit]
        if not ents:
            continue
        ds = am.ShardAudio(ents, f'{data}/shards', None, train=False)
        arrays = [ds.audio(i) for i in range(len(ents))]
        t = time.time()
        hyps, ctc = recognize(recog, arrays, tag=name)
        r = score_set(name, ents, hyps, ctc, detail)
        r['sec'] = round(time.time() - t, 1)
        r['audio_sec'] = round(sum(len(x) for x in arrays) / am.SR, 1)
        log(name, {k: v for k, v in r.items() if k != 'per'})
        res[name] = r
    return res


GUARD = 0.01  # これ以上の悪化（1 ポイント）は不採用


def _side(res: dict | None, name: str, key: str, side: str = 'confirm'):
    return (((res or {}).get(name) or {}).get('by_side') or {}).get(side, {}).get(key)


def bootstrap_delta(a: list[dict], b: list[dict], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    """同じ発話の並びで、CER(a) − CER(b) の点推定と 95% 上限（発話単位の再標本化）。"""
    da, na = np.array([p['d'] for p in a], float), np.array([p['n'] for p in a], float)
    db = np.array([p['d'] for p in b], float)
    point = (da.sum() - db.sum()) / max(1.0, na.sum())
    rng = np.random.default_rng(seed)
    n = len(da)
    deltas = []
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        deltas.append((da[idx].sum() - db[idx].sum()) / max(1.0, na[idx].sum()))
    return float(point), float(np.percentile(deltas, 97.5))


def decide(cand: dict, prev: dict | None) -> dict:
    c = cand.get('eval_confirm', {})
    if 'cer' not in c:
        return {'adopt': False, 'reason': '確認セット（FLEURS test）が測れていない'}
    if not prev or 'eval_confirm' not in prev:
        ok = c['cer'] < 1.0
        return {'adopt': ok, 'reason': '最初の採用（比較相手なし）' if ok else 'CER が 100% 以上'}
    pp = prev['eval_confirm'].get('per') or []
    if len(pp) == len(c['per']) and all(x['ref'] == y['ref'] for x, y in zip(c['per'], pp)):
        point, hi = bootstrap_delta(c['per'], pp)
    else:  # 評価セットが前回と違う（作り直した等）→ 発話の対応が取れないので全体の差だけで判定
        point = c['cer'] - prev['eval_confirm']['cer']
        hi = point
    cer_ok = point <= 0.001 and hi < 0.005
    why = [f'CER 差 {point * 100:+.2f}pt（95%上限 {hi * 100:+.2f}pt）' + ('OK' if cer_ok else 'NG')]
    # 「書いてはいけない音」に書いた割合: 無音（仕様書の無音チャンク）・本物の環境音・日本語の音声（後ろ 2 つは Stage 3 から。確認側）
    hal_better, worse = False, []
    for label, c, p in (('無音幻覚', cand.get('eval_silence', {}).get('hallucination_rate'), prev.get('eval_silence', {}).get('hallucination_rate')),
                        ('環境音', _side(cand, 'eval_noise', 'hallucination_rate'), _side(prev, 'eval_noise', 'hallucination_rate')),
                        ('日本語', _side(cand, 'eval_foreign', 'hallucination_rate'), _side(prev, 'eval_foreign', 'hallucination_rate'))):
        if c is None or p is None:
            if label == '無音幻覚':
                why.append(f'{label} {p}→{c}')
            continue
        better = c < p
        hal_better = hal_better or better
        if c > p + GUARD:
            worse.append(label)
        why.append(f'{label} {p:.3f}→{c:.3f}' + (' 改善' if better else ''))
    # 重要語の一致率: Stage 3 のセット（確認側・第 2 版の語）が両方にあればそれ、無ければ Stage 1 のセット
    trm_c, trm_p = _side(cand, 'eval_care2', 'term_recall'), _side(prev, 'eval_care2', 'term_recall')
    if trm_c is None or trm_p is None:
        trm_c, trm_p = cand.get('eval_care', {}).get('term_recall'), prev.get('eval_care', {}).get('term_recall')
    trm_better = trm_c is not None and trm_p is not None and trm_c > trm_p
    if trm_c is not None and trm_p is not None and trm_c < trm_p - GUARD:
        worse.append('重要語一致')
    why.append(f'重要語一致 {trm_p}→{trm_c}' + (' 改善' if trm_better else ''))
    ex_c, ex_p = _side(cand, 'eval_short', 'exact'), _side(prev, 'eval_short', 'exact')
    if ex_c is not None and ex_p is not None:
        why.append(f'短い語の完全一致 {ex_p:.3f}→{ex_c:.3f}')
        if ex_c < ex_p - 2 * GUARD:
            worse.append('短い語')
    if worse:  # 仕様書の条件（CER が悪化せず、幻覚か重要語のどちらかが改善）に加えて、他の指標を大きく落とさないこと
        why.append('悪化: ' + '・'.join(worse))
    adopt = cer_ok and (hal_better or trm_better) and not worse
    return {'adopt': adopt, 'reason': ' / '.join(why), 'cer_delta': point, 'cer_delta_hi95': hi}


def summary(res: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if kk != 'per'} for k, v in res.items() if isinstance(v, dict)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True, help='nemo:CKPT / onnx-ctc:DIR / hf-whisper:REPO')
    ap.add_argument('--base', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--prev', default='', help='前回の採用モデルの評価結果（json）')
    ap.add_argument('--prev-model', default='', help='前回の採用モデルも同じセットで測り直して比べる（新しいセットを足したとき。--prev より優先）')
    ap.add_argument('--prev-out', default='', help='測り直した前回モデルの結果の保存先')
    ap.add_argument('--rl-data', default='', help='Stage 3 用データ（rl_data.py の出力）。あれば eval_care2 / eval_short / eval_foreign / eval_noise も測る')
    ap.add_argument('--sets', default='', help='測るセット（カンマ区切り。省くと全部）')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--detail', action='store_true', help='発話ごとの行に長さ・種類なども書く（誤り分析用）')
    a = ap.parse_args()
    sets = [x for x in a.sets.split(',') if x] or None
    res = run(a.data, make_recognizer(a.model, a.base, a.data), a.limit, sets=sets, detail=a.detail, rl_data=a.rl_data)
    prev = json.load(open(a.prev)) if a.prev and os.path.exists(a.prev) else None
    if a.prev_model:
        kind, _, path = a.prev_model.partition(':')
        if kind != 'nemo' or os.path.exists(path):
            log('前回の採用モデルを同じセットで測り直します:', a.prev_model)
            prev = run(a.data, make_recognizer(a.prev_model, a.base, a.data), a.limit, sets=sets, rl_data=a.rl_data)
            prev['model'] = a.prev_model
            if a.prev_out:
                json.dump(prev, open(a.prev_out, 'w'), ensure_ascii=False)
    res['decision'] = decide(res, prev)
    res['model'] = a.model
    res['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(res, open(a.out, 'w'), ensure_ascii=False)
    log('判定:', json.dumps(res['decision'], ensure_ascii=False))
    log('要約:', json.dumps(summary(res), ensure_ascii=False))


if __name__ == '__main__':
    main()
