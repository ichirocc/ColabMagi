"""reboot パイプライン（既定 v2。--pipeline v1 で旧版）を1ステージずつ実行する（GitHub Actions / Kaggle / Colab / ローカル共通）。

  python runner/run_stage.py --stage prepare            # セル2（CPUで可）
  python runner/run_stage.py --stage train              # セル1確認+セル3（GPU）
  python runner/run_stage.py --stage loop               # セル1確認+セル4（GPU）
  python runner/run_stage.py --stage gate               # セル1確認+セル5（GPU）
  python runner/run_stage.py --stage flores             # v2: 外部 FLORES-200 だけ評価（GPU・本番は変えない）
  python runner/run_stage.py --stage train,loop,gate    # 続けて実行

各ステージの前に Kaggle の private データセット(magi-store)から pull、後に push する。
途中で落ちても、終わったステージの成果物は残る。必要な環境変数: KAGGLE_API_TOKEN, KAGGLE_USERNAME
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os
import shutil
import time
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402
import drive_mirror  # noqa: E402

GPU_STAGES = {'train', 'cpo', 'loop', 'gate', 'flores', 'mine'}
# prepare が使った元データ。train/loop/gate の前に「同じ中身か」を確かめる（途中で取り込みが走ると混ざるため）
INPUT_FILES = ('reboot_v2_care_core.jsonl', 'reboot_v2_cpo_pairs.jsonl', 'reboot_v2_legacy_cleaned.jsonl.gz',
               'eval_benchmark_2000.json', 'eval_benchmark_159.json')
MANIFEST = 'inputs_manifest.json'


def _tune_runtime() -> None:
    """[ColabMagi 2026-12-18] ユーザーの Colab Cell 1 の設定を取り込む（torch/CUDA 初期化前に呼ぶ）。既に設定済みの値は変えない。"""
    n = os.cpu_count() or 4
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # 断片化による OOM を減らす
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')
    os.environ.setdefault('RAYON_NUM_THREADS', str(n))
    os.environ.setdefault('OMP_NUM_THREADS', str(max(1, n // 2)))
    os.environ.setdefault('MKL_NUM_THREADS', str(max(1, n // 2)))


def _enable_tf32_if_supported() -> None:
    """TF32 は Ampere 以降（A100/L4 など）だけ。T4 では何もしない。"""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision('high')
            print('⚡ TF32 を有効化しました')
    except Exception as e:  # noqa: BLE001
        print(f'ℹ️ TF32 設定をスキップ: {e}')


def _file_sig(path: str) -> dict:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return {'bytes': os.path.getsize(path), 'sha256': h.hexdigest()[:16]}


def _input_sigs(work_dir: str) -> dict:
    return {fn: _file_sig(os.path.join(work_dir, fn)) for fn in INPUT_FILES if os.path.isfile(os.path.join(work_dir, fn))}


def _write_manifest(work_dir: str, build: str) -> None:
    import json
    sigs = _input_sigs(work_dir)
    with open(os.path.join(build, MANIFEST), 'w', encoding='utf-8') as f:
        json.dump(sigs, f, ensure_ascii=False, indent=1)
    print('📦 元データの指紋を記録:', ', '.join(f"{k} {v['bytes']:,}B {v['sha256']}" for k, v in sigs.items()))


def _preflight_audit(work_dir: str) -> None:
    """[ColabMagi 2026-12-18] ユーザー Colab Cell 2 と同じ学習前の表記監査（ja->ne の訳にデーヴァナーガリー数字・小数点カンマが無いこと）。"""
    import collections, json, re
    dev_re = re.compile(r'[०-९]')
    dec_comma_re = re.compile(r'(?<!\d)(\d{1,3}),(\d{1,2})(?!\d)')

    def _rows(fn):
        p = os.path.join(work_dir, fn)
        return [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()] if os.path.isfile(p) else []
    core, cpo = _rows('reboot_v2_care_core.jsonl'), _rows('reboot_v2_cpo_pairs.jsonl')
    if not core:
        print('ℹ️ care_core が無いので表記監査は省略')
        return
    bad_dev = sum(1 for r in core if r.get('src_lang') == 'ja' and r.get('tgt_lang') == 'ne' and dev_re.search(r.get('target', '')))
    bad_dc = sum(1 for r in core if dec_comma_re.search(r.get('target', '')))
    bad_dp = sum(1 for r in cpo if dec_comma_re.search(r.get('chosen', '')))
    print('=== 学習前データ品質監査 ===')
    print('care_core 方向別:', dict(collections.Counter(f"{r.get('src_lang')}->{r.get('tgt_lang')}" for r in core)))
    print('cpo_pairs 方向別:', dict(collections.Counter(f"{r.get('src_lang')}->{r.get('tgt_lang')}" for r in cpo)))
    print(f'表記チェック: ja->ne Devanagari訳={bad_dev} | 小数点カンマ core={bad_dc}, cpo={bad_dp}')
    if bad_dev or bad_dc or bad_dp:
        raise RuntimeError('❌ 表記不整合が残っています（Drive のデータを直して取り込み直してください）')
    print('✅ 学習前プリフライト合格')


def _print_loop_summary(work_dir: str) -> None:
    """ユーザー Colab Cell 4 と同じラウンド表。"""
    import json
    p = os.path.join(work_dir, 'loop_report_reboot_v2.json')
    if not os.path.isfile(p):
        return
    r = json.load(open(p, encoding='utf-8'))
    print(f"\n=== ラウンド思考サマリー === 最良ラウンド: Round {r.get('best_round')}")
    print('| Round | 戦略 | 形式NG | 文脈NG | val_loss | 判定 |')
    print('|---:|---|---:|---:|---:|---|')
    for h in r.get('history', []):
        st = '✅ 採用' if h.get('accepted') else ('⏭ スキップ' if h.get('skipped_eval') else '⏪ 却下')
        vl = h.get('val_loss')
        print(f"| {h.get('round')} | {h.get('decision_in')} | {h.get('form_fail')} | {h.get('lora_ctx_fail')} | "
              f"{vl:.4f} | {st} |" if isinstance(vl, (int, float)) else f"| {h.get('round')} | ... | {st} |")
    ctx = (r.get('error_triage') or {}).get('lora_context') or []
    print(f'残余 LoRA 文脈課題: {len(ctx)}件' if ctx else '🎯 Dev 159 の LoRA 文脈課題 0件')


def _print_gate_summary(rep: dict) -> None:
    """ユーザー Colab Cell 5 と同じ方向別表・エラー内訳・次の手の自動診断。"""
    if not rep:
        return
    print('\n=== Dual-Gate 昇格判定 ===')
    print('promoted:', rep.get('promoted'), '| reason:', rep.get('promotion_reason'))
    cb, bb = rep.get('candidate_blind') or {}, rep.get('baseline_blind') or {}
    if cb and bb:
        print(f"Blind: 候補={cb['pass_rate']:.2f}% ({cb['pass']}/{cb['n']}) vs 現行={bb['pass_rate']:.2f}% ({bb['pass']}/{bb['n']})")
        md = rep.get('mcnemar_blind_by_direction') or {}
        print('| 方向 | 候補 | 現行 | 改善/退行 | p値 |')
        print('|---|---:|---:|---:|---:|')
        for d in ('ja->ne', 'ne->ja', 'ja->vi', 'vi->ja'):
            c, b, m = cb.get('by_direction', {}).get(d, {}), bb.get('by_direction', {}).get(d, {}), md.get(d, {})
            print(f"| {d} | {c.get('pass_rate', 0):.2f}% | {b.get('pass_rate', 0):.2f}% | +{m.get('c_improved', 0)} / -{m.get('b_regressed', 0)} | {m.get('p_exact', 1.0)} |")
    ce, be = rep.get('candidate_error_counts') or {}, rep.get('baseline_error_counts') or {}
    print('エラー内訳 (候補):', ce, '| ドメイン:', rep.get('candidate_semantic_domains'))
    print('エラー内訳 (現行):', be, '| ドメイン:', rep.get('baseline_semantic_domains'))
    pf, nm = int(ce.get('prohibition_flip_ne', 0)), int(ce.get('num_miss', 0))
    print('=== 次の最優先アクション（自動診断）===')
    print(f'1. 【最優先・安全】prohibition_flip_ne={pf}件 → 禁止同義語(मिल्दैन/पाइँदैन等)の検知漏れか実反転かを切り分け'
          if pf else '1. ✅ prohibition_flip_ne=0件')
    print(f'2. 【精度】num_miss={nm}件 → 残る単位換算・数詞の傾向を補強' if nm else '2. ✅ num_miss=0件')


def _check_manifest(work_dir: str, build: str, stage: str) -> None:
    """prepare 時と元データが違えば、train は止める（混ざった学習を防ぐ）。loop/gate は大きく警告する。"""
    import json
    mp = os.path.join(build, MANIFEST)
    if not os.path.isfile(mp):
        print(f'ℹ️ {MANIFEST} なし（古い prepare）→ 元データの照合は省略')
        return
    old = json.load(open(mp, encoding='utf-8'))
    now = _input_sigs(work_dir)
    diff = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    if not diff:
        print(f'✅ 元データの整合性OK（prepare 時と同じ {len(now)} ファイル）')
        return
    msg = f'元データが prepare 時から変わっています: {diff}（取り込みが途中で走った可能性）'
    if stage == 'train':
        raise RuntimeError(f'❌ {msg} → prepare からやり直してください')
    print('⚠️⚠️ ' + msg + f' → {stage} はそのまま続けますが、結果の解釈に注意')


def _load_pipeline(code_dir: str, ver: str):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return importlib.reload(importlib.import_module(f'reboot_{ver}_pipeline'))


def _extract_zips(work_dir: str, extract_dir: str) -> None:
    # check_environment と同じ ZIP 展開（GPU確認なしで prepare を動かすため）
    os.makedirs(extract_dir, exist_ok=True)
    for zpath in sorted(glob.glob(f'{work_dir}/*.zip')):
        try:
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(extract_dir)
            print('📦 ZIP展開OK:', os.path.basename(zpath))
        except zipfile.BadZipFile:
            print('⚠️ 不正ZIPスキップ:', os.path.basename(zpath))


def _train_files(pipe_mod, work_dir):
    pipe = pipe_mod._load_rules_cfg(work_dir)['pipeline']
    return [pipe['train_phase1_jsonl'], pipe['train_phase2_jsonl'], pipe['val_jsonl_name']]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, help='prepare / train / loop / gate（カンマ区切りで複数）')
    ap.add_argument('--code-dir', default=os.path.join(os.path.dirname(HERE), 'pipeline'))
    ap.add_argument('--work-dir', default='/tmp/magi/work')    # 旧 Drive の MagiTranslator_LoRA に相当
    ap.add_argument('--out-dir', default='/tmp/magi/out')      # 旧 /content に相当
    ap.add_argument('--extract-dir', default='/tmp/magi/data')  # 旧 /content/magi_data に相当
    ap.add_argument('--pipeline', default=os.environ.get('MAGI_PIPELINE') or 'v2', choices=['v1', 'v2'],
                    help='使うパイプラインの版（pipeline/reboot_<版>_pipeline.py と reboot_<版>_rules.json）')
    ap.add_argument('--allow-promote', action='store_true', help='ゲート合格時に本番(personal_lora.gguf)まで書き戻す')
    ap.add_argument('--no-sync', action='store_true', help='保管場所(Kaggle データセット)と同期しない（Kaggle ノートブック内: 入出力は Actions が受け渡す）')
    ap.add_argument('--result-json', default='', help='ステージ結果(ゲート合否など)の書き出し先')
    a = ap.parse_args()

    stages = [s.strip() for s in a.stage.split(',') if s.strip()]
    _tune_runtime()
    for d in (a.work_dir, a.out_dir, a.extract_dir):
        os.makedirs(d, exist_ok=True)
    rules = f'reboot_{a.pipeline}_rules.json'
    shutil.copy2(os.path.join(a.code_dir, rules), os.path.join(a.work_dir, rules))
    P = _load_pipeline(a.code_dir, a.pipeline)
    print(f'🧩 パイプライン: reboot_{a.pipeline}', flush=True)
    import kaggle_patches  # 環境変数が無ければ何もしない（Colab・ローカルは従来どおり）
    kaggle_patches.apply(P)

    sync = not a.no_sync
    result = {'stages': stages, 'promoted': False}
    if sync:
        store.pull(a.work_dir)
        # 保管場所には Drive から取り込んだ古い rules.json も入っており、pull で上書きされる。
        # Kaggle ノートブック内（--no-sync）と同じく、いつもコードの rules.json を使う
        shutil.copy2(os.path.join(a.code_dir, rules), os.path.join(a.work_dir, rules))
        print(f'📏 設定はコードの {rules} を使います（保管場所の古い写しは使わない）', flush=True)
    _extract_zips(a.work_dir, a.extract_dir)
    if GPU_STAGES & set(stages):
        P.check_environment(work_dir=a.work_dir, extract_dir=a.extract_dir)  # GPU確認込み
        _enable_tf32_if_supported()

    build = os.path.join(a.work_dir, 'build')

    def _save_result():
        if a.result_json:
            import json
            with open(a.result_json, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False)

    for st in stages:
        try:
            _run_one(P, a, st, build, result, sync)
        except kaggle_patches.TimeBudgetExceeded as e:
            result['paused'] = st
            result['paused_at'] = str(e)
            _save_result()
            print(f'⏸️ {st} を時間上限の手前で一時停止しました。次の実行で続きから再開します（{e}）')
            return 3
        result.setdefault('done', []).append(st)
        _save_result()
        if st == 'cpo' and not round_changed_weights(result):
            print('🛑 [強化ラウンド] CPO も自己蒸留（OPSD）も仕上げ（Annealing）も採否チェックで不採用（重みは元のまま）→ このラウンドの loop・gate は行わず、自動の強化を止めます')
            result['round_stop'] = 'cpo_rejected'
            _save_result()
            break
    return 0


def _write_chain_mark(work_dir: str) -> None:
    """Colab: このステージが終わったあとの「残り」の印。ステージが最後まで終わった保存の直前にだけ書く。
    ステージの最初に書くと、途中保存（cpo の CPO 各回のあとなど）と一緒に保管場所へ入り、
    切れたあとの再実行が「このステージは済み」と誤解して学習を飛ばしてしまう。"""
    if os.environ.get('MAGI_CHAIN_MARK'):
        os.makedirs(os.path.join(work_dir, 'magi_flags'), exist_ok=True)
        with open(os.path.join(work_dir, 'magi_flags', 'colab_chain.json'), 'w', encoding='utf-8') as f:
            f.write(os.environ['MAGI_CHAIN_MARK'])


def _push_done(work_dir: str, message: str, **kw) -> None:
    """ステージが終わったときの保存。"""
    _write_chain_mark(work_dir)
    store.push(work_dir, message, **kw)


ROUND_CKPT_PREFIX = 'round_ckpt/'  # 強化ラウンドの途中保存（pipeline の ROUND_CKPT_DIR）。学習が終わったら保管場所からも消す
MID_SAVE_TIMEOUT_S = 20 * 60        # 途中保存の送信がこれ以上かかったら諦めて学習を続ける（次の途中保存でまた送る）


def round_changed_weights(result: dict) -> bool:
    """強化ラウンドで重みが変わったか（CPO・OPSD・仕上げ Annealing のどれかが採用）。変わっていれば loop・gate で判定する。
    2026-12-20: 本番から始めたラウンドで CPO/OPSD は不採用・Annealing だけ採用（eval_loss 0.7089→0.6997）なのに判定せず止まっていた。"""
    return bool(result.get('cpo_adopted') or result.get('opsd_adopted') or result.get('annealing_adopted'))


ROUNDS_FILE = 'distill_rounds.json'  # 強化ラウンドの回数と履歴（distill_* なので保管場所に残る）


def _read_rounds(work_dir: str) -> dict:
    import json
    p = os.path.join(work_dir, ROUNDS_FILE)
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {'rounds': 0, 'history': []}


def _write_rounds(work_dir: str, rd: dict) -> None:
    import json
    with open(os.path.join(work_dir, ROUNDS_FILE), 'w', encoding='utf-8') as f:
        json.dump(rd, f, ensure_ascii=False, indent=2)


BEST_ADAPTER = 'adapter_reboot_v2_best'  # 強化ラウンドで判定がいちばん良かった候補（悪くなったら次のラウンドの前にここへ戻す）


def _track_best(work_dir: str, rd: dict, score, P=None) -> None:
    """判定の良さ（P.gate_round_score）が最良を更新したら、いまの候補アダプターを BEST_ADAPTER に写す。"""
    if score is None:
        return
    label = f"ラウンド {rd.get('rounds', 0)}" if rd.get('rounds') else '学習直後'
    best = rd.get('best')
    if best is None or list(score) > list(best.get('score') or []):
        src = os.path.join(work_dir, 'adapter_reboot_v2')
        if os.path.isfile(os.path.join(src, 'adapter_config.json')):
            dst = os.path.join(work_dir, BEST_ADAPTER)
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
        rd['best'] = {'score': list(score), 'round': int(rd.get('rounds', 0)), 'label': label}
        rd['no_improve'] = 0
        rd['last_is_best'] = True
        print(f'🏅 [強化ラウンド] 判定の良さ {list(score)} が最良（{label}）→ この候補を残します')
    else:
        rd['no_improve'] = int(rd.get('no_improve', 0)) + 1
        rd['last_is_best'] = False
        print(f"📉 [強化ラウンド] 判定の良さ {list(score)} は最良 {best.get('score')}（{best.get('label')}）に届かず"
              f"（{rd['no_improve']} 回目）→ 次のラウンドは最良の候補から始めます")


def _record_collapse_signals(rd: dict, mine: dict, rep: dict, max_distinct_drop: float = 0.20,
                             max_self_chrf_rise: float = 5.0, max_omission_rise: float = 0.01) -> None:
    """崩壊（自分の誤りを自信を持って強化する）の見張り。学習直後の値を基準に、
    候補の多様性（固定 64 文 × 8 通りの異なる訳の割合・訳どうしの似通い）と、一般文の省略率（本番との差）を比べる。"""
    div = (mine or {}).get('diversity')
    fl = (rep or {}).get('flores_200_devtest') or {}
    om = fl.get('omission') or {}
    om_gap = None
    if om.get('candidate') and om.get('baseline'):
        om_gap = round(float(om['candidate'].get('overall', 0)) - float(om['baseline'].get('overall', 0)), 4)
    rd.setdefault('signals', []).append({'round': int(rd.get('rounds', 0)), 'diversity': div, 'omission_gap': om_gap})
    base = next((x for x in rd['signals'] if x.get('diversity')), None)
    why = []
    if div and base and base is not rd['signals'][-1]:
        b = base['diversity']
        if div['distinct'] < b['distinct'] * (1 - max_distinct_drop):
            why.append(f"候補の多様性が低下（異なる訳の割合 {b['distinct']:.3f}→{div['distinct']:.3f}）")
        if div['self_chrf'] > b['self_chrf'] + max_self_chrf_rise:
            why.append(f"候補が似通ってきた（訳どうしの chrF++ {b['self_chrf']:.1f}→{div['self_chrf']:.1f}）")
    first_gap = next((x['omission_gap'] for x in rd['signals'] if x.get('omission_gap') is not None), None)
    if om_gap is not None and first_gap is not None and om_gap > first_gap + max_omission_rise:
        why.append(f"一般文の省略が増えた（本番との差 {first_gap:+.2%}→{om_gap:+.2%}）")
    rd['collapse'] = ' / '.join(why) if why else None
    if div:
        print(f"🌈 [強化ラウンド] 多様性 {div}（基準 {base['diversity'] if base else None}）| 一般文の省略 本番との差 {om_gap}"
              + (f" → ⚠️ {rd['collapse']}" if why else ' → 崩壊の兆候なし'))


def _maybe_start_from_production(work_dir: str, rd: dict, cfg: dict) -> None:
    """最初の強化ラウンドだけ、学習し直した候補ではなく本番の重みから始める（rules distill.rounds.first_round_from_production）。
    一から学習し直すと本番の強み（ne→ja の数の言葉など）を失いやすいため。学習し直した候補は最良として保持済みなので、
    判定の良いほうが次のラウンドに残る。"""
    rc = ((cfg.get('distill') or {}).get('rounds') or {})
    if not rc.get('first_round_from_production', False) or int(rd.get('rounds', 0)) != 0 or rd.get('started_from_production'):
        return
    src = os.path.join(work_dir, 'adapter_production_current')
    if not os.path.isfile(os.path.join(src, 'adapter_config.json')):
        return
    dst = os.path.join(work_dir, 'adapter_reboot_v2')
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    rd['started_from_production'] = True
    print('🏛️ [強化ラウンド] 最初のラウンドは本番の重みから始めます（学習し直した候補は最良候補として保持済み・判定の良いほうを残す）')


PROD_LABEL = '本番'


def _sync_best_with_production(work_dir: str, rd: dict, P) -> bool:
    """本番が前のラウンドのあとで新しくなっていたら（昇格した）、「最良の候補」を今の本番に置き換え、次のラウンドは本番から始める。
    判定の良さは「そのときの本番との差」なので、本番が変われば前の最良とは比べられない。
    2026-12-22 に見つけた不具合: 合格した候補は最良として残らず、昇格のあとのラウンドも昇格前の古い候補（12/20 のラウンド 1）から
    始まっていたため、改善が積み上がらなかった。"""
    prod = 'adapter_production_current'
    if not hasattr(P, '_adapter_sig') or not os.path.isfile(os.path.join(work_dir, prod, 'adapter_config.json')):
        return False
    sig, old = P._adapter_sig(work_dir, prod), rd.get('prod_sig')
    rd['prod_sig'] = sig
    if sig == old or (old is None and not rd.get('rounds')):  # 変わっていない / 一から学習した直後（最初のラウンドの決まりに従う）
        return False
    dst = os.path.join(work_dir, BEST_ADAPTER)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(os.path.join(work_dir, prod), dst)
    # 本番どうしを比べたときの判定の良さ = 「昇格の決め手なし」の 1 件だけで、差はすべて 0
    n = int(rd.get('rounds', 0))
    rd.update(best={'score': [-1, 0, 0, 0.0], 'round': n, 'label': PROD_LABEL}, no_improve=0, last_is_best=False, since=n)
    print('🏛️ [強化ラウンド] 本番が新しくなっているので、ここからは今の本番を出発点にします')
    return True


def _weaken_start(work_dir: str, rd: dict, cfg: dict) -> float:
    """本番から始めるラウンドで、追加学習の強さを下げてから学習を始める（rules training.lora_strength.round_start）。
    強さを下げると一般文の力が戻り、同時に落ちる現場の言い方は、いまのモデルが間違えたペアを選ぶ CPO と仕上げの学習で取り戻す。
    production_sig の本番だけに効く（下げた重みから育てた候補が次の本番になったとき、もう一度下げないため）。"""
    rs = ((cfg.get('training') or {}).get('lora_strength') or {}).get('round_start') or {}
    s = float(rs.get('strength') or 1.0)
    if s == 1.0 or rd.get('last_is_best', True) or (rd.get('best') or {}).get('label') != PROD_LABEL or rs.get('production_sig') != rd.get('prod_sig'):
        return 1.0
    importlib.import_module('lora_strength').bake(os.path.join(work_dir, 'adapter_reboot_v2'), s)
    print(f'🎚️ [強化ラウンド] 追加学習の強さを {s:.2f} 倍に下げてから始めます（一般文の力を戻し、現場の言い方は学習で取り戻す）')
    return s


def _restore_best_if_worse(work_dir: str, rd: dict) -> None:
    """前のラウンドの判定が最良より悪ければ、最良の候補アダプターに戻してから次のラウンドを始める。"""
    if rd.get('last_is_best', True) or not rd.get('best'):
        return
    src = os.path.join(work_dir, BEST_ADAPTER)
    if not os.path.isfile(os.path.join(src, 'adapter_config.json')):
        return
    dst = os.path.join(work_dir, 'adapter_reboot_v2')
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    if rd['best'].get('label') == PROD_LABEL:
        print('↩️ [強化ラウンド] 今の本番から始めます')
    else:
        print(f"↩️ [強化ラウンド] 前のラウンドは最良より悪かったので、最良の候補（{rd['best'].get('label')}）から始めます")


def _want_next_round(cfg: dict, rd: dict, mine: dict, promoted: bool, plan: dict = None) -> bool:
    """gate→採取のあと、次の強化ラウンド（cpo→loop→gate）を自動で始めるか。
    ゲート合格（承認待ち）なら止める / 上限回数（本番が新しくなってからの回数）に達したら止める / 2 回続けて良くならなければ止める /
    最良を更新して、あと 1 条件だけ足りないなら続ける / 判定の落ち方から重点（錨・分野）が立てば続ける /
    それも無く自己蒸留の新しい CPO が少なければ止める"""
    rc = ((cfg.get('distill') or {}).get('rounds') or {})
    if not rc.get('enabled', False) or promoted:
        return False
    if int(rd.get('rounds', 0)) - int(rd.get('since', 0)) >= int(rc.get('max_rounds', 3)):
        print(f"ℹ️ [強化ラウンド] 上限 {rc.get('max_rounds', 3)} 回に達したので止めます（最良は {rd.get('best', {}).get('label')}）")
        return False
    if int(rd.get('no_improve', 0)) >= int(rc.get('max_no_improve', 2)):
        print(f"ℹ️ [強化ラウンド] {rd.get('no_improve')} 回続けて判定が良くならないので止めます（最良は {rd.get('best', {}).get('label')}）")
        return False
    if rd.get('collapse'):
        print(f"🛑 [強化ラウンド] 崩壊の兆候があるので止めます: {rd['collapse']}（最良は {rd.get('best', {}).get('label')}）")
        return False
    best = rd.get('best') or {}
    if rd.get('last_is_best') and (best.get('score') or [0])[0] == -1:
        print(f"🔁 [強化ラウンド] あと 1 条件で合格なので、この候補（{best.get('label')}）から次のラウンドへ")
        return True
    if plan and (plan.get('anchor_dirs') or plan.get('focus_domains')):
        print(f"🔁 [強化ラウンド] 判定の落ち方から重点を立てたので次のラウンドへ: {' / '.join(plan.get('reasons') or [])}")
        return True
    if not mine or int(mine.get('self_cpo_added', 0)) < int(rc.get('min_new_cpo', 30)):
        print(f"ℹ️ [強化ラウンド] 自己蒸留の新しい CPO が {(mine or {}).get('self_cpo_added', 0)} 件（{rc.get('min_new_cpo', 30)} 件未満）で重点も無いので止めます")
        return False
    print(f"🔁 [強化ラウンド] 自己蒸留の CPO +{mine.get('self_cpo_added', 0)} 件 → 次のラウンド（cpo→loop→gate）を自動で始めます")
    return True


TR_MEMO_PREFIX = 'tr_memo/'  # 訳の控え（pipeline の TR_MEMO_DIR）。判定まで終わったら保管場所からも消す


def _run_one(P, a, st, build, result, sync):
    """1 ステージを動かす。保管場所と直接やり取りできる環境（Colab）では、訳の控えを使う:
    訳している途中で切れても、次の実行は訳し終えた所から続く（学習の最中の保存は cpo ステージの _MID_SAVE）。"""
    memo_on = bool(sync) and st in ('cpo', 'loop', 'gate') and hasattr(P, '_TrMemo')
    drive_on = memo_on and bool(drive_mirror.drive_dir())
    if drive_on:  # 個人のドライブの写し（2026-12-21）: 保管場所より新しく、欠けていない途中経過があればそこから続ける
        if st == 'cpo':
            drive_mirror.restore_ckpt(a.work_dir)
        drive_mirror.restore_memo(a.work_dir)
        P._FAST_SAVE = lambda name: drive_mirror.mirror(a.work_dir, name)
    if memo_on:
        try:
            iv = 60.0 * float(((P._load_rules_cfg(a.work_dir).get('training') or {}).get('round_ckpt_interval_min', 8)))
        except Exception:  # noqa: BLE001
            iv = 480.0
        P._TR_MEMO = P._TrMemo(a.work_dir, interval_s=iv,
                               push=lambda msg: store.push(a.work_dir, msg, timeout=MID_SAVE_TIMEOUT_S))
    try:
        out = _run_one_impl(P, a, st, build, result, sync)
        if drive_on:  # 最後まで終わった → ドライブの写しも消す（古い途中経過を次へ持ち越さない）
            if st == 'cpo':
                drive_mirror.clear(drive_mirror.CKPT)
            if st == 'gate':
                drive_mirror.clear(drive_mirror.MEMO)
        return out
    finally:
        if hasattr(P, '_FAST_SAVE'):
            P._FAST_SAVE = None
        if memo_on:
            try:
                P._TR_MEMO.flush()
            except Exception:  # noqa: BLE001
                pass
            P._TR_MEMO = None


def _run_one_impl(P, a, st, build, result, sync):
    if st == 'prepare':
        _preflight_audit(a.work_dir)
        P.prepare_reboot_v1_data(work_dir=a.work_dir, extract_dir=a.extract_dir, out_dir=a.out_dir)
        os.makedirs(build, exist_ok=True)
        for fn in _train_files(P, a.work_dir):
            shutil.copy2(os.path.join(a.out_dir, fn), os.path.join(build, fn))
        _write_manifest(a.work_dir, build)
        if sync:
            _push_done(a.work_dir, f'prepare({a.pipeline}): 学習データを更新')
    elif st == 'train':
        _check_manifest(a.work_dir, build, st)
        for fn in _train_files(P, a.work_dir):
            src = os.path.join(build, fn)
            if not os.path.isfile(src):
                raise RuntimeError(f'{fn} がありません。先に prepare を実行してください')
            shutil.copy2(src, os.path.join(a.out_dir, fn))
        P.train_reboot_v1(work_dir=a.work_dir, out_dir=a.out_dir)
        _write_rounds(a.work_dir, {'rounds': 0, 'history': []})  # 一から学習したら強化ラウンドの回数を数え直す
        shutil.rmtree(os.path.join(a.work_dir, ROUND_CKPT_PREFIX.rstrip('/')), ignore_errors=True)
        if sync:
            _push_done(a.work_dir, f'train({a.pipeline}): アダプターを更新', drop_prefixes=(ROUND_CKPT_PREFIX,))
    elif st == 'cpo':  # 強化ラウンド: いまの候補から Phase 3 CPO だけをやり直す（自己蒸留ペア・オンポリシー誤訳）
        _check_manifest(a.work_dir, build, 'train')
        for fn in _train_files(P, a.work_dir):
            src = os.path.join(build, fn)
            if not os.path.isfile(src):
                raise RuntimeError(f'{fn} がありません。先に prepare を実行してください')
            shutil.copy2(src, os.path.join(a.out_dir, fn))
        rd, _cfg = _read_rounds(a.work_dir), P._load_rules_cfg(a.work_dir)
        _sync_best_with_production(a.work_dir, rd, P)
        _restore_best_if_worse(a.work_dir, rd)
        _maybe_start_from_production(a.work_dir, rd, _cfg)
        _write_rounds(a.work_dir, rd)  # 途中で切れても、出発点の決まりを保管場所に残す
        result['start_strength'] = _weaken_start(a.work_dir, rd, _cfg)
        rd['rounds'] = int(rd.get('rounds', 0)) + 1
        if sync and hasattr(P, '_RoundCkpt'):
            # 保管場所と直接やり取りできる環境（Colab）: CPO の各回・自己蒸留のあとに途中保存を送る。
            # 切れても、次の実行は保存済みのところから続ける（Kaggle のノートブック内は --no-sync なので送らない）
            P._MID_SAVE = lambda msg: store.push(a.work_dir, msg, timeout=MID_SAVE_TIMEOUT_S)
        rep = P.train_reboot_v1(work_dir=a.work_dir, out_dir=a.out_dir, cpo_only=True) or {}
        P._MID_SAVE = None
        result['cpo_adopted'] = bool(rep.get('phase3_cpo_adopted'))
        result['opsd_adopted'] = bool(rep.get('phase3_opsd_adopted'))
        result['annealing_adopted'] = bool(rep.get('phase4_annealing_adopted'))
        result['cpo_round'] = rd['rounds']
        rd.setdefault('history', []).append({'round': rd['rounds'], 'cpo_status': rep.get('phase3_cpo_status'),
                                             'opsd': (rep.get('opsd') or {}).get('status'),
                                             'cpo_pairs': rep.get('cpo_pairs'), 'ts': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())})
        _write_rounds(a.work_dir, rd)
        if sync:
            _push_done(a.work_dir, f"cpo: 強化ラウンド {rd['rounds']}（{rep.get('phase3_cpo_status')}）", drop_prefixes=(ROUND_CKPT_PREFIX,))
    elif st == 'loop':
        _check_manifest(a.work_dir, build, st)
        for fn in _train_files(P, a.work_dir):  # Smart Loop も phase1/val を読む
            src = os.path.join(build, fn)
            if os.path.isfile(src) and not os.path.isfile(os.path.join(a.out_dir, fn)):
                shutil.copy2(src, os.path.join(a.out_dir, fn))
        P.run_smart_loop_and_triage(work_dir=a.work_dir, out_dir=a.out_dir)
        _print_loop_summary(a.work_dir)
        if sync:
            _push_done(a.work_dir, 'loop: 候補GGUF・ループ報告を更新')
    elif st == 'gate':
        _check_manifest(a.work_dir, build, st)
        rep = P.run_blind_statistical_gate_2000(work_dir=a.work_dir, out_dir=a.out_dir)
        _print_gate_summary(rep)
        promoted = bool(rep and rep.get('promoted'))
        result['promoted'] = promoted
        if hasattr(P, 'mine_distill_requests') and (P._load_rules_cfg(a.work_dir).get('distill') or {}).get('mine_after_gate', False):
            rd = _read_rounds(a.work_dir)
            try:  # 蒸留用の誤訳採取（学習用の原文のみ・数分）。失敗してもゲートの結果には影響させない
                result['distill_mine'] = P.mine_distill_requests(work_dir=a.work_dir, out_dir=a.out_dir,
                                                                 seed=2026121901 + 7919 * int(rd.get('rounds', 0)))
            except Exception as e:
                print(f'⚠️ 蒸留用の誤訳採取を省略: {type(e).__name__}: {e}')
            plan = None
            if promoted and hasattr(P, 'gate_round_score'):  # 合格した候補も最良として残す（承認を待つ間の次のラウンドはここから）
                _track_best(a.work_dir, rd, P.gate_round_score(rep), P)
                _write_rounds(a.work_dir, rd)
            if hasattr(P, 'plan_next_distill_round') and not promoted:
                try:
                    plan = P.plan_next_distill_round(work_dir=a.work_dir, rep=rep)
                    result['plan'] = {k: plan.get(k) for k in ('reasons', 'score', 'focus_domains', 'anchor_dirs', 'anchor_n')}
                    _track_best(a.work_dir, rd, plan.get('score'), P)
                    _write_rounds(a.work_dir, rd)
                except Exception as e:
                    print(f'⚠️ 次のラウンドの作戦づくりを省略: {type(e).__name__}: {e}')
            _record_collapse_signals(rd, result.get('distill_mine'), rep)
            _write_rounds(a.work_dir, rd)
            result['next_round'] = _want_next_round(P._load_rules_cfg(a.work_dir), rd, result.get('distill_mine'), promoted, plan)
        if getattr(P, '_TR_MEMO', None) is not None:
            P._TR_MEMO.new = []  # 判定まで終わった → 訳の控えは不要
        shutil.rmtree(os.path.join(a.work_dir, TR_MEMO_PREFIX.rstrip('/')), ignore_errors=True)
        if sync:
            _push_done(a.work_dir, f"gate: {'合格' if promoted else '見送り'}", allow_promote=a.allow_promote,
                       pending=promoted and not a.allow_promote, drop_prefixes=(TR_MEMO_PREFIX,))
    elif st == 'flores':  # v2: 外部 FLORES-200 だけを評価（Blind はやり直さない・本番は変えない）
        if not hasattr(P, 'run_flores_only'):
            raise SystemExit('このパイプラインには flores ステージがありません（v2 のみ）')
        rep = P.run_flores_only(work_dir=a.work_dir, out_dir=a.out_dir)
        result['flores'] = {k: rep[k] for k in ('delta_overall', 'delta_by_dir', 'guard_ok', 'promote_delta_reached', 'n')}
        if sync:
            _push_done(a.work_dir, f"flores: chrF++ 差分 {rep['delta_overall']:+.2f}")
    elif st == 'mine':  # 蒸留 1/2: 学習用の原文からモデルの誤訳を集める（GPU 推奨）
        result['distill_mine'] = P.mine_distill_requests(work_dir=a.work_dir, out_dir=a.out_dir)
        if sync:
            _push_done(a.work_dir, f"mine: 蒸留の依頼 {result['distill_mine']['requests']} 件")
    else:
        raise SystemExit(f'不明なステージ: {st}')


if __name__ == '__main__':
    raise SystemExit(main())
