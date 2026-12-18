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
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402

GPU_STAGES = {'train', 'loop', 'gate', 'flores'}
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
    return 0


def _run_one(P, a, st, build, result, sync):
    if st == 'prepare':
        P.prepare_reboot_v1_data(work_dir=a.work_dir, extract_dir=a.extract_dir, out_dir=a.out_dir)
        os.makedirs(build, exist_ok=True)
        for fn in _train_files(P, a.work_dir):
            shutil.copy2(os.path.join(a.out_dir, fn), os.path.join(build, fn))
        _write_manifest(a.work_dir, build)
        if sync:
            store.push(a.work_dir, f'prepare({a.pipeline}): 学習データを更新')
    elif st == 'train':
        _check_manifest(a.work_dir, build, st)
        for fn in _train_files(P, a.work_dir):
            src = os.path.join(build, fn)
            if not os.path.isfile(src):
                raise RuntimeError(f'{fn} がありません。先に prepare を実行してください')
            shutil.copy2(src, os.path.join(a.out_dir, fn))
        P.train_reboot_v1(work_dir=a.work_dir, out_dir=a.out_dir)
        if sync:
            store.push(a.work_dir, f'train({a.pipeline}): アダプターを更新')
    elif st == 'loop':
        _check_manifest(a.work_dir, build, st)
        for fn in _train_files(P, a.work_dir):  # Smart Loop も phase1/val を読む
            src = os.path.join(build, fn)
            if os.path.isfile(src) and not os.path.isfile(os.path.join(a.out_dir, fn)):
                shutil.copy2(src, os.path.join(a.out_dir, fn))
        P.run_smart_loop_and_triage(work_dir=a.work_dir, out_dir=a.out_dir)
        if sync:
            store.push(a.work_dir, 'loop: 候補GGUF・ループ報告を更新')
    elif st == 'gate':
        _check_manifest(a.work_dir, build, st)
        rep = P.run_blind_statistical_gate_2000(work_dir=a.work_dir, out_dir=a.out_dir)
        promoted = bool(rep and rep.get('promoted'))
        result['promoted'] = promoted
        if sync:
            store.push(a.work_dir, f"gate: {'合格' if promoted else '見送り'}", allow_promote=a.allow_promote,
                       pending=promoted and not a.allow_promote)
    elif st == 'flores':  # v2: 外部 FLORES-200 だけを評価（Blind はやり直さない・本番は変えない）
        if not hasattr(P, 'run_flores_only'):
            raise SystemExit('このパイプラインには flores ステージがありません（v2 のみ）')
        rep = P.run_flores_only(work_dir=a.work_dir, out_dir=a.out_dir)
        result['flores'] = {k: rep[k] for k in ('delta_overall', 'delta_by_dir', 'guard_ok', 'promote_delta_reached', 'n')}
        if sync:
            store.push(a.work_dir, f"flores: chrF++ 差分 {rep['delta_overall']:+.2f}")
    else:
        raise SystemExit(f'不明なステージ: {st}')


if __name__ == '__main__':
    raise SystemExit(main())
