"""Kaggle の private データセットを作業フォルダの保管場所として使う（Google Drive / HF の代わり）。

保管の形: データセット `<KAGGLE_USERNAME>/magi-store` に `store.pack` を1つだけ置く。
  - 中身は tar（データ・アダプター・GGUF・progress.json など）。更新時刻(mtime)も tar に入るので、
    セル5の GGUF 鮮度判定（候補GGUFがアダプターより新しいか）がそのまま成り立つ。
  - 拡張子を .tar にしないのは、Kaggle がアップロードされたアーカイブを自動展開するのを避けるため。
  - 更新のたびにデータセットの新しいバージョンになる（古いバージョンはロールバック用に残る）。

  pull(work)                    : magi-store → work（作業フォルダ）
  push(work, msg, allow_promote): work の成果物を magi-store の新しいバージョンとして保存
                                  allow_promote=False のとき本番ファイルは前のバージョンのまま。
                                  pending=True ならゲート合格分を pending_promotion/ に置く（承認待ち）
  promote(work, msg)            : pending_promotion/ を本番の位置へ移す（承認後に1回だけ）

認証: 環境変数 KAGGLE_API_TOKEN（GitHub Secrets / Colab シークレット）と KAGGLE_USERNAME。
"""
from __future__ import annotations

import fnmatch
import io
import json
import os
import shutil
import subprocess
import tarfile

PACK = 'store.pack'
SLUG = 'magi-store'

# パイプラインが work_dir から読むもの（reboot_v1/v2_rules.json の pipeline / data_prep 節に対応）
PULL_PATTERNS = [
    'eval_benchmark_159.json',
    'eval_benchmark_2000.json',
    'eval_benchmark_care_ref_*.jsonl',  # 介護の正解訳つき難問 CareRef-200（ゲートの参考指標・学習から隔離）
    'care_*.jsonl',                  # priority_datasets_ordered + fix_bank_files + cpo_pairs_file + glob(care_*.jsonl)
    'reboot_v2_*.jsonl',             # v2: care_core / cpo_pairs
    'reboot_v4_*.jsonl',             # Drive v4: 用語集つき対訳（glossary_train）・Annealing 用の実対訳
    'pivot_human_*.jsonl',           # 英語を軸に突き合わせた公開の人訳（ALT 日越・SMOL 日ネ, CC BY 4.0）。仕上げに少量混ぜる
    'human_phrases_*.jsonl',         # アプリの会話集（オーナーの定型文・教材の日ネ対訳）。仕上げに回ごとに続きを混ぜる
    'eval_benchmark_fresh_judge.jsonl',  # まっさらな問題（参考表示だけ。学習・採取から隔離）
    'eval_benchmark_new_main.jsonl',  # 主な判定の新しい問題（学習・採取から隔離）
    'fresh_judge_cache.json',
    'new_main_cache.json',
    'eval_benchmark_glossary_*.jsonl',  # Drive v4: 用語集つき 50 問（Quad-Gate・学習から隔離）
    'glossary50_cache.json',         # Glossary-50 の訳（同じアダプターなら再利用）
    'eval_benchmark_field_regression*.jsonl',  # Drive v4: 現場回帰 FieldReg-48（Penta-Gate・学習から隔離）
    'field_reg_cache.json',
    'semantic_cache.json',           # COMET・判定役 LLM の結果（同じ訳なら再利用）
    '*.jsonl.gz',                    # v2: legacy_cleaned / external_bench_*（FLORES-200 など。CPO のリーク隔離にも使う）
    '*.zip',                         # check_environment が展開
    'adapter_stage11_v5/*',          # baseline_adapter_candidates
    'adapter_stage10_v7/*',
    'adapter_reboot_v1/*',           # セル4/5 がセル3の出力を読む
    'adapter_reboot_v2/*',
    'adapter_reboot_v2_best/*',      # 強化ラウンドで判定がいちばん良かった候補
    'adapter_reboot_v2_phase1/*',    # 前回の Phase 1（データと設定がほぼ同じなら使い回して約 2 時間短縮）
    'phase1_cache.json',
    'adapter_production_current/*',  # セル5の比較対象（昇格後に作られる）
    'progress.json',
    'stage_scoreboard.tsv',
    'personal_lora.gguf',            # セル5で昇格時にバックアップを作るため
    'personal_lora_reboot_v1.gguf',
    'personal_lora_reboot_v2.gguf',
    'personal_lora_pre_reboot_v1_backup.gguf',
    'build/*',                       # prepare(CPU)→train(GPU) の受け渡し用
    'resume/*',                      # Kaggle の時間上限で一時停止した学習のチェックポイント（次回再開用）
    'round_ckpt/*',                  # 強化ラウンド（cpo）の途中保存。Colab が途中で切れても続きから再開するため
    'tr_memo/*',                     # 訳の控え。Colab が訳の途中（誤訳採取・改善ループ・判定）で切れても続きから
    'magi_flags/*',                  # fp16 が不安定だった印（NO_FP16）など
    'flores_cache.json',             # v2 ゲート: 同じアダプターの FLORES-200 スコアを再利用
    'gen_cache/*',                   # v2 ゲート: 同じアダプターの 2000問の訳を再利用（本番ぶんの推論を省く）
    'distill_*',                     # アクティブ蒸留: 依頼(distill_requests)・合格分(distill_sft/cpo_gemini)・報告。Drive 同期では消さない
]

# パイプラインが work_dir に書くもの
PUSH_PATTERNS = [
    'adapter_reboot_v1/*',
    'adapter_reboot_v2/*',
    'adapter_reboot_v2_best/*',
    'adapter_reboot_v2_phase1/*',
    'phase1_cache.json',
    'adapter_production_current/*',
    'personal_lora*.gguf',
    'progress.json',
    'loop_report_reboot_v*.json',
    'eval_reboot_v*.txt',
    'stage_scoreboard.tsv',
    'stat_eval_2000_reboot_v*.json',
    'stat_eval_2000_reboot_v*.md',
    'build/*',
    'resume/*',
    'round_ckpt/*',
    'tr_memo/*',
    'magi_flags/*',
    'flores_cache.json',
    'gen_cache/*',
    'flores_eval_reboot_v*.json',
    'flores_eval_reboot_v*.md',
    'distill_*',
    'care_ref_cache.json',           # CareRef-200 の訳（同じアダプターなら再利用）
    'care_ref_anchor*.json',         # 累積の低下を見る固定の比較相手（昇格前の本番の訳。表示専用。プロンプトの形ごとに 1 つ）
    'glossary50_cache.json',
    'field_reg_cache.json',
    'semantic_cache.json',           # COMET・判定役 LLM の結果（同じ訳なら再利用）
    'stat_eval_care_ref_outputs_*.json',
    'stat_eval_semantic_*.json',
    'stat_eval_weak_area_*.json',   # 弱点評価（本番の弱い分野）の点と訳
    'weak_area_cache.json',
    'stat_eval_fresh_*.json',       # まっさらな問題の集計（文と訳は入れない）
    'fresh_judge_cache.json',
    'new_main_cache.json',
    'stat_eval_rescore*',
    'logs/*',                        # Kaggle の実行ログ全体（Actions には末尾しか出ないため）
]

# 本番に効くファイル。allow_promote=False のときは前のバージョンのまま
PROMOTION_PATTERNS = [
    'personal_lora.gguf',
    'personal_lora_prev_prod_backup_*.gguf',
    'personal_lora_pre_reboot_v1_backup.gguf',
    'adapter_production_current/*',
]

# 学習データ（build/）を作り直さなくてよい追加ファイル。Phase 3 が実行時に直接読む（Claude 作成の強化学習ペア）。
# SOURCE_PATTERNS に無い名前は取り込み時に黙って捨てられるので、届けるファイルは必ずどちらかに載せる
SIDE_PATTERNS = ['distill_cpo_claude.jsonl', 'distill_cpo_mined.jsonl', 'eval_benchmark_field_regression_weak.jsonl', 'pivot_human_*.jsonl',
                 'human_phrases_*.jsonl', 'eval_benchmark_fresh_judge.jsonl', 'eval_benchmark_new_main.jsonl', 'care_ref_anchor_*.json',  # 弱点評価と累積の比較相手は判定の参考だけ（prepare のやり直し不要）
                 'draw_sources.jsonl',  # 自分の訳を何通りも作らせる学習用の文（tools/phone_gap_cpu.py の draw）
                 'ask_words.jsonl',  # 弱点を探すために訳させる文（同じく ask）
                 'app_path_rows.jsonl', 'own_kept_rows.jsonl',  # runner/tpu_train.py の helped の材料と、学習のあとも訳を変えたくない自作の文
                 'adapter_try_*.safetensors']  # 手元で少しだけ学ばせた重み（GitHub で測る・判定にかけるための置き場。本番ではない。要らなくなったら空のファイルを送って上書きする）

IGNORE_PATTERNS = ['OLD_DELETE_*', '*/OLD_DELETE_*', '*__pycache__*', '.cache/*', '_store/*']
# 保管場所に残すもの。届ける名前（SIDE_PATTERNS）がここに無いと、詰めるときに黙って捨てられる → 必ず全部入れる
KEEP_PATTERNS = PULL_PATTERNS + PUSH_PATTERNS + SIDE_PATTERNS + ['reboot_v*_rules.json', 'pending_promotion/*', 'lab_report.tar.gz']


def _match(rel: str, patterns) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def _walk(root: str):
    for d, _, files in os.walk(root):
        for fn in files:
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, root).replace(os.sep, '/')
            if not _match(rel, IGNORE_PATTERNS):
                yield rel, p


def _dataset() -> str:
    user = os.environ.get('KAGGLE_USERNAME')
    if not user:
        try:  # Colab
            from google.colab import userdata  # type: ignore
            user = userdata.get('KAGGLE_USERNAME')
        except Exception:
            user = None
    if not user:
        raise RuntimeError('KAGGLE_USERNAME が未設定です')
    return f'{user}/{SLUG}'


def _kaggle(*args: str, timeout: float | None = None) -> str:
    if not os.environ.get('KAGGLE_API_TOKEN'):
        try:  # Colab: シークレットから読む（画面には出さない）
            from google.colab import userdata  # type: ignore
            os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')
        except Exception:
            pass
    if not os.environ.get('KAGGLE_API_TOKEN') and not os.environ.get('KAGGLE_KEY'):
        raise RuntimeError('KAGGLE_API_TOKEN がありません（Colab: 🔑シークレットに登録し「ノートブックからのアクセス」をON）')
    try:
        r = subprocess.run(['kaggle', *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f'kaggle {args[0]} {args[1] if len(args) > 1 else ""} が {timeout:g} 秒で終わりませんでした') from None
    if r.returncode != 0:
        raise RuntimeError(f'kaggle {args[0]} {args[1] if len(args) > 1 else ""} 失敗: {r.stdout[-800:]} {r.stderr[-800:]}')
    return r.stdout


def _side(work: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(work)), '_store')


def wait_ready(max_s: int = 900, sleep=None) -> bool:
    """直前に保存した新しいバージョンが使えるようになるまで待つ。
    待たずに取ると 1 つ前のバージョンが届き、直前のステージの成果（学習した重みなど）を古い中身で上書きしてしまう
    （2026-12-20 Colab の連続実行で発生: cpo の結果が loop の取得で消えた）。状態が読めないときは待たずに進む。"""
    import time
    sleep = sleep or time.sleep
    t0 = time.time()
    while True:
        try:
            st = _kaggle('datasets', 'status', _dataset()).strip().lower()
        except RuntimeError as e:
            print(f'ℹ️ 保管場所の状態を読めません（待たずに進みます）: {str(e)[:120]}')
            return False
        if 'ready' in st:
            return True
        if not st:  # 状態が空（読めない）→ 待たずに進む
            return False
        if time.time() - t0 > max_s:
            raise RuntimeError(f'保管場所の新しいバージョンが {max_s} 秒たっても使えません（状態: {st[:80]}）。少し待ってからやり直してください')
        print(f'⏳ 保管場所の新しいバージョンの準備待ち（{st[:40]}）', flush=True)
        sleep(15)


GEN_FILE = 'magi_flags/store_gen.json'  # 保存のたびに書く通し印。取り出した中身が「自分が最後に保存した版」かを見分ける
GEN_WAIT_S = 600                        # 1 つ前の版が届いたとき、新しい版が届くまで待つ上限


def _last_gen_path(work: str) -> str:
    return os.path.abspath(work).rstrip('/') + '.lastgen.json'


def _read_gen(path: str) -> dict:
    try:
        return json.load(open(path, encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _pack_gen(pack: str) -> dict:
    try:
        with tarfile.open(pack) as t:
            f = t.extractfile(GEN_FILE)
            return json.load(f) if f else {}
    except (KeyError, OSError, ValueError, tarfile.TarError):
        return {}


def is_stale(pulled: dict, last: dict) -> bool:
    """取り出した版が、この場所から最後に保存した版より古いか。印が無い・別の場所からの新しい保存は古くない。"""
    if not last or not last.get('ts'):
        return False
    if pulled.get('gen') == last.get('gen'):
        return False
    return float(pulled.get('ts') or 0) < float(last['ts'])


def pull(work: str, sleep=None) -> None:
    """magi-store の最新バージョン → work。
    [2026-12-21] 保存の直後は、状態が ready でも 1 つ前の版が届くことがある（実測: loop の保存の直後に gate が取り出して、
    loop の成果と再開の印が cpo 終了時の中身に戻り、以後の保存でその古い中身が上書きされた）。保存のたびに通し印を入れ、
    自分が最後に保存した版より古い中身が届いたら、新しい版が届くまで取り直す。届かなければ止める（古い中身で進めない）。"""
    import time
    sleep = sleep or time.sleep
    last = _read_gen(_last_gen_path(work))
    t0 = time.time()
    while True:
        pack = _download_pack(work)
        got = _pack_gen(pack)
        if not is_stale(got, last):
            break
        if time.time() - t0 > GEN_WAIT_S:
            raise RuntimeError(f'保管場所から 1 つ前の版しか届きません（{GEN_WAIT_S} 秒待ちました）。古い中身で進めると直前のステージの成果が消えるので止めます。少し待ってからやり直してください')
        print('⏳ 保管場所から 1 つ前の版が届きました。新しい版が届くまで取り直します', flush=True)
        sleep(20)
    os.makedirs(work, exist_ok=True)
    with tarfile.open(pack) as t:
        t.extractall(work)  # mtime も復元される
    print(f'⬇️ {_dataset()} → {work}')
    _drop_stale_pending(work)


def _approval() -> dict:
    """tools/approved_promotion.json: 本人が認めたファイルの sha256 と、入れ替えないと決めた候補（refused）。"""
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'approved_promotion.json'), encoding='utf-8') as f:
        return json.load(f)


def _stale_pending(work: str, refused: list | None = None) -> bool:
    """承認待ちの候補が、いまの本番と同じ中身（= すでに反映済みの残り）か、入れ替えないと決めた候補か。"""
    a, b = os.path.join(work, 'pending_promotion', 'personal_lora.gguf'), os.path.join(work, 'personal_lora.gguf')
    if not os.path.isfile(a):
        return False
    if refused is None:
        refused = [x['sha256'] for x in _approval().get('refused', [])]
    return _sha(a) in refused or (os.path.isfile(b) and os.path.getsize(a) == os.path.getsize(b) and _sha(a) == _sha(b))


def _drop_stale_pending(work: str) -> None:
    """[2026-12-22] 反映済みの承認待ち（pending_promotion/）が残っていたら消す。
    実測: 本番反映のあと、同じ Colab のランタイムに残っていた pending_promotion/ が次の保存で保管場所に戻った。
    中身は本番と同じなので害は無いが、「承認待ちがある」と誤って読めるので、取り出しのたびに確かめて消し、次の保存でも落とす。"""
    flag = os.path.join(_side(work), 'drop_pending')
    if _stale_pending(work):
        shutil.rmtree(os.path.join(work, 'pending_promotion'), ignore_errors=True)
        open(flag, 'w').close()
        print('🧹 反映済み、または入れ替えないと決めた承認待ち（pending_promotion/）が残っていたので消しました', flush=True)


def _download_pack(work: str) -> str:
    side = _side(work)
    shutil.rmtree(side, ignore_errors=True)
    os.makedirs(side, exist_ok=True)
    wait_ready()
    # データセット全体の zip ダウンロードは新しいバージョン直後に 404 になることがあるため、ファイル単位で取る
    _kaggle('datasets', 'download', _dataset(), '-f', PACK, '-p', side, '-o', '-q')
    pack = os.path.join(side, PACK)
    if not os.path.isfile(pack):  # 大きいファイルは zip で届くことがある
        import zipfile
        for z in [f for f in os.listdir(side) if f.endswith('.zip')]:
            with zipfile.ZipFile(os.path.join(side, z)) as zf:
                zf.extractall(side)
            os.remove(os.path.join(side, z))
    if not os.path.isfile(pack):
        raise RuntimeError(f'{PACK} がデータセットにありません（移行ノートブックを先に実行）')
    return pack


def _build_pack(work: str, prev_pack: str | None, out_pack: str, allow_promote: bool, pending: bool,
                drop_prefixes=(), replace_prefixes=(), mirror_prefixes=()) -> list[str]:
    """前のバージョンと work を合わせて新しい store.pack を作る。
    drop_prefixes: 新しい版から消す / replace_prefixes: 前の版の中身は使わず work の中身だけにする（古い再開データを残さない）
    mirror_prefixes: 本番ファイルでも work の中身を使う（Drive にある現行本番の写しを取り込むときだけ。昇格ではない）"""
    prev = tarfile.open(prev_pack) if prev_pack and os.path.isfile(prev_pack) else None
    prev_names = {m.name: m for m in prev.getmembers() if m.isfile()} if prev else {}
    work_files = dict(_walk(work))
    added = []
    with tarfile.open(out_pack, 'w') as out:
        names = sorted(set(prev_names) | {r for r in work_files if _match(r, KEEP_PATTERNS)})
        # pending のときは、下で今回の候補を置くので前の候補は写さない（[2026-12-25] 同じ名前が 2 つ入り、読み方によっては前の候補が出てきた）
        _drop_pend = pending or os.path.isfile(os.path.join(_side(work), 'drop_pending'))
        for rel in names:
            if any(rel.startswith(p) for p in drop_prefixes):
                continue
            if _drop_pend and rel.startswith('pending_promotion/'):
                continue
            if rel not in work_files and any(rel.startswith(p) for p in replace_prefixes):
                continue
            mirrored = any(rel.startswith(p) for p in mirror_prefixes)
            use_prev = rel not in work_files or (_match(rel, PROMOTION_PATTERNS) and not allow_promote and not mirrored)
            if use_prev:
                if rel in prev_names:
                    m = prev_names[rel]
                    out.addfile(m, prev.extractfile(m))
            else:
                out.add(work_files[rel], arcname=rel)
                added.append(rel)
        if pending:  # ゲート合格・未承認: 本番候補を pending_promotion/ に置く
            for rel, p in work_files.items():
                if _match(rel, PROMOTION_PATTERNS):
                    out.add(p, arcname=f'pending_promotion/{rel}')
    if prev:
        prev.close()
    return added


def push(work: str, message: str, allow_promote: bool = False, pending: bool = False, drop_prefixes=(),
         replace_prefixes=(), mirror_prefixes=(), timeout: float | None = None, must=()) -> None:
    """work → magi-store の新しいバージョン。timeout（秒）を渡すと、送信がそれ以上かかったら RuntimeError にする
    （学習の途中保存用: 送信が固まっても学習を止めない）。must: 必ず入っていなければならないファイル（無ければ送る前に止める）。"""
    import time
    import uuid
    side = _side(work)
    dist = os.path.join(side, 'dist')
    shutil.rmtree(dist, ignore_errors=True)
    os.makedirs(dist)
    gen = {'gen': uuid.uuid4().hex, 'ts': time.time()}
    os.makedirs(os.path.join(work, 'magi_flags'), exist_ok=True)
    with open(os.path.join(work, GEN_FILE), 'w', encoding='utf-8') as f:
        json.dump(gen, f)
    packed = _build_pack(work, os.path.join(side, PACK), os.path.join(dist, PACK), allow_promote, pending, drop_prefixes,
                         replace_prefixes, mirror_prefixes)
    lost = sorted(set(must) - set(packed))
    if lost:
        raise RuntimeError(f'保管場所に入らないファイルがあります（KEEP_PATTERNS に無い名前）: {lost}')
    with open(os.path.join(dist, 'dataset-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({'title': SLUG, 'id': _dataset(), 'licenses': [{'name': 'other'}]}, f)
    try:  # 直前のバージョンが処理中だと新しいバージョンを受け付けないことがある → 準備完了を待ってから保存
        wait_ready()
    except RuntimeError as e:
        print(f'ℹ️ {e} → そのまま保存を試します')
    _kaggle('datasets', 'version', '-p', dist, '-m', message[:200], '-q', **({'timeout': timeout} if timeout else {}))
    shutil.copy2(os.path.join(dist, PACK), os.path.join(side, PACK))  # 次の push の基準
    with open(_last_gen_path(work), 'w', encoding='utf-8') as f:  # 次の pull が「これより古い版」を見分ける
        json.dump(gen, f)
    if not allow_promote:
        print('🛡️ 本番ファイル(personal_lora.gguf 等)は前のバージョンのまま（allow_promote=False）')
    if pending:
        print('⏸️ ゲート合格。本番反映は承認待ち（pending_promotion/）')
    print(f'⬆️ {work} → {_dataset()}: {message}')


def promote(work: str, message: str, approved: str | None = None) -> None:
    """pending_promotion/ の中身を本番の位置へ移す（承認後に1回だけ）。
    approved = 本人が認めた personal_lora.gguf の sha256。違うファイルが待っていたら反映しない（合格しても入れ替えないと決めた候補が残るため）。"""
    pull(work)
    pend = os.path.join(work, 'pending_promotion')
    if not os.path.isdir(pend):
        raise RuntimeError('pending_promotion/ がありません（承認待ちの昇格はありません）')
    if approved is not None:
        waiting = _sha(os.path.join(pend, 'personal_lora.gguf'))
        if waiting != approved:
            raise RuntimeError(f'承認されていない候補です（待っている {waiting} / 承認された {approved}）。本人の承認のあと tools/approved_promotion.json を書きかえてください')
    for rel, p in list(_walk(pend)):
        dst = os.path.join(work, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
    shutil.rmtree(pend)
    # pending を消すため、前のバージョンを基準にせず work 全体から作り直す
    os.remove(os.path.join(_side(work), PACK))
    push(work, message, allow_promote=True)
    print('✅ 本番反映完了: personal_lora.gguf / adapter_production_current')


def create_from_folder(src: str, message: str = 'Drive から移行') -> None:
    """移行用: Drive の MagiTranslator_LoRA から必要なファイルだけで magi-store を新規作成（private）。"""
    work = os.path.join('/tmp', 'magi_migrate', 'work')
    side = _side(work)
    shutil.rmtree(os.path.dirname(work), ignore_errors=True)
    dist = os.path.join(side, 'dist')
    os.makedirs(dist)
    n = 0
    with tarfile.open(os.path.join(dist, PACK), 'w') as out:
        for rel, p in sorted(_walk(src)):
            if _match(rel, PULL_PATTERNS):
                out.add(p, arcname=rel)
                n += 1
    with open(os.path.join(dist, 'dataset-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({'title': SLUG, 'id': _dataset(), 'licenses': [{'name': 'other'}]}, f)
    size = os.path.getsize(os.path.join(dist, PACK)) / 1e6
    print(f'📦 {n} ファイル / {size:.1f} MB')
    _kaggle('datasets', 'create', '-p', dist, '-q')  # 既定で private
    print(f'✅ 作成: https://www.kaggle.com/datasets/{_dataset()}')


SOURCE_PATTERNS = ['care_*.jsonl', 'eval_benchmark_care_ref_*.jsonl', 'eval_benchmark_glossary_*.jsonl', 'eval_benchmark_field_regression*.jsonl', 'reboot_v2_*.jsonl', 'reboot_v4_*.jsonl', '*.jsonl.gz', 'eval_benchmark_159.json', 'eval_benchmark_2000.json',
                   '*.zip', 'adapter_production_current/*']
# Drive の現行本番アダプター。ゲートの比較相手（Colab と同じ条件にする）。本番ファイル扱いだが Drive の写しなのでそのまま取り込む
MIRROR_PREFIXES = ('adapter_production_current/',)


def _sha(p: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sync_from_folder(src: str, apply: bool = False, work: str = '/tmp/magi_sync/work', remove_missing: bool = True) -> dict:
    """Drive の元データ（care_*.jsonl・ベンチマーク・zip）を magi-store と比べ、違いがあれば取り込む。
    apply=False なら違いを表示するだけ。取り込むときは学習データ（build/）と再開データ（resume/）も消す
    （元データが変わったので prepare からやり直す必要があるため）。Drive は読むだけ。
    remove_missing=False: src に無いファイルは消さない（一部のファイルだけを届けるとき。kaggle-status.yml upload_drop）"""
    pull(work)
    _pats = SOURCE_PATTERNS + SIDE_PATTERNS
    have = {r: p for r, p in _walk(work) if _match(r, _pats)}
    ignored = sorted(r for r, _ in _walk(src) if not _match(r, _pats))
    if ignored:
        print(f'⚠️ 取り込み対象外の名前（無視）: {len(ignored)}', *[f'\n  {x}' for x in ignored])
    drive = {r: p for r, p in _walk(src) if _match(r, _pats)
             and ('/' not in r or r.startswith(MIRROR_PREFIXES)) and not _match(r, ['*OLD_DELETE_*'])}
    diff = {'changed': sorted(r for r in drive if r in have and _sha(drive[r]) != _sha(have[r])),
            'added': sorted(r for r in drive if r not in have),
            'removed': sorted(r for r in have if r not in drive) if remove_missing else []}
    for k, v in diff.items():
        print(f'{k}: {len(v)}', *[f'\n  {x}' for x in v])
    if not apply or not any(diff.values()):
        print('（取り込みなし）' if apply else '（確認のみ。取り込むには apply=True）')
        return diff
    for r in diff['changed'] + diff['added']:
        os.makedirs(os.path.dirname(os.path.join(work, r)), exist_ok=True)
        shutil.copy2(drive[r], os.path.join(work, r))  # mtime も Drive のまま
    for r in diff['removed']:
        os.remove(have[r])
    n = len(diff['changed']) + len(diff['added']) + len(diff['removed'])
    if all(_match(r, SIDE_PATTERNS) for v in diff.values() for r in v):
        # 追加ファイルだけ: 学習データも再開データもそのまま（prepare のやり直し不要）
        push(work, f'追加ファイルを取り込み（{n} ファイル）', drop_prefixes=tuple(diff['removed']),
             mirror_prefixes=MIRROR_PREFIXES, must=diff['changed'] + diff['added'])
        return diff
    for d in ('build', 'resume'):
        shutil.rmtree(os.path.join(work, d), ignore_errors=True)
    push(work, f'Drive の元データを取り込み（{n} ファイル）。prepare からやり直し',
         drop_prefixes=tuple(diff['removed']) + ('build/', 'resume/'), mirror_prefixes=MIRROR_PREFIXES,
         must=diff['changed'] + diff['added'])
    return diff


if __name__ == '__main__':  # Actions から: python runner/store.py promote "msg"
    import sys
    cmd = sys.argv[1]
    if cmd == 'promote':
        promote('/tmp/magi/work', sys.argv[2] if len(sys.argv) > 2 else 'promote', approved=_approval()['sha256'])
    else:
        raise SystemExit(f'不明なコマンド: {cmd}')
