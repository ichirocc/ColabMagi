"""Hugging Face Hub の private リポジトリと作業フォルダを同期する（Google Drive の代わり）。

- pull(): 必要なファイルだけを WORK_DIR に取得し、更新時刻(mtime)を復元する。
- push(): 成果物だけを書き戻す。書き戻すファイルの mtime を _mtimes.json に記録する。

mtime を保存する理由: パイプラインのセル5は「候補GGUFがアダプターより新しいか」を
os.path.getmtime で比べる（require_gguf_freshness）。HF からダウンロードしたファイルは
mtime がダウンロード時刻になるため、そのままだと判定が順不同になる。

トークンは環境変数 HF_TOKEN（Colab Secrets / GitHub Secrets / HF Jobs secrets から渡す）。
"""
from __future__ import annotations

import fnmatch
import json
import os
import shutil

MTIME_FILE = '_mtimes.json'

# パイプラインが work_dir から読むもの（reboot_v1_rules.json の pipeline / data_prep 節に対応）
PULL_PATTERNS = [
    'eval_benchmark_159.json',
    'eval_benchmark_2000.json',
    'care_*.jsonl',                  # priority_datasets_ordered + fix_bank_files + cpo_pairs_file + glob(care_*.jsonl)
    '*.zip',                         # check_environment が /content/magi_data へ展開
    'adapter_stage11_v5/*',          # baseline_adapter_candidates
    'adapter_stage10_v7/*',
    'adapter_reboot_v1/*',           # セル4/5 がセル3の出力を読む
    'adapter_production_current/*',  # セル5の比較対象（昇格後に作られる）
    'progress.json',
    'stage_scoreboard.tsv',
    'personal_lora.gguf',            # セル5で昇格時にバックアップを作るため
    'personal_lora_reboot_v1.gguf',
    'personal_lora_pre_reboot_v1_backup.gguf',
    'build/*',                       # prepare(CPU)→train(GPU) の受け渡し用
    MTIME_FILE,
]

# パイプラインが work_dir に書くもの
PUSH_PATTERNS = [
    'adapter_reboot_v1/*',
    'adapter_production_current/*',
    'personal_lora*.gguf',
    'progress.json',
    'loop_report_reboot_v1.json',
    'eval_reboot_v1.txt',
    'stage_scoreboard.tsv',
    'stat_eval_2000_reboot_v1.json',
    'stat_eval_2000_reboot_v1.md',
    'build/*',
]

# 本番に効くファイル。allow_promote=False のときは書き戻さない
PROMOTION_PATTERNS = [
    'personal_lora.gguf',
    'personal_lora_prev_prod_backup_*.gguf',
    'personal_lora_pre_reboot_v1_backup.gguf',
    'adapter_production_current/*',
]

IGNORE_PATTERNS = ['OLD_DELETE_*', '*/OLD_DELETE_*', '**/__pycache__/*', '.cache/*']


def _token() -> str:
    tok = os.environ.get('HF_TOKEN')
    if not tok:
        try:  # Colab
            from google.colab import userdata  # type: ignore
            tok = userdata.get('HF_TOKEN')
        except Exception:
            tok = None
    if not tok:
        raise RuntimeError('HF_TOKEN がありません（Colab: 左の🔑 Secrets に HF_TOKEN を登録し「ノートブックからのアクセス」をON）')
    return tok


def _repo() -> str:
    repo = os.environ.get('HF_REPO')
    if not repo:
        raise RuntimeError('HF_REPO（例: yourname/magi-translator-lora）が未設定です')
    return repo


def _match(rel: str, patterns) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def _walk(root: str):
    for d, _, files in os.walk(root):
        if os.sep + '.cache' in d or '__pycache__' in d:
            continue
        for fn in files:
            p = os.path.join(d, fn)
            yield os.path.relpath(p, root).replace(os.sep, '/'), p


def pull(work_dir: str, extra_patterns=()) -> None:
    """HF → work_dir。差分だけ取得（2回目以降は速い）。"""
    from huggingface_hub import snapshot_download

    os.makedirs(work_dir, exist_ok=True)
    snapshot_download(
        _repo(), repo_type='model', local_dir=work_dir, token=_token(),
        allow_patterns=PULL_PATTERNS + list(extra_patterns), ignore_patterns=IGNORE_PATTERNS,
    )
    mp = os.path.join(work_dir, MTIME_FILE)
    if os.path.isfile(mp):
        with open(mp, encoding='utf-8') as f:
            mt = json.load(f)
        for rel, t in mt.items():
            p = os.path.join(work_dir, rel)
            if os.path.isfile(p):
                os.utime(p, (t, t))
    print(f'⬇️ HF→{work_dir} 同期完了 ({_repo()})')


def push(work_dir: str, message: str, allow_promote: bool = False) -> None:
    """work_dir → HF。成果物だけを1コミットで書き戻す。"""
    from huggingface_hub import HfApi

    api = HfApi(token=_token())
    mp = os.path.join(work_dir, MTIME_FILE)
    mt = {}
    if os.path.isfile(mp):
        with open(mp, encoding='utf-8') as f:
            mt = json.load(f)
    allow = list(PUSH_PATTERNS) + ['personal_lora_prev_prod_backup_*.gguf']
    ignore = list(IGNORE_PATTERNS)
    if not allow_promote:
        ignore += PROMOTION_PATTERNS
    for rel, p in _walk(work_dir):
        if _match(rel, allow) and not _match(rel, ignore):
            mt[rel] = os.path.getmtime(p)
    with open(mp, 'w', encoding='utf-8') as f:
        json.dump(mt, f, ensure_ascii=False, indent=1, sort_keys=True)
    api.upload_folder(
        repo_id=_repo(), repo_type='model', folder_path=work_dir,
        allow_patterns=allow + [MTIME_FILE], ignore_patterns=ignore,
        commit_message=message,
    )
    if not allow_promote:
        print('🛡️ 本番ファイル(personal_lora.gguf 等)は書き戻していません（allow_promote=False）')
    print(f'⬆️ {work_dir}→HF 書き戻し完了: {message}')


def stage_pending_promotion(work_dir: str, message: str) -> None:
    """ゲート合格だが allow_promote=False のとき、本番ファイルを pending_promotion/ に置いて承認待ちにする。"""
    from huggingface_hub import HfApi

    HfApi(token=_token()).upload_folder(
        repo_id=_repo(), repo_type='model', folder_path=work_dir, path_in_repo='pending_promotion',
        allow_patterns=PROMOTION_PATTERNS, ignore_patterns=IGNORE_PATTERNS, commit_message=message,
    )
    print('⏸️ ゲート合格。本番反映は承認待ち（pending_promotion/）。Actions の promote を実行すると反映されます')


def promote_pending(work_dir: str, message: str) -> None:
    """pending_promotion/ の中身を本番の位置へ移す（承認後に1回だけ実行）。"""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=_token())
    tmp = os.path.join(work_dir, '_pending_dl')
    snapshot_download(_repo(), repo_type='model', local_dir=tmp, token=_token(), allow_patterns=['pending_promotion/*'])
    src = os.path.join(tmp, 'pending_promotion')
    if not os.path.isdir(src):
        raise RuntimeError('pending_promotion/ が空です（承認待ちの昇格はありません）')
    api.upload_folder(repo_id=_repo(), repo_type='model', folder_path=src, commit_message=message)
    api.delete_folder('pending_promotion', repo_id=_repo(), repo_type='model', commit_message='pending_promotion を削除')
    print('✅ 本番反映完了: personal_lora.gguf / adapter_production_current')


def push_code(repo_root: str, message: str) -> None:
    """GitHub の pipeline/ と runner/ を HF の code/ へ（Colab と HF Jobs が HF_TOKEN だけで動くように）。"""
    from huggingface_hub import HfApi

    pats = ['pipeline/*.py', 'pipeline/*.json', 'runner/*.py']
    HfApi(token=_token()).upload_folder(
        repo_id=_repo(), repo_type='model', folder_path=repo_root, path_in_repo='code',
        allow_patterns=pats, ignore_patterns=IGNORE_PATTERNS, delete_patterns=pats, commit_message=message,
    )
    print('⬆️ コードを HF の code/ へ反映')


def pull_code(dest: str) -> None:
    """HF の code/ → dest（dest/pipeline, dest/runner ができる）。"""
    from huggingface_hub import snapshot_download

    tmp = dest.rstrip('/') + '_dl'
    snapshot_download(_repo(), repo_type='model', local_dir=tmp, token=_token(), allow_patterns=['code/*'])
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    shutil.copytree(os.path.join(tmp, 'code'), dest)
    print(f'⬇️ コード取得完了: {dest}')


if __name__ == '__main__':  # Actions から: python runner/hfsync.py push-code "msg" / promote "msg"
    import sys
    cmd, msg = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else cmd)
    if cmd == 'push-code':
        push_code(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), msg)
    elif cmd == 'promote':
        promote_pending('/tmp/magi/promote', msg)
    else:
        raise SystemExit(f'不明なコマンド: {cmd}')
