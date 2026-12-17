# ColabMagi — MAGI 翻訳 LoRA（reboot_v1）パイプライン

Google Drive を使わずに、Colab / GitHub Actions / Hugging Face Jobs のどれからでも同じパイプラインを動かすためのリポジトリ。

| 置き場所 | 中身 |
|---|---|
| このリポジトリ (GitHub) | `pipeline/`（reboot_v1_pipeline.py, reboot_v1_rules.json）, `runner/`（HF 同期・ステージ実行）, `notebooks/`, Actions |
| Hugging Face Hub の private リポジトリ（`HF_REPO`） | ベンチマーク, care_*.jsonl, ZIP, アダプター, GGUF, progress.json, レポート, `build/`（学習データ）, `code/`（main のコピー） |

## 実行方法

| ステージ | 内容 | どこで |
|---|---|---|
| 机上検証 | 構文・統計関数・rules の正規表現・同期対象の漏れ・本番保護 | Actions「机上検証」（push/PR で自動、CPU） |
| prepare（セル2） | 33,333件コーパス構築 | Actions「データ準備（CPU）」 |
| train / loop / gate（セル3〜5） | 学習・Smart Loop・GGUF・Blind 1,841問ゲート | Actions「GPUステージ（HF Jobs）」→ HF Jobs の GPU |
| 本番反映 | ゲート合格分の personal_lora.gguf を反映 | Actions「本番反映（承認）」 |
| 手動 | セル1〜5 | `notebooks/reboot_v1_colab.ipynb`（Colab、HF_TOKEN だけ） |

ローカル: `HF_TOKEN=... HF_REPO=... python runner/run_stage.py --stage prepare`

## 設定（1回だけ）

- GitHub: Settings → Secrets and variables → Actions → Secret `HF_TOKEN`、Variable `HF_REPO`
- GitHub: Settings → Environments → `production` に Required reviewers（自分）
- Colab: 🔑 シークレットに `HF_TOKEN`（ノートブックからのアクセス ON）
- HF Jobs を使う場合: https://huggingface.co/settings/billing でクレジットを入れる
