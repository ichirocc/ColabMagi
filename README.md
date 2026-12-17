# ColabMagi — MAGI 翻訳 LoRA（reboot_v1）パイプライン

Google Drive も Hugging Face も使わずに、GitHub Actions（＋Kaggle の無料GPU）または Colab から同じパイプラインを動かすためのリポジトリ。費用はかからない。

| 置き場所 | 中身 |
|---|---|
| このリポジトリ (GitHub, public) | `pipeline/`（reboot_v1_pipeline.py, reboot_v1_rules.json）, `runner/`（保管場所との同期・ステージ実行）, `notebooks/`, Actions |
| Kaggle の private データセット `<KAGGLE_USERNAME>/magi-store` | `store.pack` 1ファイル（tar）: ベンチマーク, care_*.jsonl, ZIP, アダプター, GGUF, progress.json, レポート, `build/`（学習データ）。保存のたびに新しいバージョン |

`store.pack` の拡張子を .tar にしていないのは、Kaggle がアップロードされたアーカイブを自動展開するのを避けるため。

## 実行方法

| ステージ | 内容 | どこで |
|---|---|---|
| 机上検証 | 構文・統計関数・rules の正規表現・同期対象の漏れ・本番保護・Kaggle 受け渡し | Actions「机上検証」（push/PR で自動） |
| prepare（セル2） | 33,333件コーパス構築 | Actions「データ準備（CPU）」 |
| train / loop / gate（セル3〜5） | 学習・Smart Loop・GGUF・Blind 1,841問ゲート | Actions「GPUステージ（Kaggle 無料GPU）」→ Kaggle T4（週約30時間・1回12時間まで）。待ちきれなかったら「Kaggle 結果の回収」 |
| 本番反映 | ゲート合格分の personal_lora.gguf を反映 | Actions「本番反映（承認）」 |
| 手動 | セル1〜5 | `notebooks/reboot_v1_colab.ipynb`（Colab） |

ローカル: `KAGGLE_API_TOKEN=... KAGGLE_USERNAME=... python runner/run_stage.py --stage prepare`

## 設定（1回だけ）

- Kaggle: 電話番号認証（GPU とインターネットに必要）→ Settings → API → Create New Token（`KGAT_...`）
- GitHub: Settings → Secrets and variables → Actions → Secret `KAGGLE_API_TOKEN`、Variable `KAGGLE_USERNAME`
- GitHub: Settings → Environments → `production` に Required reviewers（自分）
- Colab: 🔑 シークレットに `KAGGLE_API_TOKEN` と `KAGGLE_USERNAME`（ノートブックからのアクセス ON）
- 移行: Colab で `tools/migrate_from_drive.ipynb` を1回実行（Drive は読むだけ）
