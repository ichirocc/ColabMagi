# Colab キーパー

Colab のページを開いたまま裏で動かす、個人用の小さなブラウザー（Android、GeckoView）。ページの操作（クリックや入力）は自動で行わない。

## 作る

JDK 21、Android SDK（`platforms;android-37.2`、`build-tools;37.0.0`）、Gradle 9.9.4。

```
KEEPER_KEY_DIR=<鍵の置き場> gradle assembleRelease    # 端末に入れる版（arm64-v8a）
gradle assembleDebug -Pabi=x86_64                      # エミュレーターで確かめる版
```

- 署名の鍵（`keeper.p12` と `password.txt`）はこのリポジトリに入れない。プロジェクトの共有フォルダーの `colab-keeper/signing/` にある。
  無くすと上書きで更新できなくなり、入れ直しと Google への再ログインが必要になる。
- 版を上げるときは `versionCode` も上げる。
- `keeper/` を push すると、`keeper-test.yml` がエミュレーターで動作を確かめる（`test/emulator_test.py`）。
