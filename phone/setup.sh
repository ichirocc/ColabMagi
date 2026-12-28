#!/data/data/com.termux/files/usr/bin/bash
# スマホ（Termux）に、署名つきの仕事を取りに行く仕組みを入れる。使い方は phone/README.md。
set -eu
SHA=${1:?ColabMagi の版}
H=$HOME/.magi-phone; mkdir -p "$H"
echo "道具を入れます（1 GB ほど、Wi-Fi で 10〜15 分）"
yes | pkg upgrade -y -o Dpkg::Options::=--force-confold   # 設定ファイルの質問には「今のまま」と答える
pkg install -y -o Dpkg::Options::=--force-confold git openssl-tool age jq rust clang make cmake curl unzip ndk-sysroot util-linux < /dev/null
B=https://raw.githubusercontent.com/ichirocc/ColabMagi/$SHA/phone
for f in tick.sh schedule.sh jobs_sign_pub.pem results_age_pub.txt; do curl -fsSL "$B/$f" -o "$H/$f"; done
chmod 700 "$H/tick.sh"
if [ ! -s "$H/token" ]; then
  printf '結果を返すための GitHub のトークン（magi-phone-results の Contents 書き込みだけ）を貼って Enter（画面には出ません）: '
  read -rs t < /dev/tty; echo; umask 077; printf '%s' "$t" > "$H/token"
fi
if [ "${TERMUX_VERSION#googleplay}" != "$TERMUX_VERSION" ]; then
  # Google Play 版はほかのアプリから呼べない（RUN_COMMAND が無い）ので、Termux 内蔵の予約で回す
  bash "$H/schedule.sh" on
else
  # F-Droid 版：ラッパーアプリ（MAGI 計算係）から tick.sh を呼べるようにする。呼べるのは RUN_COMMAND の許可をもらったアプリだけ
  mkdir -p ~/.termux
  grep -q '^allow-external-apps *= *true' ~/.termux/termux.properties 2>/dev/null || echo 'allow-external-apps = true' >> ~/.termux/termux.properties
  termux-reload-settings || true
  echo "入りました。あとは MAGI 計算係のアプリが、充電中に 15 分ごとに仕事を取りに行かせます。"
fi
