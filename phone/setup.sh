#!/data/data/com.termux/files/usr/bin/bash
# スマホ（Termux）に、署名つきの仕事を取りに行く仕組みを入れる。使い方は phone/README.md。
set -eu
SHA=${1:?ColabMagi の版}
H=$HOME/.magi-phone; mkdir -p "$H"
pkg install -y git openssl-tool age jq termux-api rust clang make cmake curl unzip >/dev/null
B=https://raw.githubusercontent.com/ichirocc/ColabMagi/$SHA/phone
for f in tick.sh jobs_sign_pub.pem results_age_pub.txt; do curl -fsSL "$B/$f" -o "$H/$f"; done
chmod 700 "$H/tick.sh"
if [ ! -s "$H/token" ]; then
  printf '結果を返すための GitHub のトークン（ColabMagi の Contents 書き込みだけ）を貼って Enter: '
  read -r t; umask 077; printf '%s' "$t" > "$H/token"
fi
termux-battery-status >/dev/null   # 初回は Termux:API の許可を聞かれる
termux-job-scheduler --job-id 7101 --script "$H/tick.sh" --period-ms 900000 --charging true --persisted true
echo "入りました。充電中に 15 分ごとに仕事を取りに行きます。止めるとき: termux-job-scheduler --cancel --job-id 7101"
