#!/usr/bin/env bash
# 仕事に署名して、枝 claude/project-thread-gsdg8a-phone-jobs へ置く（Claude の側で使う。秘密鍵は project files の phone-runner/sign_key.pem）。
#   bash phone/sign_job.sh ID SCRIPT     # ID は英小文字・数字・ハイフン。一度使った ID は二度と動かない
#   bash phone/sign_job.sh --runner phone/tick.sh   # スマホの tick.sh を入れ替える（先頭の「# magi-phone-runner: N」を上げてから）
set -euo pipefail
id=$1; src=$2; key=${MAGI_PHONE_SIGN_KEY:-/mnt/project-files/phone-runner/sign_key.pem}
[[ $id = --runner || $id =~ ^[a-z0-9][a-z0-9-]{1,40}$ ]] || { echo "ID が使えません: $id"; exit 1; }
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
repo=$(git config --get remote.origin.url)
git clone -q --depth 1 -b claude/project-thread-gsdg8a-phone-jobs "$repo" "$w" 2>/dev/null || { git -C "$w" init -q; git -C "$w" checkout -q -b claude/project-thread-gsdg8a-phone-jobs; git -C "$w" remote add origin "$repo"; }
if [ "$id" = --runner ]; then
  mkdir -p "$w/runner"; cp "$src" "$w/runner/tick.sh"
  openssl pkeyutl -sign -rawin -inkey "$key" -in "$w/runner/tick.sh" -out "$w/runner/tick.sh.sig"
  git -C "$w" add runner && git -C "$w" commit -qm "phone runner $(sed -n 2p "$src")" && git -C "$w" push -q origin HEAD:claude/project-thread-gsdg8a-phone-jobs
  echo "置きました: runner/tick.sh"; exit 0
fi
mkdir -p "$w/jobs"; [ ! -e "$w/jobs/$id.sh" ] || { echo "$id は使用済み"; exit 1; }
{ echo "# magi-phone-job: $id"; cat "$src"; } > "$w/jobs/$id.sh"   # 署名に ID を含める（古い仕事を別の名前で置き直しても動かない）
openssl pkeyutl -sign -rawin -inkey "$key" -in "$w/jobs/$id.sh" -out "$w/jobs/$id.sh.sig"
git -C "$w" add jobs && git -C "$w" commit -qm "phone job $id" && git -C "$w" push -q origin HEAD:claude/project-thread-gsdg8a-phone-jobs
echo "置きました: jobs/$id.sh"
