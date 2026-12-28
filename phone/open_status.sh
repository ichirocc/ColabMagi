#!/usr/bin/env bash
# スマホの途中経過を読む（Claude の側で使う。秘密鍵は project files の phone-runner/result_key.txt）
# 中身は暗号の並びなので、gh api で取ると文字コードの取り違えで壊れることがある。git で取る
set -euo pipefail
key=${MAGI_PHONE_RESULT_KEY:-/mnt/project-files/phone-runner/result_key.txt}
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
git clone -q --depth 1 -b status https://github.com/ichirocc/magi-phone-results "$w"
age -d -i "$key" "$w/status.age"
