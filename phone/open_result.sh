#!/usr/bin/env bash
# スマホから返ってきた結果を開く（Claude の側）。  bash phone/open_result.sh ID DIR
set -euo pipefail
id=$1; d=$2; key=${MAGI_PHONE_RESULT_KEY:-/mnt/project-files/phone-runner/result_key.txt}
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
git clone -q --depth 1 -b main https://github.com/ichirocc/magi-phone-results "$w"   # gh api は暗号のファイルを壊すことがある
mkdir -p "$d"
age -d -i "$key" "$w/results/$id.age" | tar -xzf - -C "$d"
cat "$d/out/run.json"
