#!/usr/bin/env bash
# スマホから返ってきた結果を開く（Claude の側）。  bash phone/open_result.sh ID DIR
set -euo pipefail
id=$1; d=$2; key=${MAGI_PHONE_RESULT_KEY:-/mnt/project-files/phone-runner/result_key.txt}
mkdir -p "$d"
gh api "repos/ichirocc/magi-phone-results/contents/results/$id.age" -H 'Accept: application/vnd.github.raw' | age -d -i "$key" | tar -xzf - -C "$d"
cat "$d/out/run.json"
