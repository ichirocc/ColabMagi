#!/usr/bin/env bash
# スマホから返ってきた結果を開く（Claude の側）。  bash phone/open_result.sh ID DIR
set -euo pipefail
id=$1; d=$2; key=${MAGI_PHONE_RESULT_KEY:-/mnt/project-files/phone-runner/result_key.txt}
mkdir -p "$d"; repo=$(git config --get remote.origin.url)
git fetch -q --depth 1 origin claude/project-thread-gsdg8a-phone-results
git show "FETCH_HEAD:results/$id.age" | age -d -i "$key" | tar -xzf - -C "$d"
cat "$d/out/run.json"
