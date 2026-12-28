#!/usr/bin/env bash
# スマホの途中経過を読む（Claude の側で使う。秘密鍵は project files の phone-runner/result_key.txt）
set -euo pipefail
key=${MAGI_PHONE_RESULT_KEY:-/mnt/project-files/phone-runner/result_key.txt}
gh api 'repos/ichirocc/magi-phone-results/contents/status.age?ref=status' --jq .content | base64 -d | age -d -i "$key"
