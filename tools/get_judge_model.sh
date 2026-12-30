#!/usr/bin/env bash
# 判定役 LLM（Qwen2.5-7B-Instruct の Q4_K_M。Apache-2.0・登録不要）を <置き場所> に取り、中身を確かめる。すでにあれば取らない
set -eo pipefail
D=$1
URL=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m
mkdir -p "$D" && cd "$D"
for n in 1 2; do
  f="judge-0000$n-of-00002.gguf"
  [ -f "$f" ] || curl -fsSL --retry 5 -o "$f" "$URL-0000$n-of-00002.gguf"
done
sha256sum -c - <<'S'
dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  judge-00001-of-00002.gguf
539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  judge-00002-of-00002.gguf
S
