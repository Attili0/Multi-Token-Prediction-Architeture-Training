#!/bin/bash
# Serve Qwen4-35B-A3B (uncensored Q8_0) with llama.cpp. Runs inside the dev container.
# usage: llama_server.sh <mtp-draft-length, 0 = no MTP> [extra llama-server flags...]
set -euo pipefail
M=/data/qwen4-35b/models
N=${1:?draft length}
shift
SPEC=()
if [ "$N" -gt 0 ]; then
  SPEC=(--model-draft "$M/mtp-Qwen4-35B-A3B-Q8_0.gguf" --spec-type draft-mtp --spec-draft-n-max "$N")
fi
# The 21.8 GB n-gram table is only looked up, so it stays in system RAM.
exec /data/gemma4-12b/llama.cpp/build/bin/llama-server -m "$M/Qwen4-35B-A3B-Q8_0.gguf" -ngl 999 -fa on \
  -c 16384 --parallel 1 --cache-ram 0 -ot per_layer_token_embd=CPU --metrics --jinja --reasoning-format deepseek \
  --host 0.0.0.0 --port 8080 "${SPEC[@]}" "$@"
