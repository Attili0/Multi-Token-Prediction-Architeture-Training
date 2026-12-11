#!/usr/bin/env bash
# Sweep contexts/horizons for the three variants. First variant listed is the speed-up reference.
# Usage: benchmark_llama_cpp.sh <tag> <adapted-mtp-q8.gguf>
set -euo pipefail
TAG="${1:?corpus tag}"; ADAPTED="${2:?adapted MTP gguf}"
ROOT="${GEMMA4_MTP_ROOT:?}"
UNSLOTH="${ROOT}/source/unsloth-mtp-gguf/MTP/mtp-gemma-4-12b-it-Q8_0.gguf"
for CTX in 1024 4096 8192; do
  for OUT in 128 256; do
    for N in 2 3 4 6; do
      uv run python scripts/gemma4/run_baseline.py --tag "$TAG" --ctx "$CTX" --out-len "$OUT" --draft-n-max "$N" \
        --variant nomtp=none --variant unsloth="$UNSLOTH" --variant adapted="$ADAPTED" \
        --output "${ROOT}/reports/bench_ctx${CTX}_out${OUT}_n${N}.json"
    done
  done
done
