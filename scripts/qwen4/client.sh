#!/bin/bash
# Host side (Git Bash): run one benchmark client against a server already running on the docker network qwen-bench.
# usage: client.sh <base-url> <speed|loop|ttft|agent> <label> [model-name]
#   speed  greedy, 256 tokens, 16 prompts x 3 repeats          (bench_openai.py)
#   loop   thinking-mode sampling, 6000 tokens, 2 repeats      (bench_openai.py)
#   ttft   time to first token by prompt length                (scripts/dev/ttft_bench.py)
#   agent  multi-turn tool use on 4 simulated repositories      (agent_bench.py)
# REPORT_DIR (inside the container, default /data/qwen4-35b/reports) is where the JSON report goes.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd -W)"
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
export MSYS_NO_PATHCONV=1
URL=${1:?base url} MODE=${2:?mode} LABEL=${3:?label} MODEL=${4:-qwen}
OUT=${REPORT_DIR:-/data/qwen4-35b/reports}/${MODE}_${LABEL}.json
case "$MODE" in
  speed) CMD="scripts/qwen4/bench_openai.py --mode speed --seeds 3" ;;
  loop) CMD="scripts/qwen4/bench_openai.py --mode loop --seeds 2" ;;
  ttft) CMD="scripts/dev/ttft_bench.py" ;;
  agent) CMD="scripts/qwen4/agent_bench.py --seeds 2" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
docker run --rm --network qwen-bench -v "$DATA:/data" -v "$REPO:/workspace" -v gemma4-mtp-venv:/workspace/.venv \
  -e GEMMA4_MTP_ROOT=/data/gemma4-12b -w /workspace gemma4-mtp-dev bash -lc \
  "uv run --no-sync python $CMD --base-url $URL --model $MODEL --label $LABEL --output $OUT" | tail -n 1
