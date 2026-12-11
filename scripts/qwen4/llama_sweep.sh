#!/bin/bash
# Host side (Git Bash): speed of llama.cpp for several server configurations. Restarts the server for each one,
# because llama-server does not take the draft length per request.
# usage: llama_sweep.sh "<label>:<mtp-draft-length>[:<extra llama-server flags>]"...
#   e.g. llama_sweep.sh llama_nomtp:0 "llama_mtp3_p75:3:--spec-draft-p-min 0.75"
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd -W)"
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
export MSYS_NO_PATHCONV=1

start_server() { # draft-length extra-flags...
  docker rm -f qwen_llama >/dev/null 2>&1 || true
  docker run -d --name qwen_llama --network qwen-bench --gpus=all --shm-size=2g \
    -v "$DATA:/data" -v "$REPO:/workspace:ro" gemma4-mtp-dev bash /workspace/scripts/qwen4/llama_server.sh "$@" >/dev/null
  for _ in $(seq 1 240); do
    docker exec qwen_llama curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    [ "$(docker inspect -f '{{.State.Running}}' qwen_llama)" = "true" ] || break
    sleep 5
  done
  echo "server did not start: $*"; docker logs --tail 30 qwen_llama; return 1
}

for spec in "$@"; do
  IFS=: read -r label n extra <<<"$spec"
  echo "=== $label (draft length $n ${extra:-})"
  # shellcheck disable=SC2086  # extra flags are meant to be split into words
  start_server "$n" ${extra:-}
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  docker run --rm --network qwen-bench -v "$DATA:/data" -v "$REPO:/workspace" -v gemma4-mtp-venv:/workspace/.venv \
    -e GEMMA4_MTP_ROOT=/data/gemma4-12b -w /workspace gemma4-mtp-dev bash -lc \
    "uv run --no-sync python scripts/qwen4/bench_openai.py --base-url http://qwen_llama:8080 --mode speed --seeds 3 \
     --label $label --output /data/qwen4-35b/reports/speed_$label.json" | tail -n 1
done
echo SWEEP_DONE
