#!/bin/bash
# Host side (Git Bash): start NInfer with given flags, then run the benchmark client against it.
# usage: ninfer_bench.sh <speed|loop> "<label>:<ninfer-serve flags>"...
#   e.g. ninfer_bench.sh speed "ninfer_nomtp:--spec none" "ninfer_mtp3:--spec mtp --draft-tokens 3"
# Needs the .ninfer artifacts made by tools.convert (see docs). The server is reachable only on the private
# docker network (no published port), without an API key.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd -W)"
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
IMAGE=ghcr.io/iamwavecut/ninfer-all@sha256:61775b46782382bad84abc11df124d824d49f0a7d067eac68dee9339a02f2399
export MSYS_NO_PATHCONV=1
MODE=${1:?speed or loop}
shift
SEEDS=$([ "$MODE" = speed ] && echo 3 || echo 2)

start_server() { # flags...
  docker rm -f qwen_ninfer >/dev/null 2>&1 || true
  docker run -d --name qwen_ninfer --network qwen-bench --gpus all --shm-size 2g --ulimit memlock=-1:-1 \
    -v "$DATA\\qwen4-35b\\ninfer:/models:ro" "$IMAGE" serve /models/Qwen4-35B-A3B-Q8_0-uncensored.ninfer \
    --ngram-table /models/ngram-table-Q8_0.ninfer --ngram-residency ram --devices 0,1 --max-context 16384 \
    --model-id qwen --host 0.0.0.0 --port 8080 "$@" >/dev/null
  for _ in $(seq 1 144); do
    docker exec qwen_ninfer curl -sf -m 3 http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    [ "$(docker inspect -f '{{.State.Running}}' qwen_ninfer)" = "true" ] || break
    sleep 5
  done
  echo "server did not start: $*"; docker logs --tail 30 qwen_ninfer; return 1
}

for spec in "$@"; do
  label=${spec%%:*}
  flags=${spec#*:}
  echo "=== $label ($MODE) $flags"
  # shellcheck disable=SC2086  # flags are meant to be split into words
  start_server $flags
  docker logs qwen_ninfer 2>&1 | grep -E "engine \||listening" | cut -c25-300
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  docker run --rm --network qwen-bench -v "$DATA:/data" -v "$REPO:/workspace" -v gemma4-mtp-venv:/workspace/.venv \
    -e GEMMA4_MTP_ROOT=/data/gemma4-12b -w /workspace gemma4-mtp-dev bash -lc \
    "uv run --no-sync python scripts/qwen4/bench_openai.py --base-url http://qwen_ninfer:8080 --mode $MODE --seeds $SEEDS \
     --label $label --output /data/qwen4-35b/reports/${MODE}_$label.json" | tail -n 1
  docker logs qwen_ninfer 2>&1 | grep -iE "draft|accept|spec" | tail -n 2 | cut -c25-300 || true
done
docker stop qwen_ninfer >/dev/null
echo SWEEP_DONE
