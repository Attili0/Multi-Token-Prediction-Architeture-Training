#!/bin/bash
# Host side (Git Bash): start Strata with one run config, then run the benchmark client against it.
# usage: strata_bench.sh <speed|loop> <config-name>...
#   config-name: strata-<name>.json in the Strata prep folder (e.g. nomtp, mtp3); label becomes strata_<name>.
# The prep folder holds the files made by strata_prep.sh and the run configs. The container listens only on the
# private docker network (no published port), without an API key.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd -W)"
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
IMAGE=ghcr.io/niko1221/strata@sha256:a6a07436053436eda13ee8b6905b149ba6e466eb68a8a3180ee4f3238198cb8e
PY=/opt/strata/terminal/python/bin/python3
export MSYS_NO_PATHCONV=1
MODE=${1:?speed or loop}
shift
SEEDS=$([ "$MODE" = speed ] && echo 3 || echo 2)

start_server() { # config-name
  docker rm -f qwen_strata >/dev/null 2>&1 || true
  docker run -d --name qwen_strata --network qwen-bench --gpus all --shm-size 2g --ulimit memlock=-1:-1 \
    -e STRATA_ALLOWED_HOSTS=qwen_strata:8080,qwen_strata \
    -v "$DATA\\qwen4-35b\\models:/models:ro" -v "$DATA\\qwen4-35b\\strata:/prep" -w /opt/strata/terminal \
    --entrypoint "$PY" "$IMAGE" -m serve.server --engine strata --config "/prep/strata-$1.json" \
    --host 0.0.0.0 --port 8080 --no-api-key >/dev/null
  for _ in $(seq 1 120); do
    docker exec qwen_strata "$PY" -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3).read()" >/dev/null 2>&1 && return 0
    [ "$(docker inspect -f '{{.State.Running}}' qwen_strata)" = "true" ] || break
    sleep 5
  done
  echo "server did not start: $1"; docker logs --tail 30 qwen_strata; return 1
}

for name in "$@"; do
  echo "=== strata_$name ($MODE)"
  start_server "$name"
  docker logs qwen_strata 2>&1 | grep -iE "mtp|draft" | head -5 || true
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  docker run --rm --network qwen-bench -v "$DATA:/data" -v "$REPO:/workspace" -v gemma4-mtp-venv:/workspace/.venv \
    -e GEMMA4_MTP_ROOT=/data/gemma4-12b -w /workspace gemma4-mtp-dev bash -lc \
    "uv run --no-sync python scripts/qwen4/bench_openai.py --base-url http://qwen_strata:8080 --mode $MODE --seeds $SEEDS \
     --label strata_$name --output /data/qwen4-35b/reports/${MODE}_strata_$name.json" | tail -n 1
  grep "engine started" "$(cygpath -u "$DATA")/qwen4-35b/strata/strata-engine.log" | tail -n 1 | grep -oE -- "--(mtp|spec|spec-min-p|draft)[a-z-]* [^ ]+" | tr '\n' ' ' || true
  echo
done
docker stop qwen_strata >/dev/null
echo SWEEP_DONE
