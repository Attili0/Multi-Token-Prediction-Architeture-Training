#!/bin/bash
# Host side (Git Bash): run the benchmark client against vLLM, starting the server per MTP draft length.
# usage: vllm_bench.sh "<mtp-draft-length, 0 = no MTP>:<modes>"...   modes: speed, loop or speed,loop
#   e.g. vllm_bench.sh 0:speed,loop 3:speed
# KEEP=1 reuses the running server for the first item instead of restarting it.
# FP8 weights: safetensors of the uncensored repo (not the GGUF). The tokenizer is the plain Hugging Face one
# (no remote code). The server is reachable only on the private docker network (no published port).
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd -W)"
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
export MSYS_NO_PATHCONV=1

start_server() { # draft-length
  local spec=() util=0.95 ctx=16384
  # With MTP the extra weights leave only ~0.36 GiB of KV cache after warmup: 16k and 8k contexts fail to start
  # (limit about 6.5k tokens). The MTP runs use a 4k context and an FP8 KV cache, enough for the speed test only
  # (the loop test asks for up to 6000 tokens). The no-MTP runs use 16k and the default KV precision.
  if [ "$1" -gt 0 ]; then
    util=0.97; ctx=4096
    spec=(--kv-cache-dtype fp8 --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$1}")
  fi
  docker rm -f qwen_vllm >/dev/null 2>&1 || true
  docker run -d --name qwen_vllm --network qwen-bench --gpus all --ipc=host -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -v "$DATA\\qwen4-35b\\fp8:/model:ro" -v "$DATA\\qwen4-35b\\hf-config\\tokenizer-compat:/tok:ro" "$IMAGE" /model \
    --served-model-name qwen --tokenizer /tok --tokenizer-mode hf --chat-template /tok/chat_template.jinja \
    --language-model-only --tensor-parallel-size 2 --max-model-len "$ctx" --max-num-seqs 1 \
    --gpu-memory-utilization "$util" --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
    --host 0.0.0.0 --port 8080 "${spec[@]}" >/dev/null
  for _ in $(seq 1 240); do
    docker exec qwen_vllm python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3)" >/dev/null 2>&1 && return 0
    [ "$(docker inspect -f '{{.State.Running}}' qwen_vllm)" = "true" ] || break
    sleep 5
  done
  echo "server did not start: draft length $1"; docker logs qwen_vllm 2>&1 | grep -iE "error|memory" | tail -n 15 | cut -c1-300
  return 1
}

first=1
for item in "$@"; do
  n=${item%%:*}
  modes=${item#*:}
  label=vllm_$([ "$n" -gt 0 ] && echo "mtp$n" || echo nomtp)
  echo "=== $label ($modes)"
  if [ "$first" = 0 ] || [ "${KEEP:-0}" != 1 ]; then
    start_server "$n" || { first=0; continue; }
  fi
  first=0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  for mode in ${modes//,/ }; do
    seeds=$([ "$mode" = speed ] && echo 3 || echo 2)
    docker run --rm --network qwen-bench -v "$DATA:/data" -v "$REPO:/workspace" -v gemma4-mtp-venv:/workspace/.venv \
      -e GEMMA4_MTP_ROOT=/data/gemma4-12b -w /workspace gemma4-mtp-dev bash -lc \
      "uv run --no-sync python scripts/qwen4/bench_openai.py --base-url http://qwen_vllm:8080 --mode $mode --seeds $seeds \
       --label $label --output /data/qwen4-35b/reports/${mode}_$label.json" | tail -n 1
  done
done
echo SWEEP_DONE
