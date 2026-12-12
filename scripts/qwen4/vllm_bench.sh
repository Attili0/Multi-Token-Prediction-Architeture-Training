#!/bin/bash
# Host side (Git Bash): run benchmark clients against vLLM, starting the server once per variant.
# usage: vllm_bench.sh "<variant>:<modes>"...      modes: speed, loop, ttft, agent (comma separated)
#   variant 0   no MTP, 16k context, default KV cache (the main no-MTP baseline)
#   variant 0c  no MTP in the compact memory layout below (the fair comparison for MTP runs)
#   variant N   MTP with N draft tokens, compact layout
#   e.g. vllm_bench.sh 0:speed,loop,ttft,agent 0c:speed 3:speed,loop,ttft,agent
# Compact layout: with MTP the extra weights leave about 0.36 GiB for KV cache on the 24 GB cards, so the server
# only starts with an FP8 KV cache, an 8k context and small prefill chunks (--max-num-batched-tokens 512, which also
# lowers the activation peak). KEEP=1 reuses the running server for the first item instead of restarting it.
# FP8 weights: safetensors of the uncensored repo (not the GGUF). The tokenizer is the plain Hugging Face one
# (no remote code). The server is reachable only on the private docker network (no published port).
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
export MSYS_NO_PATHCONV=1

start_server() { # variant
  local n=${1%c} extra=() util=0.95 ctx=16384
  if [ "$1" != 0 ]; then
    util=0.97; ctx=8192
    extra=(--kv-cache-dtype fp8 --max-num-batched-tokens 512)
  fi
  if [ "$n" -gt 0 ]; then extra+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$n}"); fi
  docker rm -f qwen_vllm >/dev/null 2>&1 || true
  docker run -d --name qwen_vllm --network qwen-bench --gpus all --ipc=host -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -v "$DATA\\qwen4-35b\\fp8:/model:ro" -v "$DATA\\qwen4-35b\\hf-config\\tokenizer-compat:/tok:ro" "$IMAGE" /model \
    --served-model-name qwen --tokenizer /tok --tokenizer-mode hf --chat-template /tok/chat_template.jinja \
    --language-model-only --tensor-parallel-size 2 --max-model-len "$ctx" --max-num-seqs 1 \
    --gpu-memory-utilization "$util" --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
    --host 0.0.0.0 --port 8080 "${extra[@]}" >/dev/null
  for _ in $(seq 1 240); do
    docker exec qwen_vllm python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3)" >/dev/null 2>&1 && return 0
    [ "$(docker inspect -f '{{.State.Running}}' qwen_vllm)" = "true" ] || break
    sleep 5
  done
  echo "server did not start: variant $1"; docker logs qwen_vllm 2>&1 | grep -iE "error|memory" | tail -n 15 | cut -c1-300
  return 1
}

first=1
for item in "$@"; do
  variant=${item%%:*}
  modes=${item#*:}
  case "$variant" in
    0) label=vllm_nomtp ;;
    0c) label=vllm_nomtp_compact ;;
    *) label=vllm_mtp$variant ;;
  esac
  echo "=== $label ($modes)"
  if [ "$first" = 0 ] || [ "${KEEP:-0}" != 1 ]; then
    start_server "$variant" || { first=0; continue; }
  fi
  first=0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  for mode in ${modes//,/ }; do
    bash scripts/qwen4/client.sh http://qwen_vllm:8080 "$mode" "$label"
  done
done
docker stop qwen_vllm >/dev/null
echo SWEEP_DONE
