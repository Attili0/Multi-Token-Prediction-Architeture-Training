#!/bin/bash
# Host side (Git Bash): time to first token of Gemma 4 12B (TrevorJS) by prompt length, with and without MTP.
# usage: ttft_bench.sh llama|vllm
#   llama  Q8_0 GGUF in llama.cpp: no MTP, Google's original MTP (Unsloth GGUF) and H9, draft length 8
#   vllm   BF16 safetensors in vLLM, tensor parallel 2: no MTP and H9, draft length 4
# The client is scripts/dev/ttft_bench.py (same protocol as for Qwen4). Servers are reachable only on the private
# docker network qwen-bench (no published port). Reports go to $GEMMA4_MTP_ROOT/reports/ttft_<label>.json.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd -W)"
DATA="C:\\Users\\rafae\\gemma4-mtp-data"
G=/data/gemma4-12b
VLLM_IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
export MSYS_NO_PATHCONV=1
ENGINE=${1:?llama or vllm}

wait_health() { # container
  for _ in $(seq 1 240); do
    docker exec "$1" python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3)" >/dev/null 2>&1 \
      || docker exec "$1" curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    [ "$(docker inspect -f '{{.State.Running}}' "$1")" = true ] || break
    sleep 5
  done
  echo "server did not start: $1"; docker logs --tail 30 "$1" 2>&1 | cut -c1-300; return 1
}

client() { # container label
  docker run --rm --network qwen-bench -v "$DATA:/data" -v "$REPO:/workspace" -v gemma4-mtp-venv:/workspace/.venv \
    -e GEMMA4_MTP_ROOT=$G -w /workspace gemma4-mtp-dev bash -lc \
    "uv run --no-sync python scripts/dev/ttft_bench.py --base-url http://$1:8080 --model gemma --label $2 \
     --output $G/reports/ttft_$2.json" | tail -n 1
}

run_llama() { # label draft-file-or-empty
  docker rm -f gemma_llama >/dev/null 2>&1 || true
  local spec=()
  [ -n "$2" ] && spec=(--model-draft "$2" --spec-type draft-mtp --spec-draft-n-max 8)
  docker run -d --name gemma_llama --network qwen-bench --gpus=all --shm-size=2g -v "$DATA:/data" gemma4-mtp-dev \
    $G/llama.cpp/build/bin/llama-server -m $G/source/trevorjs-q8-gguf/gemma-4-12B-it-uncensored-Q8_0.gguf -ngl 999 -fa on \
    -c 8192 --parallel 1 --cache-ram 0 --jinja --host 0.0.0.0 --port 8080 "${spec[@]}" >/dev/null
  wait_health gemma_llama || return 0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  client gemma_llama "$1"
  docker stop gemma_llama >/dev/null
}

run_vllm() { # label draft-dir-or-empty
  docker rm -f gemma_vllm >/dev/null 2>&1 || true
  local spec=() mount=()
  if [ -n "$2" ]; then
    spec=(--speculative-config '{"method":"mtp","model":"/draft","num_speculative_tokens":4}')
    mount=(-v "$DATA\\gemma4-12b\\export\\h9_softcap_long\\safetensors:/draft:ro")
  fi
  docker run -d --name gemma_vllm --network qwen-bench --gpus all --ipc=host -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -v "$DATA\\gemma4-12b\\source\\trevorjs-bf16:/model:ro" "${mount[@]}" "$VLLM_IMAGE" /model --served-model-name gemma \
    --tensor-parallel-size 2 --max-model-len 8192 --max-num-seqs 1 --language-model-only --gpu-memory-utilization 0.85 \
    --enforce-eager --host 0.0.0.0 --port 8080 "${spec[@]}" >/dev/null
  wait_health gemma_vllm || return 0
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  client gemma_vllm "$1"
  docker stop gemma_vllm >/dev/null
}

case "$ENGINE" in
  llama)
    run_llama gemma_llama_nomtp ""
    run_llama gemma_llama_original_mtp8 "$G/source/unsloth-mtp-gguf/MTP/mtp-gemma-4-12b-it-Q8_0.gguf"
    run_llama gemma_llama_h9_mtp8 "$G/export/h9_softcap_long/gguf/mtp-h9_softcap_long-Q8_0.gguf" ;;
  vllm)
    run_vllm gemma_vllm_nomtp ""
    run_vllm gemma_vllm_h9_mtp4 yes ;;
  *) echo "unknown engine $ENGINE"; exit 2 ;;
esac
echo SWEEP_DONE
