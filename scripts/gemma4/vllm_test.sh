#!/bin/bash
# vLLM benchmark: TrevorJS safetensors, without and with the MTP assistant.
# PRECISION=bf16 (default) or 8bit (bitsandbytes; vLLM 0.35.0 also needs the vllm-bnb-plugin, not installed).
# MODES: which variants to run, from "base original h9" (original = Google's unmodified assistant).
# usage (Git Bash): scripts/gemma4/vllm_test.sh [clean|sens] [n_prompts] [draft_tokens]
# Needs the thermal guard running on the host. The server port is not published outside the container.
set -euo pipefail
SET="${1:-clean}"; N="${2:-100}"; K="${3:-4}"
REPO="$(cd "$(dirname "$0")/../.." && pwd -W)"
PRECISION="${PRECISION:-bf16}"
MODES="${MODES:-base original h9}"
if [ "$PRECISION" = 8bit ]; then IMG=gemma4-mtp-vllm:0.35.0-bnb; QUANT=(--quantization bitsandbytes)
else IMG=vllm/vllm-openai:v0.35.0; QUANT=(); fi
D=/data/gemma4-12b
TARGET=$D/source/trevorjs-bf16
PROMPTS=$D/datasets/eval/$([ "$SET" = sens ] && echo sensitive_eval_prompts.json || echo eval_prompts.json)
OUT=$D/reports/vllm_${PRECISION}_${SET}_n${K}_${N}p.json
export MSYS_NO_PATHCONV=1

for MODE in $MODES; do
  case "$MODE" in
    base) DRAFT="" ;;
    original) DRAFT=$D/source/google-assistant-bf16 ;;
    h9) DRAFT=$D/export/h9_softcap_long/safetensors ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
  esac
  SPEC=()
  [ -n "$DRAFT" ] && SPEC=(--speculative-config "{\"method\":\"mtp\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$K}")
  docker rm -f vllm_srv >/dev/null 2>&1 || true
  docker run -d --name vllm_srv --gpus=all --ipc=host \
    -v "C:\\Users\\rafae\\gemma4-mtp-data:/data" -v "$REPO:/workspace:ro" \
    -e HF_HUB_OFFLINE=1 -e GEMMA4_MTP_ROOT=$D \
    --entrypoint vllm "$IMG" serve "$TARGET" --served-model-name target \
    --tensor-parallel-size 2 "${QUANT[@]}" --max-model-len 1024 --language-model-only \
    --gpu-memory-utilization 0.85 --enforce-eager --port 8000 "${SPEC[@]}" >/dev/null
  echo "[$MODE] waiting for the server"
  until docker exec vllm_srv python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" >/dev/null 2>&1; do
    if [ "$(docker inspect -f '{{.State.Running}}' vllm_srv)" != true ]; then
      docker logs vllm_srv 2>&1 | tail -40; echo "[$MODE] server exited during startup"; exit 1
    fi
    sleep 10
  done
  docker exec vllm_srv python3 /workspace/scripts/gemma4/bench_vllm.py --prompts "$PROMPTS" --n-prompts "$N" \
    --variant "$MODE" $([ -n "$DRAFT" ] && echo "--draft $DRAFT --draft-n-max $K") --output "$OUT"
  docker logs vllm_srv > "/c/Users/rafae/gemma4-mtp-data/gemma4-12b/vllm_${PRECISION}_${SET}_n${K}_${MODE}.log" 2>&1
  docker rm -f vllm_srv >/dev/null
done
echo "$OUT"
