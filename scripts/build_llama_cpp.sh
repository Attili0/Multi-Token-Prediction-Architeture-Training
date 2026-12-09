#!/usr/bin/env bash
# Build llama.cpp for Ampere (RTX 3090, sm_86) and record the commit. Usage: build_llama_cpp.sh [ref]
set -euo pipefail
ROOT="${GEMMA4_MTP_ROOT:?GEMMA4_MTP_ROOT not set}"
DIR="${ROOT}/llama.cpp"
REF="${1:-master}"
[[ -d "$DIR/.git" ]] || git clone https://github.com/ggml-org/llama.cpp "$DIR"
git -C "$DIR" fetch --tags origin
git -C "$DIR" checkout "$REF"
[[ "$REF" == "master" ]] && git -C "$DIR" pull --ff-only
cmake -S "$DIR" -B "$DIR/build" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build "$DIR/build" --config Release -j"$(nproc)" --target llama-server llama-cli llama-quantize llama-bench
mkdir -p "${ROOT}/reports"
{
  echo "commit: $(git -C "$DIR" rev-parse HEAD)"
  "$DIR/build/bin/llama-server" --version 2>&1 || true
  echo "--- converter knows the assistant arch?"
  grep -c -E "Gemma4UnifiedAssistant|gemma4_unified_assistant|Gemma4Assistant" "$DIR/convert_hf_to_gguf.py" || true
  echo "--- spec flags"
  "$DIR/build/bin/llama-server" --help 2>&1 | grep -E "spec|draft|mtp" || true
} | tee "${ROOT}/reports/llama_cpp_build.txt"
