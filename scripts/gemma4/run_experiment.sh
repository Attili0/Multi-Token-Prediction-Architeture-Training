#!/usr/bin/env bash
# usage: run_experiment.sh NAME CORPUS_TAG [extra train_mtp.py args, e.g. --set training.learning_rate=5e-5]
# Trains (pilot-2 recipe), then exports the final ("last") and best weights to GGUF Q8_0 for the llama.cpp benchmark.
set -euo pipefail
NAME="$1"; TAG="$2"; shift 2
R="${GEMMA4_MTP_ROOT:?}"
uv run python scripts/gemma4/train_mtp.py --config configs/p2.yaml --config configs/exp/common.yaml --tag "$TAG" --run-name "$NAME" "$@"
uv run python scripts/gemma4/export_adapted.py --config configs/p2.yaml --checkpoint "$R/runs/$NAME/last" --name "$NAME" --gguf
