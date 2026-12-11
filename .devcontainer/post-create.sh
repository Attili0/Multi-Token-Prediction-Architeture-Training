#!/usr/bin/env bash
# Runs once after the dev container is created.
# - fixes ownership of the named volumes (created as root by Docker)
# - creates/syncs the project .venv from uv.lock (or resolves it the first time)
# - records the environment (versions, GPUs, BF16 runtime test)
set -euo pipefail

cd "$(dirname "$0")/.."

for d in .venv "$HOME/.cache/huggingface" "$HOME/.cache/torch" "$HOME/.cache/uv"; do
    sudo mkdir -p "$d"
    sudo chown -R "$(id -u):$(id -g)" "$d"
done

if [[ -f uv.lock ]]; then
    uv sync --frozen --all-extras
else
    echo "[post-create] uv.lock not found: resolving dependencies and creating it (commit uv.lock afterwards)."
    uv lock
    uv sync --all-extras
fi

if [[ -z "${GEMMA4_MTP_ROOT:-}" ]]; then
    echo "[post-create] WARNING: GEMMA4_MTP_ROOT is not set."
fi
if [[ -n "${GEMMA4_MTP_ROOT:-}" && ! -d "${GEMMA4_MTP_ROOT}" ]]; then
    echo "[post-create] WARNING: model storage ${GEMMA4_MTP_ROOT} is not mounted in the container."
fi

nvidia-smi -L || echo "[post-create] WARNING: nvidia-smi failed: GPUs not visible."

uv run python scripts/gemma4/env_report.py --output reports/environment.json || \
    echo "[post-create] WARNING: env_report failed; run it manually: uv run python scripts/gemma4/env_report.py"
