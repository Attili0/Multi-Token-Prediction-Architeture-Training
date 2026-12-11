#!/bin/bash
# Convert the uncensored Q8_0 GGUF (+ updated MTP) into NInfer artifacts. CPU only.
set -euo pipefail
cd /q/ninfer-src
PY=/workspace/.venv/bin/python
M=/q/models/Qwen4-35B-A3B-Q8_0.gguf
$PY -m tools.convert --model /q/hf-config --recipe qwen3_8_flash_next_gguf --components text,mtp \
  --source gguf=$M --source mtp=/q/models/mtp-Qwen4-35B-A3B-Q8_0.gguf --source ngram=$M \
  --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b-uncensored --proposal \
  --out /q/ninfer/Qwen4-35B-A3B-Q8_0-uncensored.ninfer
echo MODEL_OK
$PY -m tools.convert --model /q/hf-config --recipe qwen3_8_flash_next_gguf --components ngram \
  --source ngram=$M --device cpu --rows-per-chunk 65536 --out /q/ninfer/ngram-table-Q8_0.ninfer
echo ALL_OK
