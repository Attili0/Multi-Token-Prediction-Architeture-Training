#!/bin/bash
# FP8 safetensors shards for the vLLM test (pinned revision). Resumable, 4 in parallel, sha256-verified.
set -uo pipefail
export BASE=https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/resolve/4fb6b3f5e37e4d804670c962e52830ef4caddfb0
cd /q/fp8 || exit 1
get() { # sha256 size file
  local sha="$1" size="$2" file="$3" have
  have=$(stat -c %s "$file" 2>/dev/null || echo 0)
  if [ "$have" -lt "$size" ]; then
    curl -L --fail --silent --show-error --retry 100 --retry-delay 5 --retry-all-errors -C - -o "$file" "$BASE/$file" || { echo "FAIL download $file"; return 1; }
  fi
  echo "$sha  $file" | sha256sum -c - || { echo "FAIL hash $file"; return 1; }
}
export -f get
if xargs -P 4 -n 3 bash -c 'get "$@"' _ < /q/fp8_files.txt; then echo ALL_OK; else echo SOME_FAILED; exit 1; fi
