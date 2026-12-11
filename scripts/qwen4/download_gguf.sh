#!/bin/bash
# Qwen4-35B test: uncensored Q8_0 target + updated (2026-12-07) official MTP. Resumable, hash-verified.
set -euo pipefail
cd /data/qwen4-35b/models
get() { # url file sha256
  echo "downloading $2"
  curl -L --fail --silent --show-error --retry 100 --retry-delay 5 --retry-all-errors -C - -o "$2" "$1"
  echo "$3  $2" | sha256sum -c -
}
get https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    mtp-Qwen4-35B-A3B-Q8_0.gguf 09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6
get https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/resolve/main/Qwen4-35B-A3B-Q8_0.gguf \
    Qwen4-35B-A3B-Q8_0.gguf 130002619ba51824e27ea24883f00a9e17d6c57fe2faea1e4723d035c2a3626f
echo ALL_OK
