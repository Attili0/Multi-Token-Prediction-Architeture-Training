#!/bin/bash
# Small files the Qwen4 tests need besides the weights, at pinned revisions. Runs inside the dev container
# (scripts/dev/dr.sh), which has huggingface_hub and git.
#   hf-config/    config and tokenizer files of Qwen/Qwen4-35B-A3B (vLLM tokenizer, NInfer conversion)
#   fp8/          the JSON files that sit beside the FP8 shards (the shards: download_fp8.sh)
#   ninfer-src/   NInfer's converter source
# usage: dr.sh "bash scripts/qwen4/fetch_metadata.sh /data/qwen4-35b"
set -euo pipefail
DEST=${1:?destination folder, e.g. /data/qwen4-35b}
QWEN_REPO=Qwen/Qwen4-35B-A3B;                                  QWEN_REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
FP8_REPO=miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF;        FP8_REV=4fb6b3f5e37e4d804670c962e52830ef4caddfb0
NINFER_URL=https://github.com/iamwavecut/ninfer-all;           NINFER_REV=7289f10a1a67c293519a65fc335bbf949c48c801

mkdir -p "$DEST/hf-config" "$DEST/fp8"
uv run --no-sync python - "$DEST" "$QWEN_REPO" "$QWEN_REV" "$FP8_REPO" "$FP8_REV" <<'EOF'
import sys
from huggingface_hub import hf_hub_download, snapshot_download

dest, qwen_repo, qwen_rev, fp8_repo, fp8_rev = sys.argv[1:]
snapshot_download(qwen_repo, revision=qwen_rev, allow_patterns=["*.json", "tokenizer-compat/*"],
                  local_dir=f"{dest}/hf-config")
open(f"{dest}/hf-config/REVISION", "w").write(f"{qwen_repo} {qwen_rev}")
for name in ["config.json", "configuration.json", "generation_config.json", "tokenizer_config.json",
             "model.safetensors.index.json", "preprocessor_config.json", "processor_config.json",
             "video_preprocessor_config.json"]:
    hf_hub_download(fp8_repo, name, revision=fp8_rev, local_dir=f"{dest}/fp8")
print("hf-config and fp8 metadata done")
EOF
if [ ! -d "$DEST/ninfer-src/.git" ]; then git clone -q "$NINFER_URL" "$DEST/ninfer-src"; fi
git -C "$DEST/ninfer-src" -c safe.directory="$DEST/ninfer-src" checkout -q "$NINFER_REV"
git -C "$DEST/ninfer-src" -c safe.directory="$DEST/ninfer-src" log -1 --format="ninfer-src %H"
echo ALL_OK
