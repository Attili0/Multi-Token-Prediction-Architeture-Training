#!/bin/sh
# Prepare the uncensored Q8_0 GGUF for Strata with Strata's own tools (same steps its setup runs for a GGUF build).
# /models (read-only): the downloaded GGUFs. /prep: output.
set -eu
cd /opt/strata/terminal
PY=python/bin/python3
M=/models/Qwen4-35B-A3B-Q8_0.gguf
echo "== trunk view"
[ -f /prep/trunk40.gguf.done ] || { $PY tools/qwen4_split_gguf.py --gguf "$M" --out /prep/trunk40.gguf && touch /prep/trunk40.gguf.done; }
echo "== expert pack"
[ -f /prep/pack.done ] || { $PY tools/iq_pack.py --gguf /prep/trunk40.gguf --out /prep/pack --compat-bf16 && touch /prep/pack.done; }
echo "== expert profile"
$PY -c "from pathlib import Path; from strata_control import qwen4_family as q; q.write_uniform_profile(Path('/prep/expert-profile-40x256.bin'))"
echo "== MTP drafter (updated 2026-12-07 file, experts kept at Q8_0)"
[ -f /prep/mtp-rt.done ] || { $PY tools/mtp_qwen4_rt.py --gguf /models/mtp-Qwen4-35B-A3B-Q8_0.gguf --out /prep/mtp-rt --experts q8_0 && touch /prep/mtp-rt.done; }
ls -la /prep /prep/pack /prep/mtp-rt
echo ALL_OK
