"""Export of the adapted assistant: BF16 safetensors checkpoint -> GGUF (BF16, Q8_0) via llama.cpp."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import torch

from .io_utils import sha256_file, write_json_atomic


def export_safetensors_bf16(assistant, init_dir: str | Path, out_dir: str | Path, extra_meta: dict) -> Path:
    """Save the assistant as BF16 safetensors with config/tokenizer files copied from the init checkpoint."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assistant = assistant.to(torch.bfloat16)
    assistant.save_pretrained(out, safe_serialization=True)
    for name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        src = Path(init_dir) / name
        if src.exists():
            shutil.copy2(src, out / name)
    meta = {**extra_meta, "files": {p.name: sha256_file(p) for p in out.glob("*") if p.is_file()}}
    write_json_atomic(out / "mtp_export_manifest.json", meta)
    return out


def converter_supports_assistant(llama_cpp: str | Path) -> bool:
    """True if convert_hf_to_gguf.py mentions the assistant architecture (must be checked, not assumed)."""
    root = Path(llama_cpp)
    files = [root / "convert_hf_to_gguf.py", *sorted((root / "conversion").glob("*.py"))]  # newer layouts split it
    for f in files:
        if f.exists():
            txt = f.read_text(encoding="utf-8", errors="ignore")
            if any(k in txt for k in ("Gemma4UnifiedAssistant", "gemma4_unified_assistant", "Gemma4Assistant")):
                return True
    return False


def convert_to_gguf(llama_cpp: str | Path, hf_dir: str | Path, out_file: str | Path, outtype: str = "bf16") -> None:
    if not converter_supports_assistant(llama_cpp):
        raise RuntimeError("this llama.cpp checkout's converter does not recognise the Gemma4 assistant arch")
    subprocess.run(
        ["python", str(Path(llama_cpp) / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(out_file),
         "--outtype", outtype],
        check=True,
    )


def quantize_q8_0(llama_cpp: str | Path, src: str | Path, dst: str | Path) -> None:
    exe = Path(llama_cpp) / "build" / "bin" / "llama-quantize"
    subprocess.run([str(exe), str(src), str(dst), "Q8_0"], check=True)


def gguf_tensor_inventory(path: str | Path) -> dict:
    """Tensor names/shapes/types of a GGUF (for checking pre/post projection and layers exported)."""
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    return {t.name: {"shape": [int(x) for x in t.shape], "type": t.tensor_type.name} for t in r.tensors}


def dump_inventory(path: str | Path, out_json: str | Path) -> None:
    inv = gguf_tensor_inventory(path)
    Path(out_json).write_text(json.dumps(inv, indent=2), encoding="utf-8")
