"""Requires a built llama.cpp + downloaded GGUFs; skipped (visibly) otherwise."""

import os
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("GEMMA4_MTP_ROOT", "/nonexistent"))
SERVER = ROOT / "llama.cpp/build/bin/llama-server"
pytestmark = [pytest.mark.llamacpp, pytest.mark.skipif(not SERVER.exists(), reason="llama.cpp not built")]


def test_server_lists_mtp_flags():
    import subprocess

    out = subprocess.run([str(SERVER), "--help"], capture_output=True, text=True)
    assert "spec-type" in out.stdout + out.stderr


def test_adapted_gguf_inventory_complete():
    from gemma4_mtp.gguf_export import gguf_tensor_inventory

    g = ROOT / "export/gguf/mtp-trevorjs-adapted-BF16.gguf"
    if not g.exists():
        pytest.skip("adapted GGUF not exported yet")
    names = " ".join(gguf_tensor_inventory(g))
    assert "pre" in names.lower() and "post" in names.lower()
