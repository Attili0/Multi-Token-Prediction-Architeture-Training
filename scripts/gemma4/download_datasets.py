"""Stream the corpus sources into raw JSONL shards with provenance (revision, license, hashes).

Only as many documents as the token budget needs are read (streaming); datasets are never
downloaded whole. Run scripts/gemma4/build_corpus.py afterwards to tokenize and split.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from huggingface_hub import HfApi  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.dataset_builder import SOURCES, stream_source  # noqa: E402
from gemma4_mtp.io_utils import sha256_file, write_json_atomic  # noqa: E402

log = logging.getLogger("download_datasets")
CHARS_PER_TOKEN = 3.2  # conservative estimate; exact tokenization happens in build_corpus
HEADROOM = 1.5  # collect extra docs: some are dropped (template failures, val/test, too short)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    args = ap.parse_args()
    cfg = config_from_args(args)
    api = HfApi()
    manifest = {"created_at": dt.datetime.now(dt.UTC).isoformat(), "sources": {}}
    for source, frac in cfg.corpus.proportions.items():
        spec = SOURCES[source]
        out = cfg.paths.datasets / cfg.corpus.raw_subdir / source / "docs.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        budget_chars = frac * cfg.corpus.target_tokens * CHARS_PER_TOKEN * HEADROOM
        info = api.dataset_info(spec["repo"])
        n, chars = 0, 0
        log.info("%s <- %s (%s) budget ~%.1fM chars", source, spec["repo"], spec["name"], budget_chars / 1e6)
        with open(out, "w", encoding="utf-8") as f:
            for doc in stream_source(source):
                f.write(json.dumps(dataclasses.asdict(doc), ensure_ascii=False) + "\n")
                n += 1
                chars += len(doc.text or "") + sum(len(m["content"]) for m in (doc.messages or []))
                if chars >= budget_chars:
                    break
        manifest["sources"][source] = {
            "repo_id": spec["repo"], "config": spec["name"], "split": spec["split"],
            "dataset_commit": info.sha, "license": (info.card_data or {}).get("license") if info.card_data else None,
            "docs": n, "chars": chars, "file": str(out), "sha256": sha256_file(out),
            "attribution_note": "Wikipedia text is CC-BY-SA-3.0/GFDL: keep attribution when redistributing derived data."
            if "wikipedia" in source else None,
        }
    mname = "dataset_manifest.json" if cfg.corpus.raw_subdir == "raw" else f"dataset_manifest_{cfg.corpus.raw_subdir}.json"
    write_json_atomic(cfg.paths.datasets / "manifests" / mname, manifest)
    log.info("done")


if __name__ == "__main__":
    main()
