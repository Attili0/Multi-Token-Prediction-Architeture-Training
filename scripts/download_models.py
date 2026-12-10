"""Idempotent, hash-verified download of every checkpoint (from scratch; nothing pre-existing is trusted).

Revisions are resolved to commit SHAs at download time and written to
``<datasets>/manifests/model_revisions.json``. Every LFS file is verified against the
SHA256 published by the Hub.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.io_utils import read_json, sha256_file, write_json_atomic  # noqa: E402

log = logging.getLogger("download_models")


def retry(fn, what: str, attempts: int = 40, base_delay: float = 5.0):
    """Retry transient network/TLS failures (e.g. an intermittent TLS-intercepting proxy) with backoff.

    Certificate verification is never disabled; partial downloads resume on the next attempt.
    """
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - any hub/httpx error is retried, final one is raised
            if i == attempts:
                raise
            delay = min(base_delay * i, 60.0)
            log.warning("%s failed (attempt %d/%d): %s: %s; retrying in %.0fs", what, i, attempts,
                        type(e).__name__, str(e)[:160], delay)
            time.sleep(delay)


def plan(cfg, include_base: bool, include_unsloth: bool, include_q4: bool, include_base_q8: bool = False):
    m, p = cfg.models, cfg.paths
    items = [
        dict(key="target_bf16", repo=m.target_id, dest=p.target_bf16, patterns=None),
        dict(key="assistant_init", repo=m.assistant_init_id, dest=p.assistant_init, patterns=None),
        dict(key="target_q8_gguf", repo=m.target_gguf_id, dest=p.target_q8_gguf_dir,
             patterns=[m.target_gguf_file, "README.md"]),
    ]
    if include_unsloth:
        items.append(dict(key="unsloth_mtp_gguf", repo=m.unsloth_gguf_id, dest=p.unsloth_mtp_dir,
                          patterns=list(m.unsloth_mtp_files) + ["MTP/README.md"]))
    if include_base:
        items.append(dict(key="google_base_reference", repo=m.google_base_id, dest=p.google_base_reference,
                          patterns=None))
    if include_base_q8:
        # Ceiling control: Google's own (censored) target in Q8_0, the model the original assistant was made for.
        items.append(dict(key="google_base_q8_gguf", repo=m.unsloth_gguf_id, dest=p.root / "source" / "unsloth-base-q8-gguf",
                          patterns=["gemma-4-12b-it-Q8_0.gguf"]))
    return items


def verify(api: HfApi, repo: str, sha: str, dest: Path, patterns: list[str] | None) -> dict:
    info = api.model_info(repo, revision=sha, files_metadata=True)
    files = {}
    for s in info.siblings or []:
        if patterns and not any(Path(s.rfilename).match(pt) or s.rfilename == pt for pt in patterns):
            continue
        local = dest / s.rfilename
        if not local.exists():
            raise FileNotFoundError(f"{repo}: {s.rfilename} missing after download")
        if s.size is not None and local.stat().st_size != s.size:
            raise ValueError(f"{repo}/{s.rfilename}: size {local.stat().st_size} != expected {s.size}")
        digest = sha256_file(local)
        expected = s.lfs.sha256 if s.lfs else None
        if expected and digest != expected:
            raise ValueError(f"{repo}/{s.rfilename}: sha256 {digest} != hub {expected}")
        files[s.rfilename] = {"size": local.stat().st_size, "sha256": digest, "hub_sha256_verified": bool(expected)}
    return {"commit": sha, "license": (info.card_data or {}).get("license") if info.card_data else None, "files": files}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--only", nargs="*", help="subset of keys to download")
    ap.add_argument("--include-base", action="store_true", help="also download google/gemma-4-12B-it (control)")
    ap.add_argument("--no-unsloth", action="store_true", help="skip the Unsloth MTP baseline GGUFs")
    ap.add_argument("--include-base-q8", action="store_true", help="also download the Unsloth Q8_0 GGUF of google/gemma-4-12B-it")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel file downloads; >1 broke behind a TLS-intercepting proxy (Errno 9)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    api = HfApi()
    manifest_path = cfg.paths.datasets / "manifests" / "model_revisions.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    for it in plan(cfg, args.include_base, not args.no_unsloth, False, args.include_base_q8):
        if args.only and it["key"] not in args.only:
            continue
        pinned = manifest.get(it["key"], {}).get("commit")
        sha = pinned or retry(lambda: api.model_info(it["repo"]).sha, f"resolve {it['repo']}")
        dest = Path(it["dest"])
        log.info("%s: %s @ %s -> %s", it["key"], it["repo"], sha, dest)
        if not args.verify_only:
            dest.mkdir(parents=True, exist_ok=True)
            retry(lambda it=it, sha=sha, dest=dest: snapshot_download(
                repo_id=it["repo"], revision=sha, local_dir=str(dest), allow_patterns=it["patterns"],
                max_workers=args.workers), f"download {it['repo']}")
        rec = retry(lambda it=it, sha=sha, dest=dest: verify(api, it["repo"], sha, dest, it["patterns"]),
                    f"verify {it['repo']}", attempts=5)
        manifest[it["key"]] = {"repo_id": it["repo"], "downloaded_at": dt.datetime.now(dt.UTC).isoformat(), **rec}
        write_json_atomic(manifest_path, manifest)
        log.info("%s verified (%d files)", it["key"], len(rec["files"]))
    log.info("manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
