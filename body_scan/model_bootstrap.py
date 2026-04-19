"""
Download and verify model artifacts from OSS (same manifest as ``scripts/download_models.py``).

Used on Function Compute when ``MODELS_DIR`` has no (or stale) files: set ``ALICLOUD_OSS_ENDPOINT``
and ``ALICLOUD_OSS_BUCKET`` (or aliases below) plus OSS access credentials.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import oss2

from .config import ConfigError, resolve_alicloud_access_key, resolve_alicloud_secret_key

logger = logging.getLogger(__name__)


def _normalize_oss_endpoint(raw: str) -> str:
    s = raw.strip()
    if s.startswith("https://"):
        s = s[8:]
    if s.startswith("http://"):
        s = s[7:]
    return s.rstrip("/")


def resolve_oss_endpoint() -> str:
    for name in ("ALICLOUD_OSS_ENDPOINT", "OSS_ENDPOINT", "ALIBABA_OSS_ENDPOINT"):
        v = os.getenv(name, "").strip()
        if v:
            return _normalize_oss_endpoint(v)
    raise ConfigError(
        "Missing OSS endpoint: set ALICLOUD_OSS_ENDPOINT or OSS_ENDPOINT (host only or https URL)."
    )


def resolve_oss_bucket() -> str:
    for name in ("ALICLOUD_OSS_BUCKET", "OSS_BUCKET_NAME", "ALIBABA_OSS_BUCKET"):
        v = os.getenv(name, "").strip()
        if v:
            return v
    raise ConfigError("Missing OSS bucket: set ALICLOUD_OSS_BUCKET or OSS_BUCKET_NAME.")


def _get_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must be a JSON object: {path}")
    return data


def _validate_entry(model_id: str, info: dict[str, Any]) -> None:
    required_keys = {"filename", "oss_path", "sha256"}
    missing = sorted(required_keys - set(info.keys()))
    if missing:
        raise ValueError(f"Manifest entry '{model_id}' missing required keys: {missing}")
    if not str(info["sha256"]).strip() or str(info["sha256"]).startswith("REPLACE_WITH_REAL"):
        raise ValueError(f"Manifest entry '{model_id}' has placeholder sha256. Update models.json first.")


def download_models(
    manifest_path: Path,
    model_dir: Path,
    endpoint: str,
    bucket_name: str,
    *,
    log: logging.Logger | None = None,
) -> None:
    """Download all entries from manifest; skip files that already match sha256."""
    log = log or logger
    endpoint = _normalize_oss_endpoint(endpoint)
    access_key = resolve_alicloud_access_key()
    secret_key = resolve_alicloud_secret_key()

    auth = oss2.Auth(access_key, secret_key)
    bucket = oss2.Bucket(auth, endpoint, bucket_name)

    manifest = _load_manifest(manifest_path)
    model_dir.mkdir(parents=True, exist_ok=True)

    ok_count = 0
    for model_id, info in manifest.items():
        if not isinstance(info, dict):
            raise ValueError(f"Manifest entry '{model_id}' must be a JSON object.")
        _validate_entry(model_id, info)

        local_rel = info.get("local_path") or info["filename"]
        local_path = model_dir / str(local_rel)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        expected_sha = str(info["sha256"]).strip().lower()
        oss_path = str(info["oss_path"]).strip()

        if local_path.exists():
            current_sha = _get_sha256(local_path)
            if current_sha == expected_sha:
                log.info("[OK] %s: already up to date", model_id)
                ok_count += 1
                continue
            log.warning("[WARN] %s: checksum mismatch, re-downloading", model_id)

        log.info("[DL] %s: oss://%s/%s -> %s", model_id, bucket_name, oss_path, local_path)
        bucket.get_object_to_file(oss_path, str(local_path))

        downloaded_sha = _get_sha256(local_path)
        if downloaded_sha != expected_sha:
            raise RuntimeError(
                f"Checksum verification failed for '{model_id}'. "
                f"expected={expected_sha} got={downloaded_sha}"
            )
        log.info("[OK] %s: downloaded and verified", model_id)
        ok_count += 1

    log.info("Model bootstrap done: verified %s/%s artifacts.", ok_count, len(manifest))


def default_manifest_path() -> Path:
    """``models.json`` next to package root (e.g. ``/code/models.json`` on FC)."""
    return Path(__file__).resolve().parent.parent / "models.json"


def ensure_models_downloaded(models_dir: str | Path, *, manifest_path: Path | None = None) -> None:
    """
    Ensure all manifest artifacts exist under ``models_dir`` (download from OSS if missing/stale).

    Raises ``ConfigError`` if OSS env is incomplete.
    """
    mp = manifest_path or default_manifest_path()
    if not mp.is_file():
        raise FileNotFoundError(f"Model manifest not found: {mp}")

    endpoint = resolve_oss_endpoint()
    bucket = resolve_oss_bucket()
    download_models(mp, Path(models_dir), endpoint, bucket, log=logger)
