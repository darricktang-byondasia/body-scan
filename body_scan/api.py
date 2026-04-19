from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from mangum import Mangum
from pydantic import BaseModel, Field

from .fc_handler import _device, _download_image, _models_dir, _output_dir, _truthy_env
from .fc_handler import handler as fc_native_handler
from .model_bootstrap import ensure_models_downloaded
from .pipeline import run_scan

logger = logging.getLogger("body_scan.api")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobState:
    status: str = "queued"  # queued | running | completed | failed
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    result_record: dict[str, Any] | None = None
    error: str | None = None


app = FastAPI(title="Body Scan API", version="1.0.0")
_jobs: dict[str, JobState] = {}
_jobs_lock = asyncio.Lock()
_models_ready = False


class ScanRequest(BaseModel):
    front_image_url: str = Field(min_length=1)
    side_image_url: str = Field(min_length=1)
    height_cm: float
    weight_kg: float
    job_id: str | None = None


def _run_scan_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Blocking scan execution, run in a worker thread."""
    if not _models_ready:
        raise RuntimeError("Model bootstrap not completed yet. Try again shortly.")
    models_dir = _models_dir()

    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    export_path = output_dir / f"{payload['job_id']}.glb"

    def _is_remote_image(path_or_url: str) -> bool:
        lower = path_or_url.strip().lower()
        return lower.startswith("http://") or lower.startswith("https://")

    with tempfile.TemporaryDirectory(prefix="body-scan-api-job-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        front_path = payload["front_image_url"]
        side_path = payload["side_image_url"]
        logger.info("job_id=%s scan started", payload["job_id"])

        if _is_remote_image(front_path):
            downloaded_front = tmp_path / "front.jpg"
            logger.info("job_id=%s downloading front image from URL", payload["job_id"])
            _download_image(front_path, downloaded_front)
            front_path = str(downloaded_front)
        if _is_remote_image(side_path):
            downloaded_side = tmp_path / "side.jpg"
            logger.info("job_id=%s downloading side image from URL", payload["job_id"])
            _download_image(side_path, downloaded_side)
            side_path = str(downloaded_side)

        result = run_scan(
            front_path=front_path,
            side_path=side_path,
            height_cm=float(payload["height_cm"]),
            weight_kg=float(payload["weight_kg"]),
            models_dir=models_dir,
            export_path=str(export_path),
            device=_device(),
        )
        logger.info("job_id=%s scan finished; mesh=%s", payload["job_id"], export_path)
    return {
        "job_id": payload["job_id"],
        "status": "completed",
        "input": {
            "height_cm": float(payload["height_cm"]),
            "weight_kg": float(payload["weight_kg"]),
            "front_image_url": payload["front_image_url"],
            "side_image_url": payload["side_image_url"],
        },
        "result": result,
        "mesh_path": str(export_path),
    }


@app.on_event("startup")
async def bootstrap_models_on_startup() -> None:
    """
    Warm models once per function instance.
    This runs during cold start, before serving scan requests.
    """
    global _models_ready

    if _truthy_env("BODY_SCAN_SKIP_MODEL_BOOTSTRAP"):
        _models_ready = True
        logger.info("Model bootstrap skipped by BODY_SCAN_SKIP_MODEL_BOOTSTRAP.")
        return

    # If OSS env is absent, assume models are pre-mounted/bundled.
    if not (os.getenv("ALICLOUD_OSS_BUCKET", "").strip() or os.getenv("OSS_BUCKET_NAME", "").strip()):
        _models_ready = True
        logger.info("Model bootstrap skipped: no OSS bucket env set; assuming models are already present.")
        return

    models_dir = _models_dir()
    logger.info("Model bootstrap starting: downloading models to %s", models_dir)
    await asyncio.to_thread(ensure_models_downloaded, models_dir)
    _models_ready = True
    logger.info("Model bootstrap complete: %s", models_dir)


async def _execute_job(job_id: str, payload: dict[str, Any]) -> None:
    async with _jobs_lock:
        state = _jobs[job_id]
        state.status = "running"
        state.updated_at = _utc_now_iso()
    logger.info("job_id=%s status=running", job_id)

    try:
        result_record = await asyncio.to_thread(_run_scan_job, payload)
    except Exception as e:  # pragma: no cover - guarded by endpoint tests
        async with _jobs_lock:
            state = _jobs[job_id]
            state.status = "failed"
            state.error = str(e)
            state.updated_at = _utc_now_iso()
        logger.exception("job_id=%s status=failed error=%s", job_id, e)
    else:
        async with _jobs_lock:
            state = _jobs[job_id]
            state.status = "completed"
            state.result_record = result_record
            state.updated_at = _utc_now_iso()
        logger.info("job_id=%s status=completed", job_id)


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": True, "service": "body-scan-fastapi"}


@app.post("/scan")
async def create_scan(req: ScanRequest) -> dict[str, Any]:
    normalized_job_id = req.job_id.strip() if req.job_id else uuid4().hex

    async with _jobs_lock:
        if normalized_job_id in _jobs and _jobs[normalized_job_id].status in ("queued", "running"):
            raise HTTPException(status_code=409, detail=f"job_id '{normalized_job_id}' is already active")
        _jobs[normalized_job_id] = JobState()

    payload = req.model_dump()
    payload["job_id"] = normalized_job_id
    logger.info("job_id=%s accepted scan request", normalized_job_id)

    asyncio.create_task(_execute_job(normalized_job_id, payload))
    return {
        "ok": True,
        "job_id": normalized_job_id,
        "status": "queued",
        "events_url": f"/scan/{normalized_job_id}/events",
    }


@app.get("/scan/{job_id}/events")
async def scan_events(job_id: str, timeout_s: int = 900) -> StreamingResponse:
    async def event_stream():
        deadline = asyncio.get_running_loop().time() + max(1, timeout_s)
        while True:
            async with _jobs_lock:
                state = _jobs.get(job_id)
                snapshot = None if state is None else JobState(
                    status=state.status,
                    created_at=state.created_at,
                    updated_at=state.updated_at,
                    result_record=state.result_record,
                    error=state.error,
                )

            if snapshot is None:
                payload = {"ok": False, "job_id": job_id, "status": "not_found"}
                yield f"event: error\ndata: {json.dumps(payload)}\n\n"
                return

            if snapshot.status == "completed":
                payload = {
                    "ok": True,
                    "job_id": job_id,
                    "status": snapshot.status,
                    "result_record": snapshot.result_record,
                }
                yield f"event: result\ndata: {json.dumps(payload)}\n\n"
                return

            if snapshot.status == "failed":
                payload = {
                    "ok": False,
                    "job_id": job_id,
                    "status": snapshot.status,
                    "error": snapshot.error,
                }
                yield f"event: error\ndata: {json.dumps(payload)}\n\n"
                return

            if asyncio.get_running_loop().time() >= deadline:
                payload = {"ok": False, "job_id": job_id, "status": "timeout"}
                yield f"event: timeout\ndata: {json.dumps(payload)}\n\n"
                return

            payload = {"ok": True, "job_id": job_id, "status": snapshot.status}
            yield f"event: status\ndata: {json.dumps(payload)}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


_mangum_handler = Mangum(app)


def _normalize_fc_event(event: dict) -> dict:
    """Map Alibaba FC HTTP trigger fields to API Gateway v1 format for Mangum.

    FC 3.0 HTTP trigger shape:
      rawPath, queryParameters, headers, body, isBase64Encoded,
      requestContext: { httpMethod, ... }

    Mangum API GW v1 expects:
      path, queryStringParameters, httpMethod, resource
    """
    if "path" in event and "httpMethod" in event:
        return event  # already in a format Mangum recognizes

    normalized = dict(event)

    # rawPath → path (required by Mangum API GW v1 detection)
    if "rawPath" in normalized:
        normalized.setdefault("path", normalized["rawPath"])

    # queryParameters → queryStringParameters
    if "queryParameters" in normalized and "queryStringParameters" not in normalized:
        normalized["queryStringParameters"] = normalized.pop("queryParameters")

    # resource must be present for API GW v1 detection
    normalized.setdefault("resource", normalized.get("path", "/"))

    # httpMethod is nested under requestContext in FC 3.0
    if "httpMethod" not in normalized:
        rc = normalized.get("requestContext") or {}
        http = rc.get("http") or {}
        method = rc.get("httpMethod") or rc.get("method") or http.get("method") or "GET"
        normalized["httpMethod"] = method

    return normalized


def handler(event: Any, context: Any) -> Any:
    """FC HTTP handler. Normalizes FC event shape before delegating to Mangum/FastAPI."""
    # Deserialize bytes/string payloads
    if isinstance(event, (bytes, bytearray)):
        event = json.loads(event.decode("utf-8"))
    elif isinstance(event, str):
        event = json.loads(event)

    if isinstance(event, dict):
        event = _normalize_fc_event(event)

    try:
        return _mangum_handler(event, context)
    except Exception as exc:
        # Last resort: fall back to the synchronous native FC handler for
        # any event shape Mangum still cannot parse after normalization.
        message = str(exc).lower()
        if isinstance(exc, RuntimeError) and "unable to infer a handler" in message:
            return fc_native_handler(event, context)
        if isinstance(exc, KeyError) and str(exc).strip("'\"") in ("path", "resource"):
            return fc_native_handler(event, context)
        raise

