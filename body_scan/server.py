"""FastAPI HTTP server for the Body Scan pipeline (ECS deployment).

Two-endpoint pattern:
  POST /scan              — enqueue a job, returns job_id immediately
  GET  /scan/{job_id}/events — SSE stream: polls status until complete/failed/timeout

POST /scan  JSON body:
  url_front_image  str    publicly accessible URL of the front-view photo
  url_side_image   str    publicly accessible URL of the side/profile-view photo
  height_cm        float  subject height in cm
  weight_kg        float  subject weight in kg
  gender           str    (optional) "male" | "female" | "neutral"
  age              int    (optional) subject age
  job_id           str    (optional) custom idempotency key

POST /scan  response:
  {"ok": true, "job_id": "abc123", "status": "queued", "events_url": "/scan/abc123/events"}

GET /scan/{job_id}/events  SSE events:
  event: status  — {"ok": true,  "job_id": "...", "status": "running"}
  event: result  — {"ok": true,  "job_id": "...", "result_record": { ... }}
  event: error   — {"ok": false, "job_id": "...", "error": "..."}
  event: timeout — {"ok": false, "job_id": "...", "status": "timeout"}
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .model_bootstrap import ensure_models_downloaded
from .pipeline import run_scan

load_dotenv()

logger = logging.getLogger("body_scan.server")

MODELS_DIR = Path(os.getenv("MODELS_DIR", "./models"))
OUTPUT_DIR = Path(os.getenv("BODY_SCAN_OUTPUT_DIR", "/tmp/body-scan-jobs"))
DEVICE = os.getenv("BODY_SCAN_DEVICE", "auto")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Body Scan API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Job state
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_JOB_TTL_SECONDS = 600  # evict completed/failed jobs after 10 minutes


@dataclass
class JobState:
    status: str = "queued"          # queued | running | completed | failed
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    result_record: dict[str, Any] | None = None
    error: str | None = None
    finished_at: float | None = None  # monotonic time, for TTL eviction


_jobs: dict[str, JobState] = {}
_jobs_lock = asyncio.Lock()
_models_ready = False


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class ScanRequest(BaseModel):
    url_front_image: str
    url_side_image: str
    height_cm: float
    weight_kg: float


# ---------------------------------------------------------------------------
# Startup — download models once into the volume
# ---------------------------------------------------------------------------

async def _evict_old_jobs() -> None:
    """Periodically remove completed/failed jobs older than _JOB_TTL_SECONDS."""
    while True:
        await asyncio.sleep(60)
        cutoff = time.monotonic() - _JOB_TTL_SECONDS
        async with _jobs_lock:
            stale = [jid for jid, s in _jobs.items() if s.finished_at and s.finished_at < cutoff]
            for jid in stale:
                del _jobs[jid]
        if stale:
            logger.debug("Evicted %d stale jobs", len(stale))


@app.on_event("startup")
async def start_background_tasks() -> None:
    asyncio.create_task(_evict_old_jobs())


@app.on_event("startup")
async def bootstrap_models() -> None:
    global _models_ready

    if os.getenv("BODY_SCAN_SKIP_MODEL_BOOTSTRAP", "").strip() in ("1", "true", "yes"):
        _models_ready = True
        logger.info("Model bootstrap skipped by BODY_SCAN_SKIP_MODEL_BOOTSTRAP.")
        return

    if not (os.getenv("ALICLOUD_OSS_BUCKET", "").strip() or os.getenv("OSS_BUCKET_NAME", "").strip()):
        _models_ready = True
        logger.info("Model bootstrap skipped: no OSS bucket configured, assuming models already present.")
        return

    logger.info("Downloading models to %s ...", MODELS_DIR)
    await asyncio.to_thread(ensure_models_downloaded, MODELS_DIR)
    _models_ready = True
    logger.info("Model bootstrap complete.")


# ---------------------------------------------------------------------------
# Scan job (blocking, runs in a thread)
# ---------------------------------------------------------------------------

def _run_scan_job(job_id: str, req: ScanRequest) -> dict[str, Any]:
    if not _models_ready:
        raise RuntimeError("Models not ready yet — try again shortly.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_path = OUTPUT_DIR / f"{job_id}.glb"

    with tempfile.TemporaryDirectory(prefix="body-scan-") as tmp_dir:
        tmp = Path(tmp_dir)
        front_path = tmp / "front.jpg"
        side_path = tmp / "side.jpg"

        for url, dest in [(str(req.url_front_image), front_path), (str(req.url_side_image), side_path)]:
            resp = httpx.get(url, timeout=30, follow_redirects=True)
            if resp.status_code != 200:
                raise RuntimeError(f"Failed to download image ({resp.status_code}): {url}")
            dest.write_bytes(resp.content)

        result = run_scan(
            front_path=str(front_path),
            side_path=str(side_path),
            height_cm=req.height_cm,
            weight_kg=req.weight_kg,
            models_dir=str(MODELS_DIR),
            export_path=str(export_path),
            device=DEVICE,
        )

    return {
        "job_id": job_id,
        "status": "completed",
        "input": {
            "height_cm": req.height_cm,
            "weight_kg": req.weight_kg,
            "url_front_image": str(req.url_front_image),
            "url_side_image": str(req.url_side_image),
        },
        "result": result,
    }


async def _execute_job(job_id: str, req: ScanRequest) -> None:
    async with _jobs_lock:
        _jobs[job_id].status = "running"
        _jobs[job_id].updated_at = _utc_now()

    try:
        result_record = await asyncio.to_thread(_run_scan_job, job_id, req)
    except Exception as exc:
        async with _jobs_lock:
            _jobs[job_id].status = "failed"
            _jobs[job_id].error = str(exc)
            _jobs[job_id].updated_at = _utc_now()
            _jobs[job_id].finished_at = time.monotonic()
        logger.exception("job_id=%s failed: %s", job_id, exc)
    else:
        async with _jobs_lock:
            _jobs[job_id].status = "completed"
            _jobs[job_id].result_record = result_record
            _jobs[job_id].updated_at = _utc_now()
            _jobs[job_id].finished_at = time.monotonic()
        logger.info("job_id=%s completed", job_id)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/scan")
async def create_scan(req: ScanRequest) -> dict[str, Any]:
    job_id = uuid4().hex

    async with _jobs_lock:
        if job_id in _jobs and _jobs[job_id].status in ("queued", "running"):
            raise HTTPException(status_code=409, detail=f"job_id '{job_id}' is already active")
        _jobs[job_id] = JobState()

    asyncio.create_task(_execute_job(job_id, req))
    logger.info("job_id=%s queued", job_id)

    return {
        "ok": True,
        "job_id": job_id,
        "status": "queued",
        "events_url": f"/scan/{job_id}/events",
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
                yield f"event: error\ndata: {json.dumps({'ok': False, 'job_id': job_id, 'status': 'not_found'})}\n\n"
                return

            if snapshot.status == "completed":
                payload = {"ok": True, "job_id": job_id, "result_record": snapshot.result_record}
                yield f"event: result\ndata: {json.dumps(payload)}\n\n"
                return

            if snapshot.status == "failed":
                yield f"event: error\ndata: {json.dumps({'ok': False, 'job_id': job_id, 'error': snapshot.error})}\n\n"
                return

            if asyncio.get_running_loop().time() >= deadline:
                yield f"event: timeout\ndata: {json.dumps({'ok': False, 'job_id': job_id, 'status': 'timeout'})}\n\n"
                return

            yield f"event: status\ndata: {json.dumps({'ok': True, 'job_id': job_id, 'status': snapshot.status})}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "models_ready": _models_ready}


def serve(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    import uvicorn
    uvicorn.run("body_scan.server:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    serve()
