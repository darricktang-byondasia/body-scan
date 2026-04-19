"""
Alibaba Cloud Function Compute HTTP entrypoint.

- POST JSON body = job payload.
- GET = health response.
- Optional local/custom-container mode: ``python -m body_scan.fc_handler``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from .model_bootstrap import ensure_models_downloaded
from .pipeline import run_scan

logger = logging.getLogger("body_scan.fc_handler")


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


def _models_dir() -> str:
    for key in ("MODELS_DIR", "BODY_SCAN_MODELS_DIR"):
        v = os.getenv(key, "").strip()
        if v:
            return v
    for candidate in ("/tmp/body-scan-models", "/app/models", "./models"):
        if Path(candidate).is_dir():
            return candidate
    return "/tmp/body-scan-models"


def _device() -> str:
    d = os.getenv("BODY_SCAN_DEVICE", "auto").strip().lower()
    return d if d in ("auto", "cpu", "cuda") else "auto"


def _output_dir() -> Path:
    base = os.getenv("BODY_SCAN_OUTPUT_DIR", "").strip() or "/tmp/body-scan-jobs"
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _download_image(url: str, destination: Path) -> None:
    try:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    except (HTTPError, URLError, TimeoutError) as e:
        raise RuntimeError(f"Failed downloading image from URL: {e}") from e

    if not data:
        raise RuntimeError("Downloaded image is empty")
    destination.write_bytes(data)


def _process_payload(payload: dict[str, Any], models_dir: str, output_dir: Path, device: str) -> dict[str, Any]:
    front_image_url = payload.get("front_image_url")
    side_image_url = payload.get("side_image_url")
    height_cm = payload.get("height_cm")
    weight_kg = payload.get("weight_kg")

    if not isinstance(front_image_url, str) or not front_image_url.strip():
        raise ValueError("Payload missing valid front_image_url")
    if not isinstance(side_image_url, str) or not side_image_url.strip():
        raise ValueError("Payload missing valid side_image_url")
    if not isinstance(height_cm, (int, float)):
        raise ValueError("Payload missing valid height_cm")
    if not isinstance(weight_kg, (int, float)):
        raise ValueError("Payload missing valid weight_kg")

    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = str(payload.get("job_id") or int(time.time() * 1000))

    with tempfile.TemporaryDirectory(prefix="body-scan-job-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        front_path = tmp_path / "front.jpg"
        side_path = tmp_path / "side.jpg"
        export_path = output_dir / f"{job_id}.glb"

        _download_image(front_image_url, front_path)
        _download_image(side_image_url, side_path)

        result = run_scan(
            front_path=str(front_path),
            side_path=str(side_path),
            height_cm=float(height_cm),
            weight_kg=float(weight_kg),
            models_dir=models_dir,
            export_path=str(export_path),
            device=device,
        )

    return {
        "job_id": job_id,
        "status": "completed",
        "input": payload,
        "result": result,
        "mesh_path": str(export_path),
    }


def _parse_event_to_payload(event: Any) -> dict[str, Any]:
    """Normalize HTTP event shapes into a job payload dict."""
    if event is None:
        raise ValueError("empty event")

    if isinstance(event, (bytes, bytearray)):
        event = event.decode("utf-8")

    if isinstance(event, str):
        event = event.strip()
        if not event:
            raise ValueError("empty event string")
        try:
            parsed: Any = json.loads(event)
        except json.JSONDecodeError as e:
            raise ValueError(f"event is not valid JSON: {e}") from e
        event = parsed

    if not isinstance(event, dict):
        raise ValueError("event must decode to a JSON object")

    # API Gateway HTTP trigger (common wrapper)
    if "body" in event and isinstance(event["body"], str):
        body_raw = event["body"]
        inner = json.loads(body_raw)
        if not isinstance(inner, dict):
            raise ValueError("HTTP body must be a JSON object")
        event = inner

    if not isinstance(event, dict):
        raise ValueError("payload must be a JSON object")

    return event


def _peek_http_method(event_dict: dict[str, Any]) -> str | None:
    m = event_dict.get("httpMethod") or event_dict.get("method")
    if m:
        return str(m).upper()
    rc = event_dict.get("requestContext")
    if isinstance(rc, dict):
        h = rc.get("http")
        if isinstance(h, dict) and h.get("method"):
            return str(h["method"]).upper()
    return None


def _event_dict_for_http_probe(event: Any) -> dict[str, Any] | None:
    try:
        if isinstance(event, dict):
            return event
        if isinstance(event, (bytes, bytearray)):
            event = event.decode("utf-8")
        if isinstance(event, str):
            raw = event.strip()
            if not raw:
                return None
            parsed: Any = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return None


def handler(event: Any, context: Any = None) -> dict[str, Any]:
    """
    Function Compute HTTP handler.
    """
    logging.basicConfig(level=os.getenv("BODY_SCAN_LOG_LEVEL", "INFO").upper(), format="%(message)s")
    request_id = getattr(context, "request_id", None) if context is not None else None
    if request_id:
        logger.info("request_id=%s", request_id)

    probe = _event_dict_for_http_probe(event)
    if probe is not None and _peek_http_method(probe) == "GET":
        return {"ok": True, "service": "body-scan-fc"}

    try:
        payload = _parse_event_to_payload(event)
    except Exception as e:
        logger.error("bad event: %s", e)
        return {"ok": False, "error": f"bad event: {e}"}

    models_dir = _models_dir()
    if not _truthy_env("BODY_SCAN_SKIP_MODEL_BOOTSTRAP"):
        if os.getenv("ALICLOUD_OSS_BUCKET", "").strip() or os.getenv("OSS_BUCKET_NAME", "").strip():
            try:
                ensure_models_downloaded(models_dir)
            except Exception as e:
                logger.error("model bootstrap failed: %s", e)
                return {"ok": False, "error": f"model bootstrap: {e}"}

    out_dir = _output_dir()
    try:
        record = _process_payload(
            payload,
            models_dir=models_dir,
            output_dir=out_dir,
            device=_device(),
        )
    except Exception as e:
        logger.error("job failed: %s", e)
        return {"ok": False, "error": str(e), "input": payload}

    return {"ok": True, "result_record": record}


def _http_json_response(handler: BaseHTTPRequestHandler, status: int, body: dict[str, Any]) -> None:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class _FcHttpHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/health", "/healthz"):
            _http_json_response(self, 200, {"ok": True, "service": "body-scan-fc"})
            return
        _http_json_response(self, 404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/", "/invoke", "/2015-03-31/functions/function/invocations"):
            _http_json_response(self, 404, {"ok": False, "error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            event = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as e:
            _http_json_response(self, 400, {"ok": False, "error": f"invalid JSON: {e}"})
            return
        try:
            body = handler(event, None)
        except Exception as e:
            logger.exception("handler error: %s", e)
            _http_json_response(self, 500, {"ok": False, "error": str(e)})
            return
        code = 200 if body.get("ok") else 500
        _http_json_response(self, code, body)

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


def run_http_server() -> None:
    """HTTP entrypoint for FC custom-container / long-lived mode."""
    logging.basicConfig(level=os.getenv("BODY_SCAN_LOG_LEVEL", "INFO").upper(), format="%(message)s")
    port = int(os.getenv("BODY_SCAN_HTTP_PORT") or os.getenv("PORT", "9000"))
    server = HTTPServer(("0.0.0.0", port), _FcHttpHandler)
    logger.info("listening on 0.0.0.0:%s", port)
    server.serve_forever()


def main() -> None:
    run_http_server()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
