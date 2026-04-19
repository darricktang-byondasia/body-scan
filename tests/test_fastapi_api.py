import json

from fastapi.testclient import TestClient

import body_scan.api as api


def test_healthz():
    client = TestClient(api.app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True


def test_create_scan_and_sse_result(monkeypatch):
    client = TestClient(api.app)

    # Keep tests deterministic and fast.
    async def _no_sleep(_: float):
        return None

    monkeypatch.setattr(api.asyncio, "sleep", _no_sleep)

    def _fake_run_scan_job(payload):
        return {
            "job_id": payload["job_id"],
            "status": "completed",
            "input": {
                "height_cm": payload["height_cm"],
                "weight_kg": payload["weight_kg"],
                "front_image_url": payload["front_image_url"],
                "side_image_url": payload["side_image_url"],
            },
            "result": {"waist_cm": 80.0},
            "mesh_path": "/tmp/fake.glb",
        }

    monkeypatch.setattr(api, "_run_scan_job", _fake_run_scan_job)

    payload = {
        "front_image_url": "https://example.com/front.jpg",
        "side_image_url": "https://example.com/side.jpg",
        "height_cm": 180,
        "weight_kg": 75,
    }
    create_resp = client.post("/scan", json=payload)
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["ok"] is True
    job_id = created["job_id"]

    with client.stream("GET", f"/scan/{job_id}/events?timeout_s=3") as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(chunk for chunk in stream_resp.iter_text())
        assert "event: result" in body
        data_line = next(line for line in body.splitlines() if line.startswith("data: "))
        event_payload = json.loads(data_line[len("data: ") :])
        assert event_payload["ok"] is True
        assert event_payload["job_id"] == job_id
        assert event_payload["result_record"]["status"] == "completed"


def test_sse_not_found():
    client = TestClient(api.app)
    with client.stream("GET", "/scan/not-a-real-job/events?timeout_s=1") as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(chunk for chunk in stream_resp.iter_text())
        assert "event: error" in body
        assert '"status": "not_found"' in body

