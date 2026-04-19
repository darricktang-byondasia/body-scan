import json

from body_scan.fc_handler import _parse_event_to_payload, handler


def test_parse_direct_payload():
    p = {
        "front_image_url": "https://example.com/a.jpg",
        "side_image_url": "https://example.com/b.jpg",
        "height_cm": 180,
        "weight_kg": 75,
    }
    assert _parse_event_to_payload(p) == p


def test_parse_json_string():
    p = {
        "front_image_url": "https://example.com/a.jpg",
        "side_image_url": "https://example.com/b.jpg",
        "height_cm": 180,
        "weight_kg": 75,
    }
    out = _parse_event_to_payload(json.dumps(p))
    assert out == p


def test_parse_api_gateway_style():
    p = {
        "front_image_url": "https://example.com/a.jpg",
        "side_image_url": "https://example.com/b.jpg",
        "height_cm": 180,
        "weight_kg": 75,
    }
    wrapped = {"body": json.dumps(p), "isBase64Encoded": False}
    assert _parse_event_to_payload(wrapped) == p


def test_handler_http_get_health():
    out = handler({"httpMethod": "GET", "path": "/"}, None)
    assert out == {"ok": True, "service": "body-scan-fc"}


def test_handler_http_get_health_request_context_shape():
    out = handler({"requestContext": {"http": {"method": "GET"}}}, None)
    assert out["ok"] is True


