"""
FC3 placeholder when using ``custom.debian11`` + ``customRuntimeConfig`` HTTP server.

The runtime serves traffic via ``python -m body_scan.fc_handler`` on the configured port;
this handler is required by the platform but not used for HTTP-triggered requests.
"""


def handler(event, context):  # noqa: ARG001
    return {"ok": True, "note": "use HTTP trigger; custom runtime handles requests"}
