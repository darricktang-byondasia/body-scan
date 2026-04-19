import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(message)s")
sys.path.insert(0, "/app")

from body_scan.model_bootstrap import ensure_models_downloaded  # noqa: E402

ensure_models_downloaded("/app/models")
