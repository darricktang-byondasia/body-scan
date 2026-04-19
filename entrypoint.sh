#!/bin/sh
set -e

python -c "
import sys, logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
sys.path.insert(0, '/app')
from body_scan.model_bootstrap import ensure_models_downloaded
ensure_models_downloaded('/app/models')
"

exec "$@"
