# Body Scan

[![CI](https://github.com/byond-asia/body-scan2/actions/workflows/ci.yml/badge.svg)](https://github.com/byond-asia/body-scan2/actions/workflows/ci.yml)
[![Deploy](https://github.com/byond-asia/body-scan2/actions/workflows/deploy.yml/badge.svg)](https://github.com/byond-asia/body-scan2/actions/workflows/deploy.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Two-view body measurement pipeline. Given a front and side photo with height and weight, it produces circumference measurements (neck, shoulder, chest, waist, hip, thigh, calf), body fat percentage, and an exportable 3-D mesh.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [CLI](#cli)
  - [HTTP API](#http-api)
  - [Benchmark](#benchmark)
- [API Reference](#api-reference)
- [Backend Integration](#backend-integration)
- [Deployment (ECS + Docker)](#deployment-ecs--docker)
- [Development](#development)

---

## How It Works

```
Front photo ──┐
              ├─► Segmentation ──► Silhouette profiles
Side photo  ──┘        │
                        ├─► Pose landmarks (MediaPipe)
                        ├─► Visual estimates (Qwen-VL)
                        └─► SMPL-X 3-D fitting
                                   │
                              Mesh measurements
                                   │
                         Calibration & post-processing
                         (BMI adjustment · depth boost ·
                          Qwen blend · anthro clamp)
                                   │
                           Body measurements + BF%
```

| Step | Technology |
|---|---|
| Background removal | rembg |
| Pose & landmarks | MediaPipe BlazePose |
| Visual estimation | Qwen-VL Max |
| 3-D body model | SMPL-X (30 shape components) |
| Optimiser | L-BFGS-B, 3-pass multi-start |
| Deployment | Alibaba Cloud ECS · Docker · FastAPI |

---

## Prerequisites

- Python 3.10 or later
- Alibaba Cloud credentials (OSS for model storage, optional for local use)
- `QWEN_API_KEY` — Qwen-VL API key ([DashScope](https://dashscope.aliyun.com/))

---

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Download model artifacts

Model files are defined in `models.json` and pulled from Alibaba OSS with checksum verification.

```bash
python scripts/download_models.py
```

Required environment variables (or `.env` at the repo root):

```env
ALICLOUD_ACCESS_KEY=your_access_key
ALICLOUD_SECRET_KEY=your_secret_key
ALICLOUD_OSS_ENDPOINT=oss-ap-southeast-3.aliyuncs.com
ALICLOUD_OSS_BUCKET=your-bucket-name
```

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `QWEN_API_KEY` | — | DashScope API key for Qwen-VL |
| `ALICLOUD_ACCESS_KEY` | — | Alibaba Cloud access key |
| `ALICLOUD_SECRET_KEY` | — | Alibaba Cloud secret key |
| `ALICLOUD_OSS_ENDPOINT` | — | OSS endpoint |
| `ALICLOUD_OSS_BUCKET` | — | OSS bucket name |
| `MODELS_DIR` | `./models` | Local path for model files |
| `BODY_SCAN_DEVICE` | `auto` | Compute device: `auto` / `cpu` / `cuda` |
| `BODY_SCAN_SKIP_MODEL_BOOTSTRAP` | — | Set to `1` to skip OSS download on startup |

---

## Usage

### CLI

```bash
python main.py \
  --front  data/deckson/front.jpeg \
  --side   data/deckson/side.jpeg \
  --height-cm 183 \
  --weight-kg 76 \
  --models-dir ./models \
  --export outputs/output_body.glb \
  --device auto
```

### HTTP API

Start the local development server:

```bash
python -m body_scan.server   # multipart upload endpoint on :8000
```

**Submit a scan:**

```bash
curl -X POST http://localhost:8000/scan \
  -F "front_image=@front.jpg" \
  -F "side_image=@side.jpg" \
  -F "height_cm=183" \
  -F "weight_kg=76" \
  --no-buffer
```

### Benchmark

```bash
python -m scripts.benchmark_actual \
  --all-children \
  --ariana-set both \
  --save-json outputs/benchmarks/benchmark_results.json
```

---

## API Reference

### `POST /scan`

Accepts a multipart form upload. Returns a **Server-Sent Events (SSE)** stream — keep the connection open until the `complete` or `error` event.

**Form fields:**

| Field | Type | Required | Description |
|---|---|---|---|
| `front_image` | file | yes | Front-view photo |
| `side_image` | file | yes | Side/profile-view photo |
| `height_cm` | float | yes | Height in centimetres |
| `weight_kg` | float | yes | Weight in kilograms |
| `gender` | string | no | `male` / `female` / `neutral` |
| `age` | int | no | Age in years |

**SSE events:**

```
data: {"status": "processing", "step": "segmentation",   "label": "Removing background & extracting silhouette"}
data: {"status": "processing", "step": "pose_detection", "label": "Detecting body pose & landmarks"}
data: {"status": "processing", "step": "qwen_profile",   "label": "Estimating measurements with Qwen VL"}
data: {"status": "processing", "step": "mesh_fitting",   "label": "Fitting 3-D body model (SMPL-X)"}
data: {"status": "processing", "step": "calibration",    "label": "Calibrating & validating measurements"}
data: {"status": "complete",   "result": { ... }}
```

**Result shape:**

```json
{
  "body_fat_pct": 14.2,
  "bmi": 22.7,
  "gender": "male",
  "measurements": {
    "neck_cm": 38.5,
    "shoulder_cm": 49.0,
    "upper_arm_cm": 30.2,
    "upper_chest_cm": 92.0,
    "waist_cm": 82.0,
    "hip_cm": 94.0,
    "thigh_cm": 57.0,
    "calf_cm": 38.5
  }
}
```

**Error event:**

```json
{"status": "error", "message": "...", "detail": "..."}
```

---

### `GET /health`

Health check. Returns `{"status": "ok"}`.

---

## Backend Integration

The service runs at `http://<PUBLIC_IP>:8000`. Call `POST /scan` with a multipart form and consume the SSE stream.

> The scan takes 30–60 seconds. The SSE stream keeps the connection alive with progress events and a `: keep-alive` comment every second.

### Python (httpx + SSE)

```python
import httpx

BODY_SCAN_URL = "http://<PUBLIC_IP>:8000/scan"

def run_scan(front_path: str, side_path: str, height_cm: float, weight_kg: float):
    with open(front_path, "rb") as f, open(side_path, "rb") as s:
        with httpx.stream(
            "POST",
            BODY_SCAN_URL,
            files={
                "front_image": ("front.jpg", f, "image/jpeg"),
                "side_image":  ("side.jpg",  s, "image/jpeg"),
            },
            data={"height_cm": height_cm, "weight_kg": weight_kg},
            timeout=120,
        ) as response:
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                import json
                event = json.loads(line[5:].strip())
                if event["status"] == "complete":
                    return event["result"]
                if event["status"] == "error":
                    raise RuntimeError(event["message"])
```

### Node.js (fetch + SSE)

```js
const FormData = require('form-data');
const fs = require('fs');
const fetch = require('node-fetch');

const BODY_SCAN_URL = 'http://<PUBLIC_IP>:8000/scan';

async function runScan(frontPath, sidePath, heightCm, weightKg) {
  const form = new FormData();
  form.append('front_image', fs.createReadStream(frontPath));
  form.append('side_image',  fs.createReadStream(sidePath));
  form.append('height_cm',   String(heightCm));
  form.append('weight_kg',   String(weightKg));

  const res = await fetch(BODY_SCAN_URL, { method: 'POST', body: form });
  const text = await res.text();

  for (const line of text.split('\n')) {
    if (!line.startsWith('data:')) continue;
    const event = JSON.parse(line.slice(5).trim());
    if (event.status === 'complete') return event.result;
    if (event.status === 'error')    throw new Error(event.message);
  }
}
```

### curl

```bash
curl -X POST http://<PUBLIC_IP>:8000/scan \
  -F "front_image=@front.jpg" \
  -F "side_image=@side.jpg" \
  -F "height_cm=183" \
  -F "weight_kg=76" \
  --no-buffer
```

---

## Deployment (ECS + Docker)

The service runs as a Docker container on Alibaba Cloud ECS, built and deployed via GitHub Actions on every push to `main`.

### Local build

```bash
docker build .
docker compose up
```

### Production build (models baked into image)

Models are downloaded from OSS during `docker build` using BuildKit secrets — credentials are never stored in any image layer.

```bash
docker build \
  --build-arg DOWNLOAD_MODELS=1 \
  --secret id=ALICLOUD_ACCESS_KEY,env=ALICLOUD_ACCESS_KEY \
  --secret id=ALICLOUD_SECRET_KEY,env=ALICLOUD_SECRET_KEY \
  --secret id=ALICLOUD_OSS_ENDPOINT,env=ALICLOUD_OSS_ENDPOINT \
  --secret id=ALICLOUD_OSS_BUCKET,env=ALICLOUD_OSS_BUCKET \
  .
```

### CI/CD

Push to `main` triggers `.github/workflows/deploy.yml`:

1. Checks out code and copies it to the ECS server via SCP
2. SSHes into ECS and runs `docker build` with `DOWNLOAD_MODELS=1`
3. Stops the old container and starts the new one on port `8000`

**Required GitHub secrets:**

| Secret | Description |
|---|---|
| `ACCESS_KEY_ID` | Alibaba RAM access key |
| `ACCESS_KEY_SECRET` | Alibaba RAM secret key |
| `OSS_ENDPOINT` | OSS endpoint |
| `OSS_BUCKET_NAME` | OSS bucket |
| `QWEN_API_KEY` | Qwen-VL API key |
| `ECS_HOST` | ECS public IP |
| `ECS_SSH_USER` | SSH user (e.g. `root`) |
| `ECS_SSH_KEY` | Private SSH key for the ECS instance |

---

## Development

```bash
# Lint
ruff check .

# Tests
pytest

# View an exported mesh
python scripts/view_mesh.py outputs/output_body.glb
# Opens viewer at http://localhost:8080

# Benchmark device speed (CPU vs CUDA)
python -m scripts.benchmark_device_speed --all-children --repeats 1 \
  --save-json outputs/benchmarks/device_speed.json
```
