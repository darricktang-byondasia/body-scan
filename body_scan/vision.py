import inspect
from pathlib import Path

import cv2
import numpy as np

HAS_REMBG = False
_rembg_session = None

try:
    from rembg import new_session as _rembg_new_session
    from rembg import remove as _rembg_remove

    HAS_REMBG = True
except ImportError:
    pass

HAS_MEDIAPIPE = False
_pose_landmarker = None
try:
    import mediapipe as _mp

    HAS_MEDIAPIPE = True
except ImportError:
    pass

_MP_LANDMARKS = {
    "nose": 0,
    "l_shoulder": 11,
    "r_shoulder": 12,
    "l_elbow": 13,
    "r_elbow": 14,
    "l_wrist": 15,
    "r_wrist": 16,
    "l_hip": 23,
    "r_hip": 24,
    "l_knee": 25,
    "r_knee": 26,
    "l_ankle": 27,
    "r_ankle": 28,
}


def _get_pose_landmarker(models_dir: str = "./models"):
    global _pose_landmarker
    if _pose_landmarker is not None:
        return _pose_landmarker

    model_path = Path(models_dir) / "pose_landmarker_heavy.task"
    if not model_path.exists():
        model_path = Path(models_dir) / "pose_landmarker_full.task"
    if not model_path.exists():
        for p in Path(models_dir).parent.rglob("pose_landmarker*.task"):
            model_path = p
            break
    if not model_path.exists():
        return None

    opts = _mp.tasks.vision.PoseLandmarkerOptions(
        base_options=_mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )
    _pose_landmarker = _mp.tasks.vision.PoseLandmarker.create_from_options(opts)
    return _pose_landmarker


def _get_rembg_session():
    global _rembg_session
    if _rembg_session is None:
        for model in ("u2net_human_seg", "isnet-general-use", "u2net"):
            try:
                # Force CPU provider so ORT never attempts CUDA/TensorRT DLL loading.
                sig = inspect.signature(_rembg_new_session)
                if "providers" in sig.parameters:
                    _rembg_session = _rembg_new_session(model, providers=["CPUExecutionProvider"])
                else:
                    _rembg_session = _rembg_new_session(model)
                break
            except Exception:
                continue
    return _rembg_session


def _segment_rembg(img_bgr: np.ndarray) -> np.ndarray:
    from PIL import Image

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    session = _get_rembg_session()
    result = _rembg_remove(pil_img, session=session, only_mask=True)
    mask = np.array(result)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
    return (mask > 127).astype(np.uint8) * 255


def _segment_grabcut(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    gc_mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    rect = (
        max(1, int(w * 0.08)),
        max(1, int(h * 0.02)),
        max(2, int(w * 0.84)),
        max(2, int(h * 0.96)),
    )
    cv2.grabCut(img_bgr, gc_mask, rect, bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    return np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def segment_person(image_path: str) -> np.ndarray:
    """
    Return a binary (0/255) mask of the person.
    Uses rembg if available, otherwise falls back to GrabCut.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read {image_path}")

    if HAS_REMBG:
        mask = _segment_rembg(img)
    else:
        print("  [warn] rembg not installed -- falling back to GrabCut (less accurate)")
        mask = _segment_grabcut(img)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        clean = np.zeros_like(mask)
        cv2.drawContours(clean, [largest], -1, 255, cv2.FILLED)
        mask = clean
    return mask


def detect_pose(image_path: str, models_dir: str = "./models"):
    """
    Return dict {name: (px_x, px_y, visibility)} or None.
    Uses the new MediaPipe Tasks API (PoseLandmarker).
    """
    if not HAS_MEDIAPIPE:
        return None

    landmarker = _get_pose_landmarker(models_dir)
    if landmarker is None:
        print("  [warn] pose_landmarker*.task not found in models/")
        return None

    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect(mp_image)
    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        return None

    landmarks = result.pose_landmarks[0]
    out = {}
    for name, idx in _MP_LANDMARKS.items():
        lm = landmarks[idx]
        out[name] = (lm.x * w, lm.y * h, lm.visibility)
    return out


def anatomical_heights_from_landmarks(lm: dict) -> dict:
    """Derive pixel Y-coordinates for every measurement site."""
    if lm is None:
        return None

    y_shoulder = (lm["l_shoulder"][1] + lm["r_shoulder"][1]) / 2
    y_hip = (lm["l_hip"][1] + lm["r_hip"][1]) / 2
    y_knee = (lm["l_knee"][1] + lm["r_knee"][1]) / 2
    y_ankle = (lm["l_ankle"][1] + lm["r_ankle"][1]) / 2

    torso = y_hip - y_shoulder
    return {
        "neck": y_shoulder - torso * 0.12,
        "shoulder": y_shoulder,
        "chest": y_shoulder + torso * 0.28,
        "waist": y_shoulder + torso * 0.60,
        "belly": y_shoulder + torso * 0.72,
        "hip": y_hip,
        "thigh": y_hip + (y_knee - y_hip) * 0.30,
        "knee": y_knee,
        "calf": y_knee + (y_ankle - y_knee) * 0.38,
        "ankle": y_ankle,
    }


def anatomical_heights_fallback(y_top: int, y_bot: int) -> dict:
    """Hardcoded fractions when MediaPipe is unavailable."""
    h = y_bot - y_top
    return {
        "neck": y_top + h * 0.15,
        "shoulder": y_top + h * 0.18,
        "chest": y_top + h * 0.27,
        "waist": y_top + h * 0.42,
        "belly": y_top + h * 0.47,
        "hip": y_top + h * 0.52,
        "thigh": y_top + h * 0.68,
        "knee": y_top + h * 0.74,
        "calf": y_top + h * 0.85,
        "ankle": y_top + h * 0.94,
    }


def shoulder_breadth_from_landmarks(lm: dict, px_per_cm: float, gender: str = "male") -> float | None:
    """
    Estimate shoulder breadth directly from MediaPipe shoulder landmarks.

    MediaPipe's shoulder point sits at the shoulder *joint center*, which is
    medial (inward) relative to the acromion (outermost bone tip) that tailors
    measure.  Empirically the joint-center width must be scaled up:
      - Male:   ~1.06 (joint center ≈ acromion for broader shoulders)
      - Female: ~1.10 (joint center is noticeably inward on narrower frames)
    """
    if lm is None or px_per_cm <= 0:
        return None
    left_shoulder = lm.get("l_shoulder")
    right_shoulder = lm.get("r_shoulder")
    if left_shoulder is None or right_shoulder is None:
        return None
    # Only use if both landmarks have reasonable visibility
    if left_shoulder[2] < 0.5 or right_shoulder[2] < 0.5:
        return None
    width_px = abs(right_shoulder[0] - left_shoulder[0])
    if width_px < 5:
        return None
    scale = 1.10 if gender == "male" else 1.12
    return round((width_px / px_per_cm) * scale, 1)


def mask_body_extent(mask: np.ndarray):
    rows = np.where(mask.any(axis=1))[0]
    if len(rows) < 10:
        h = mask.shape[0]
        return int(h * 0.05), int(h * 0.95)
    return int(rows[0]), int(rows[-1])


def extract_widths_at_heights(mask: np.ndarray, heights: dict, height_cm: float) -> dict:
    """
    Measure body width (in cm) at each anatomical height.
    Averages over +-3 rows for noise robustness.
    """
    h, _ = mask.shape[:2]
    y_top, y_bot = mask_body_extent(mask)
    body_h_px = max(y_bot - y_top, 1)
    px_per_cm = body_h_px / height_cm

    result = {"body_h_px": body_h_px, "px_per_cm": round(px_per_cm, 3)}
    half_band = max(3, int(body_h_px * 0.005))

    for name, y_px in heights.items():
        y = int(np.clip(y_px, 0, h - 1))
        y_lo = max(0, y - half_band)
        y_hi = min(h, y + half_band + 1)

        ws = []
        for ry in range(y_lo, y_hi):
            cols = np.where(mask[ry] > 0)[0]
            if len(cols) > 1:
                ws.append(float(cols[-1] - cols[0]))
        if ws:
            result[f"{name}_width_cm"] = round(np.median(ws) / px_per_cm, 1)
    return result


def width_profile_from_mask(mask: np.ndarray, n: int = 60):
    """
    Normalized width profile for SMPL-X fitting.
    Returns (profile, body_h_px, y_top, y_bot).
    """
    y_top, y_bot = mask_body_extent(mask)
    body_h = max(y_bot - y_top, 1)
    ys = np.linspace(y_bot, y_top, n).astype(int)
    h_img = mask.shape[0]

    widths = []
    for y in np.clip(ys, 0, h_img - 1):
        cols = np.where(mask[y] > 0)[0]
        widths.append(float(cols[-1] - cols[0]) if len(cols) > 1 else 0.0)
    return np.array(widths) / body_h, body_h, y_top, y_bot
