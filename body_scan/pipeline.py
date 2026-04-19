import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .modeling import (
    fit_smplx as fit_smplx_impl,
)
from .modeling import (
    measure_mesh as measure_mesh_impl,
)
from .modeling import (
    resolve_compute_device as resolve_compute_device_impl,
)
from .postprocess import (
    apply_clothing_adjustment as _apply_clothing_adjustment_impl,
)
from .postprocess import (
    blend_with_qwen_estimates as _blend_with_qwen_estimates_impl,
)
from .postprocess import (
    calibrate_measurements as _calibrate_measurements_impl,
)
from .postprocess import (
    clamp_by_anthropometric_tables as _clamp_by_anthropometric_tables_impl,
)
from .postprocess import (
    correct_mesh_underfit as _correct_mesh_underfit_impl,
)
from .postprocess import (
    cross_validate_proportions as _cross_validate_proportions_impl,
)
from .postprocess import (
    estimate_body_fat as estimate_body_fat_impl,
)
from .qwen_vision import qwen_estimate_profile as _qwen_estimate_profile_impl
from .vision import (
    HAS_MEDIAPIPE as HAS_MEDIAPIPE_IMPL,
)
from .vision import (
    HAS_REMBG as HAS_REMBG_IMPL,
)
from .vision import (
    anatomical_heights_fallback as anatomical_heights_fallback_impl,
)
from .vision import (
    anatomical_heights_from_landmarks as anatomical_heights_from_landmarks_impl,
)
from .vision import (
    detect_pose as detect_pose_impl,
)
from .vision import (
    extract_widths_at_heights as extract_widths_at_heights_impl,
)
from .vision import (
    mask_body_extent as mask_body_extent_impl,
)
from .vision import (
    segment_person as segment_person_impl,
)
from .vision import (
    shoulder_breadth_from_landmarks as shoulder_breadth_from_landmarks_impl,
)
from .vision import (
    width_profile_from_mask as width_profile_from_mask_impl,
)

warnings.filterwarnings("ignore", category=UserWarning)

HAS_REMBG = HAS_REMBG_IMPL
HAS_MEDIAPIPE = HAS_MEDIAPIPE_IMPL


def segment_person(image_path: str) -> np.ndarray:
    return segment_person_impl(image_path)


def detect_pose(image_path: str, models_dir: str = "./models"):
    return detect_pose_impl(image_path, models_dir)


def anatomical_heights_from_landmarks(lm: dict) -> dict:
    return anatomical_heights_from_landmarks_impl(lm)


def anatomical_heights_fallback(y_top: int, y_bot: int) -> dict:
    return anatomical_heights_fallback_impl(y_top, y_bot)


def _mask_body_extent(mask: np.ndarray):
    return mask_body_extent_impl(mask)


def extract_widths_at_heights(mask: np.ndarray, heights: dict, height_cm: float) -> dict:
    return extract_widths_at_heights_impl(mask, heights, height_cm)


def width_profile_from_mask(mask: np.ndarray, n: int = 60):
    return width_profile_from_mask_impl(mask, n)


def shoulder_breadth_from_landmarks(lm: dict, px_per_cm: float, gender: str = "male"):
    return shoulder_breadth_from_landmarks_impl(lm, px_per_cm, gender)


def resolve_compute_device(device: str = "auto") -> str:
    return resolve_compute_device_impl(device)


def fit_smplx(
    models_dir: str,
    front_mask: np.ndarray,
    side_mask: np.ndarray,
    height_cm: float,
    weight_kg: float,
    gender: str = "male",
    device: str = "auto",
) -> dict:
    return fit_smplx_impl(models_dir, front_mask, side_mask, height_cm, weight_kg, gender, device)


def measure_mesh(mesh: trimesh.Trimesh, height_cm: float, weight_kg: float = 0.0) -> dict:
    return measure_mesh_impl(mesh, height_cm, weight_kg)


def estimate_body_fat(measurements: dict, height_cm: float, weight_kg: float, gender: str, age: int) -> dict:
    return estimate_body_fat_impl(measurements, height_cm, weight_kg, gender, age)


def _calibrate_measurements(m: dict, gender: str, qwen_waist: float | None = None) -> dict:
    return _calibrate_measurements_impl(m, gender, qwen_waist=qwen_waist)


def _clamp_by_anthropometric_tables(m: dict, height_cm: float, weight_kg: float, gender: str) -> dict:
    return _clamp_by_anthropometric_tables_impl(m, height_cm, weight_kg, gender)


def _cross_validate_proportions(m: dict) -> dict:
    return _cross_validate_proportions_impl(m)


def _apply_clothing_adjustment(m: dict, clothing_level: str) -> dict:
    return _apply_clothing_adjustment_impl(m, clothing_level)


def _blend_with_qwen_estimates(m: dict, qwen_est: dict, fit_loss: float = 0.0) -> dict:
    return _blend_with_qwen_estimates_impl(m, qwen_est, fit_loss)


def _run_qwen_profile(
    front_path: str,
    side_path: str,
    height_cm: float,
    weight_kg: float,
    gender: str | None,
    age: int | None,
) -> tuple[str, int, dict | None, str, str, float | None]:
    """Resolve demographics + Qwen measurements using a single Qwen call."""
    print("\nStep 2b/7  Qwen-VL profile estimation ...")
    qwen_profile = _qwen_estimate_profile_impl(front_path, side_path, height_cm, weight_kg)

    default_gender = gender if gender in ("male", "female") else "male"
    default_age = age if isinstance(age, int) and age > 0 else 25
    if qwen_profile is None:
        print(f"  Unavailable/invalid response, using defaults: gender={default_gender}, age={default_age}")
        return default_gender, default_age, None, "minimal", "default", None

    inferred_gender = qwen_profile.get("gender", default_gender)
    inferred_age = int(qwen_profile.get("age", default_age))
    confidence = qwen_profile.get("confidence_0_to_1")
    resolved_gender = gender if gender in ("male", "female") else inferred_gender
    resolved_age = age if isinstance(age, int) and age > 0 else inferred_age
    source = "qwen" if (gender not in ("male", "female") or not (isinstance(age, int) and age > 0)) else "user"
    print(f"  Inferred gender={inferred_gender}, age={inferred_age} (confidence={float(confidence or 0.0):.2f})")
    if source == "user":
        print(f"  Using user overrides: gender={resolved_gender}, age={resolved_age}")

    clothing_level = str(qwen_profile.get("clothing_level", "minimal")).strip().lower()
    clothing_level = clothing_level if clothing_level in ("minimal", "moderate", "heavy") else "minimal"
    measurements: dict[str, Any] = {}
    for key in (
        "neck_cm",
        "shoulder_cm",
        "upper_arm_cm",
        "upper_chest_cm",
        "waist_cm",
        "hip_cm",
        "thigh_cm",
        "calf_cm",
    ):
        val = qwen_profile.get(key)
        if isinstance(val, (int, float)):
            measurements[key] = float(val)
    if measurements:
        preview = ", ".join(f"{k}={v:.1f}" for k, v in sorted(measurements.items()))
        print(f"  Qwen estimates (clothing={clothing_level}): {preview}")
    else:
        measurements = None
    return resolved_gender, resolved_age, measurements, clothing_level, source, confidence


@dataclass
class ScanConfig:
    front_path: str
    side_path: str
    height_cm: float
    weight_kg: float
    models_dir: str = "./models"
    gender: str = "male"
    age: int = 25
    export_path: str = "outputs/output_body.glb"


def _log_runtime_capabilities() -> None:
    print("\n=== Multi-View Body Scanner v2 ===\n")
    print(f"  rembg:     {'YES' if HAS_REMBG else 'NO (install: pip install rembg[cpu])'}")
    print(f"  mediapipe: {'YES' if HAS_MEDIAPIPE else 'NO (install: pip install mediapipe)'}")


def _run_segmentation(front_path: str, side_path: str) -> tuple[np.ndarray, np.ndarray]:
    print("\nStep 1/7  Segmenting person ...")
    front_mask = segment_person(front_path)
    side_mask = segment_person(side_path)
    f_rows = np.where(front_mask.any(axis=1))[0]
    s_rows = np.where(side_mask.any(axis=1))[0]
    print(f"  Front mask: {len(f_rows)} body rows")
    print(f"  Side  mask: {len(s_rows)} body rows")
    return front_mask, side_mask


def _run_pose_detection(front_path: str, side_path: str, models_dir: str) -> tuple[dict | None, dict | None]:
    print("\nStep 2/7  Detecting pose landmarks ...")
    front_lm = detect_pose(front_path, models_dir)
    side_lm = detect_pose(side_path, models_dir)
    if front_lm:
        print(f"  Front: {len(front_lm)} landmarks detected")
    else:
        print("  Front: using fallback fractions")
    if side_lm:
        print(f"  Side:  {len(side_lm)} landmarks detected")
    else:
        print("  Side:  using fallback fractions")
    return front_lm, side_lm


def compute_silhouette_measurements(
    front_mask: np.ndarray,
    side_mask: np.ndarray,
    front_lm: dict | None,
    side_lm: dict | None,
    height_cm: float,
    weight_kg: float,
    gender: str = "male",
    verbose: bool = False,
) -> dict[str, Any]:
    """Front + side mask ellipse circumferences at anatomical heights + landmark shoulder."""
    if verbose:
        print("\nStep 3/7  Measuring silhouette widths + depths ...")
    f_top, f_bot = _mask_body_extent(front_mask)
    s_top, s_bot = _mask_body_extent(side_mask)

    f_heights = anatomical_heights_from_landmarks(front_lm) if front_lm else anatomical_heights_fallback(f_top, f_bot)
    s_heights = anatomical_heights_from_landmarks(side_lm) if side_lm else anatomical_heights_fallback(s_top, s_bot)
    f_widths = extract_widths_at_heights(front_mask, f_heights, height_cm)
    s_widths = extract_widths_at_heights(side_mask, s_heights, height_cm)

    sil_measurements: dict[str, Any] = {"height_cm": round(height_cm, 1), "weight_kg": round(weight_kg, 1)}
    for name in f_heights:
        fw = f_widths.get(f"{name}_width_cm")
        sw = s_widths.get(f"{name}_width_cm")
        if fw:
            sil_measurements[f"{name}_front_width_cm"] = fw
        if sw:
            sil_measurements[f"{name}_side_depth_cm"] = sw
        if fw and sw:
            a, b = fw / 2, sw / 2
            h_val = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
            circ = math.pi * (a + b) * (1 + 3 * h_val / (10 + math.sqrt(max(4 - 3 * h_val, 0))))
            sil_measurements[f"{name}_circ_silhouette_cm"] = round(circ, 1)

    px_per_cm = f_widths.get("px_per_cm", 0.0)
    lm_shoulder = shoulder_breadth_from_landmarks(front_lm, px_per_cm, gender)
    if lm_shoulder is not None:
        sil_measurements["shoulder_breadth_landmark_cm"] = lm_shoulder
        if verbose:
            print(f"  shoulder_breadth_landmark_cm = {lm_shoulder}")

    if verbose:
        for k, v in sorted(sil_measurements.items()):
            if "cm" in k and "height" not in k and "weight" not in k and "landmark" not in k:
                print(f"  {k} = {v}")
    return sil_measurements


def _compute_silhouette_measurements(
    front_mask: np.ndarray,
    side_mask: np.ndarray,
    front_lm: dict | None,
    side_lm: dict | None,
    height_cm: float,
    weight_kg: float,
    gender: str = "male",
) -> dict[str, Any]:
    return compute_silhouette_measurements(
        front_mask, side_mask, front_lm, side_lm, height_cm, weight_kg, gender, verbose=True
    )


def _fit_mesh_and_measure(
    front_mask: np.ndarray,
    side_mask: np.ndarray,
    models_dir: str,
    height_cm: float,
    weight_kg: float,
    gender: str,
    device: str = "auto",
) -> tuple[trimesh.Trimesh | None, dict[str, Any]]:
    effective_device = resolve_compute_device(device)
    print(f"\nStep 4/7  Fitting SMPL-X body shape (multi-start, 3-pass) ... [device={effective_device}]")
    best = fit_smplx(models_dir, front_mask, side_mask, height_cm, weight_kg, gender, device)
    if not best:
        print("  [warn] No SMPL-X model found; skipping mesh measurement")
        return None, {}

    verts = best["model"].forward(best["betas"])
    verts = best["model"].scale_to_height(verts, height_cm)
    mesh = trimesh.Trimesh(vertices=verts, faces=best["model"].faces, process=True)
    print(f"  Selected: {best['name'].upper()}  loss={best['loss']:.6f}")

    print("\nStep 5/7  Measuring circumferences from 3D mesh ...")
    mesh_measurements = measure_mesh(mesh, height_cm, weight_kg)
    vol = mesh_measurements.get("volume_l", 0)
    if vol > 0:
        mesh_measurements["density_kg_l"] = round(weight_kg / vol, 3)
    mesh_measurements["fit_model"] = best["name"]
    mesh_measurements["fit_loss"] = round(best["loss"], 6)
    mesh_measurements["betas"] = best["betas"].round(3).tolist()

    for k, v in sorted(mesh_measurements.items()):
        if "circ" in k:
            print(f"  {k} = {v}")
    return mesh, mesh_measurements


def _pick_measurement(
    mesh_measurements: dict[str, Any],
    mesh_key: str,
    sil_measurements: dict[str, Any],
    sil_key: str | None = None,
):
    if mesh_key in mesh_measurements:
        return mesh_measurements[mesh_key]
    if sil_key and sil_key in sil_measurements:
        return sil_measurements[sil_key]
    return None


def _assemble_output(
    height_cm: float,
    weight_kg: float,
    gender: str,
    age: int,
    mesh_measurements: dict[str, Any],
    sil_measurements: dict[str, Any],
    bf: dict[str, Any],
) -> dict[str, Any]:
    bmi = weight_kg / (height_cm / 100) ** 2

    mesh_shoulder = mesh_measurements.get("shoulder_breadth_cm")
    lm_shoulder = sil_measurements.get("shoulder_breadth_landmark_cm")
    if mesh_shoulder and lm_shoulder:
        if gender == "male" and bmi >= 28.0:
            wm, wl = 0.52, 0.48
        else:
            wm, wl = 0.70, 0.30
        blended_shoulder = round(wm * float(mesh_shoulder) + wl * float(lm_shoulder), 1)
    elif lm_shoulder:
        blended_shoulder = lm_shoulder
    else:
        blended_shoulder = mesh_shoulder

    waist_cm = _pick_measurement(mesh_measurements, "waist_circ_cm", sil_measurements, "waist_circ_silhouette_cm")
    hip_cm = _pick_measurement(mesh_measurements, "hip_circ_cm", sil_measurements, "hip_circ_silhouette_cm")
    thigh_cm = _pick_measurement(mesh_measurements, "thigh_circ_cm", sil_measurements, "thigh_circ_silhouette_cm")

    output = {
        "height_cm": round(height_cm, 1),
        "weight_kg": round(weight_kg, 1),
        "gender": gender,
        "age": age,
        "neck_cm": _pick_measurement(mesh_measurements, "neck_circ_cm", sil_measurements, "neck_circ_silhouette_cm"),
        "shoulder_cm": blended_shoulder,
        "upper_arm_cm": _pick_measurement(mesh_measurements, "upper_arm_circ_cm", sil_measurements),
        "upper_chest_cm": _pick_measurement(
            mesh_measurements,
            "chest_circ_cm",
            sil_measurements,
            "chest_circ_silhouette_cm",
        ),
        "waist_cm": waist_cm,
        "hip_cm": hip_cm,
        "thigh_cm": thigh_cm,
        "calf_cm": _pick_measurement(mesh_measurements, "calf_circ_cm", sil_measurements, "calf_circ_silhouette_cm"),
        "body_fat_pct": bf.get("body_fat_pct"),
        "bmi": bf.get("bmi"),
    }
    return {k: v for k, v in output.items() if v is not None}


def assemble_body_measurements(
    height_cm: float,
    weight_kg: float,
    gender: str,
    age: int,
    mesh_measurements: dict[str, Any],
    sil_measurements: dict[str, Any],
    bf: dict[str, Any],
) -> dict[str, Any]:
    """Public API: merge mesh + silhouette (+ landmark shoulder) before calibration."""
    return _assemble_output(height_cm, weight_kg, gender, age, mesh_measurements, sil_measurements, bf)


def run_scan(
    front_path: str,
    side_path: str,
    height_cm: float,
    weight_kg: float,
    models_dir: str = "./models",
    gender: str | None = None,
    age: int | None = None,
    export_path: str = "outputs/output_body.glb",
    device: str = "auto",
) -> dict:
    cfg = ScanConfig(
        front_path=front_path,
        side_path=side_path,
        height_cm=height_cm,
        weight_kg=weight_kg,
        models_dir=models_dir,
        export_path=export_path,
    )

    _log_runtime_capabilities()
    front_mask, side_mask = _run_segmentation(cfg.front_path, cfg.side_path)
    front_lm, side_lm = _run_pose_detection(cfg.front_path, cfg.side_path, cfg.models_dir)

    (
        resolved_gender,
        resolved_age,
        qwen_measurements,
        clothing_level,
        demographics_source,
        demographics_confidence,
    ) = _run_qwen_profile(
        cfg.front_path, cfg.side_path, cfg.height_cm, cfg.weight_kg, gender, age
    )
    cfg.gender = resolved_gender
    cfg.age = resolved_age

    sil_measurements = _compute_silhouette_measurements(
        front_mask,
        side_mask,
        front_lm,
        side_lm,
        cfg.height_cm,
        cfg.weight_kg,
        cfg.gender,
    )
    mesh, mesh_measurements = _fit_mesh_and_measure(
        front_mask, side_mask, cfg.models_dir, cfg.height_cm, cfg.weight_kg, cfg.gender, device
    )

    print("\nStep 6/7  Estimating body composition ...")
    primary = mesh_measurements if mesh_measurements else sil_measurements
    bf = estimate_body_fat(primary, cfg.height_cm, cfg.weight_kg, cfg.gender, cfg.age)
    for k, v in sorted(bf.items()):
        if "bf" in k or "bmi" in k or "fat" in k:
            print(f"  {k} = {v}")

    output = _assemble_output(
        cfg.height_cm,
        cfg.weight_kg,
        cfg.gender,
        cfg.age,
        mesh_measurements,
        sil_measurements,
        bf,
    )

    print("\nStep 7/7  Calibration & plausibility checks ...")
    # Clothing bulk correction before calibration (jacket/coat inflation)
    if clothing_level in ("heavy", "moderate"):
        print(f"  Clothing adjustment: level={clothing_level}")
        output = _apply_clothing_adjustment(output, clothing_level)

    qwen_waist = qwen_measurements.get("waist_cm") if qwen_measurements else None
    output = _calibrate_measurements(output, cfg.gender, qwen_waist=qwen_waist)
    output = _correct_mesh_underfit_impl(output, sil_measurements)

    # Qwen individual-level correction blend (after calibration)
    if qwen_measurements:
        fit_loss = mesh_measurements.get("fit_loss", 0.0) if mesh_measurements else 0.0
        output = _blend_with_qwen_estimates(output, qwen_measurements, fit_loss)

    output = _clamp_by_anthropometric_tables(output, cfg.height_cm, cfg.weight_kg, cfg.gender)
    output = _cross_validate_proportions(output)
    output["demographics_source"] = demographics_source
    if demographics_confidence is not None:
        output["demographics_confidence"] = round(float(demographics_confidence), 3)

    if mesh is not None:
        export_path = Path(cfg.export_path)
        if export_path.parent and str(export_path.parent) not in {"", "."}:
            export_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(cfg.export_path)
        print(f"\n  3-D mesh -> {cfg.export_path}")
    return output
