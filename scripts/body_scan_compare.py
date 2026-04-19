"""
body_scan_compare.py
====================
Two-view body scan with SMPL-X shape fitting + model comparison.
"""

import argparse
import json
import os
from pathlib import Path

import trimesh

from body_scan.pipeline import (
    HAS_REMBG,
    assemble_body_measurements,
    compute_silhouette_measurements,
    detect_pose,
    fit_smplx,
    measure_mesh,
    resolve_compute_device,
    segment_person,
)
from body_scan.postprocess import (
    apply_clothing_adjustment as _apply_clothing_adjustment,
)
from body_scan.postprocess import (
    blend_with_qwen_estimates as _blend_with_qwen_estimates,
)
from body_scan.postprocess import (
    calibrate_measurements as _calibrate_measurements,
)
from body_scan.postprocess import (
    clamp_by_anthropometric_tables as _clamp_by_anthropometric_tables,
)
from body_scan.postprocess import (
    correct_mesh_underfit as _correct_mesh_underfit,
)
from body_scan.postprocess import (
    cross_validate_proportions as _cross_validate_proportions,
)
from body_scan.postprocess import (
    estimate_body_fat,
)
from body_scan.qwen_vision import apply_qwen_path_corrections, qwen_estimate_measurements


def _check_qwen_runtime() -> tuple[bool, str | None]:
    """Light runtime check: key presence only (Qwen module handles SDK fallback)."""
    if os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY"):
        return True, None
    return False, "missing QWEN_API_KEY or DASHSCOPE_API_KEY"


def compare_models(
    front_image,
    side_image,
    height_cm,
    weight_kg,
    models_dir,
    gender="male",
    age=25,
    use_qwen_preflight=False,
    use_qwen_measurements=True,
    device: str = "auto",
):
    _qwen_ok = (
        bool(os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY"))
        and os.getenv("BODY_SCAN_DISABLE_QWEN", "").strip().lower() not in ("1", "true", "yes")
    )

    # ── Qwen preflight: swap detection (opt-in via flag) ──────────────────────
    if use_qwen_preflight and _qwen_ok:
        front_image, side_image, qwen_pf = apply_qwen_path_corrections(front_image, side_image)
        if qwen_pf.get("enabled"):
            if qwen_pf.get("swapped_paths"):
                print("\n  Qwen-VL: high confidence front/side labels were swapped — using corrected paths.")
            if qwen_pf.get("error"):
                print(f"\n  Qwen-VL preflight skipped: {qwen_pf['error']}")
            elif (a := qwen_pf.get("analysis")):
                cloth = a.get("torso_clothing", "?")
                note = a.get("short_note", "")
                print(f"\n  Qwen-VL preflight: clothing={cloth}, note={note}")
        _qwen_preflight_meta = qwen_pf
    else:
        _qwen_preflight_meta = {"enabled": False}

    # ── Qwen visual measurement estimation (auto when key available) ──────────
    _qwen_measurements: dict | None = None
    _clothing_level = "minimal"
    if _qwen_ok and use_qwen_measurements:
        qwen_model = os.getenv("QWEN_VL_MEASUREMENT_MODEL", "qwen-vl-max")
        print(f"\n  Qwen-VL measurement estimation (model: {qwen_model}) ...")
        _qwen_raw = qwen_estimate_measurements(front_image, side_image, height_cm, weight_kg, gender)
        if _qwen_raw is not None:
            _clothing_level = _qwen_raw.pop("_clothing_level", "minimal")
            _qwen_measurements = _qwen_raw
            _meas_preview = ", ".join(f"{k}={v:.1f}" for k, v in sorted(_qwen_raw.items()))
            print(f"  Qwen estimates (clothing={_clothing_level}): {_meas_preview}")
        else:
            print("  Qwen-VL: no valid estimates returned, continuing without Qwen correction.")

    print(f"\n  Segmentation: {'rembg' if HAS_REMBG else 'GrabCut (install rembg for better accuracy)'}")
    front_mask = segment_person(front_image)
    side_mask = segment_person(side_image)

    print("\n  Pose + silhouette (for landmark shoulder & torso fusion) ...")
    front_lm = detect_pose(front_image, models_dir)
    side_lm = detect_pose(side_image, models_dir)
    sil_measurements = compute_silhouette_measurements(
        front_mask, side_mask, front_lm, side_lm, height_cm, weight_kg, gender, verbose=False
    )

    effective_device = resolve_compute_device(device)
    print(f"\n  Fitting SMPL-X betas (multi-start, 3-pass) ... [device={effective_device}]")
    best = fit_smplx(models_dir, front_mask, side_mask, height_cm, weight_kg, gender, device=device)
    if best is None:
        raise FileNotFoundError("No SMPL-X model files found under models/smplx.")

    verts = best["model"].forward(best["betas"])
    verts = best["model"].scale_to_height(verts, height_cm)
    mesh = trimesh.Trimesh(vertices=verts, faces=best["model"].faces, process=True)

    print(f"\n  Selected: {best['name'].upper()}  loss={best['loss']:.6f}")
    print("\n  Measuring circumferences from 3D mesh ...")
    measurements = measure_mesh(mesh, height_cm, weight_kg)

    vol = measurements.get("volume_l", 0)
    if vol > 0 and weight_kg > 0:
        measurements["density_kg_l"] = round(weight_kg / vol, 3)

    bf = estimate_body_fat(measurements, height_cm, weight_kg, gender, age)
    result = assemble_body_measurements(height_cm, weight_kg, gender, age, measurements, sil_measurements, bf)
    result["height_cm"] = round(height_cm, 2)
    result["weight_kg"] = round(weight_kg, 2)
    result["selected_model"] = best["name"]
    result["fit_loss"] = round(best["loss"], 6)
    result = {k: v for k, v in result.items() if v is not None}

    # ── Clothing bulk correction (before calibration) ─────────────────────────
    if _clothing_level in ("heavy", "moderate"):
        print(f"\n  Applying clothing adjustment (level={_clothing_level}) ...")
        result = _apply_clothing_adjustment(result, _clothing_level)

    # ── Calibration + mesh underfit correction ────────────────────────────────
    _qwen_waist = _qwen_measurements.get("waist_cm") if _qwen_measurements else None
    result = _calibrate_measurements(result, gender, qwen_waist=_qwen_waist)
    result = _correct_mesh_underfit(result, sil_measurements)

    # ── Qwen individual-level correction blend (after calibration) ────────────
    if _qwen_measurements:
        result = _blend_with_qwen_estimates(result, _qwen_measurements, best["loss"])

    result = _clamp_by_anthropometric_tables(result, height_cm, weight_kg, gender)
    result = _cross_validate_proportions(result)

    if _qwen_preflight_meta.get("enabled"):
        result["qwen_preflight"] = {
            "swapped_paths": bool(_qwen_preflight_meta.get("swapped_paths")),
            "analysis": _qwen_preflight_meta.get("analysis"),
            "error": _qwen_preflight_meta.get("error"),
        }

    scores = [{"model": best["name"], "loss": best["loss"]}]
    return result, mesh, scores


def main():
    parser = argparse.ArgumentParser(description="Two-view body scan with SMPL-X shape fitting")
    parser.add_argument("--front", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--height-cm", type=float, required=True)
    parser.add_argument("--weight-kg", type=float, required=True)
    parser.add_argument("--gender", default="male", choices=["male", "female"])
    parser.add_argument("--age", type=int, default=25)
    parser.add_argument("--models-dir", default="./models")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device preference. auto=use CUDA when available, else CPU.",
    )
    parser.add_argument("--export-obj", default="outputs/output_body_best.obj")
    parser.add_argument(
        "--no-qwen",
        action="store_true",
        help="Disable Qwen-VL preflight even if QWEN_API_KEY is set.",
    )
    args = parser.parse_args()

    use_qwen = not args.no_qwen and os.getenv("BODY_SCAN_DISABLE_QWEN", "").strip().lower() not in ("1", "true", "yes")
    if use_qwen and not (os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")):
        use_qwen = False
    if use_qwen:
        qwen_runtime_ok, qwen_runtime_error = _check_qwen_runtime()
        if not qwen_runtime_ok:
            print(f"\n  Qwen-VL startup check: {qwen_runtime_error}; disabling Qwen for this run.")
            use_qwen = False

    metrics, best_mesh, all_scores = compare_models(
        front_image=args.front,
        side_image=args.profile,
        height_cm=args.height_cm,
        weight_kg=args.weight_kg,
        models_dir=args.models_dir,
        gender=args.gender,
        age=args.age,
        use_qwen_preflight=use_qwen,
        use_qwen_measurements=use_qwen,
        device=args.device,
    )

    print("\n--- FIT RESULTS ---")
    for s in all_scores:
        print(f"  {s['model'].upper()}: loss={s['loss']:.6f}")
    print("\n--- FINAL OUTPUT ---")
    print(json.dumps(metrics, indent=2))

    export_path = Path(args.export_obj)
    if export_path.parent and str(export_path.parent) not in {"", "."}:
        export_path.parent.mkdir(parents=True, exist_ok=True)
    best_mesh.export(str(export_path))
    print(f"\nExported best-fit mesh to: {args.export_obj}")


if __name__ == "__main__":
    main()
