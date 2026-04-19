from body_scan.cli import main as _cli_main
from body_scan.pipeline import (
    HAS_MEDIAPIPE,
    HAS_REMBG,
    _calibrate_measurements,
    _clamp_by_anthropometric_tables,
    _cross_validate_proportions,
    _mask_body_extent,
    anatomical_heights_fallback,
    anatomical_heights_from_landmarks,
    detect_pose,
    estimate_body_fat,
    extract_widths_at_heights,
    fit_smplx,
    measure_mesh,
    run_scan,
    segment_person,
    width_profile_from_mask,
)

__all__ = [
    "HAS_MEDIAPIPE",
    "HAS_REMBG",
    "segment_person",
    "detect_pose",
    "anatomical_heights_from_landmarks",
    "anatomical_heights_fallback",
    "_mask_body_extent",
    "extract_widths_at_heights",
    "width_profile_from_mask",
    "fit_smplx",
    "measure_mesh",
    "estimate_body_fat",
    "_calibrate_measurements",
    "_clamp_by_anthropometric_tables",
    "_cross_validate_proportions",
    "run_scan",
]


if __name__ == "__main__":
    _cli_main()
