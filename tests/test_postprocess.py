from body_scan.postprocess import (
    calibrate_measurements,
    clamp_by_anthropometric_tables,
    cross_validate_proportions,
    estimate_body_fat,
)


def test_estimate_body_fat_returns_bmi():
    measurements = {
        "waist_circ_cm": 85.0,
        "neck_circ_cm": 38.0,
        "hip_circ_cm": 95.0,
        "volume_l": 70.0,
    }
    out = estimate_body_fat(
        measurements=measurements,
        height_cm=175.0,
        weight_kg=70.0,
        gender="male",
        age=30,
    )
    assert "bmi" in out
    assert isinstance(out["bmi"], float)


def test_calibration_and_clamp_keep_measurements_plausible():
    raw = {
        "height_cm": 175.0,
        "weight_kg": 70.0,
        "neck_cm": 39.0,
        "shoulder_cm": 50.0,
        "upper_arm_cm": 32.0,
        "upper_chest_cm": 95.0,
        "waist_cm": 87.0,
        "hip_cm": 94.0,
        "thigh_cm": 56.0,
        "calf_cm": 39.0,
    }
    calibrated = calibrate_measurements(dict(raw), "male")
    clamped = clamp_by_anthropometric_tables(
        calibrated,
        height_cm=175.0,
        weight_kg=70.0,
        gender="male",
    )
    assert 31.5 <= clamped["neck_cm"] <= 45.5
    assert 36.8 <= clamped["calf_cm"] <= 52.5


def test_cross_validate_proportions_adjusts_unbalanced_values():
    values = {
        "waist_cm": 120.0,
        "hip_cm": 90.0,
        "upper_chest_cm": 130.0,
        "thigh_cm": 50.0,
        "calf_cm": 45.0,
    }
    out = cross_validate_proportions(values)
    assert out["waist_cm"] <= 120.0
    assert out["hip_cm"] >= 90.0
    assert out["calf_cm"] == round(values["thigh_cm"] * 0.72, 1)
