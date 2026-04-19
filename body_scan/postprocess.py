import math

import numpy as np


def _bf_navy(height_cm, waist_cm, neck_cm, hip_cm=None, gender="male"):
    """US Navy circumference method."""
    if gender == "male":
        diff = max(waist_cm - neck_cm, 0.1)
        bf = 495.0 / (1.0324 - 0.19077 * math.log10(diff) + 0.15456 * math.log10(height_cm)) - 450.0
    else:
        hip_cm = hip_cm or waist_cm * 1.10
        diff = max(waist_cm + hip_cm - neck_cm, 0.1)
        bf = 495.0 / (1.29579 - 0.35004 * math.log10(diff) + 0.22100 * math.log10(height_cm)) - 450.0
    return round(bf, 1) if 2 < bf < 60 else None


def _bf_siri(weight_kg, volume_l):
    """Siri equation from body density (mesh volume)."""
    if volume_l <= 0:
        return None
    density = weight_kg / volume_l
    if density < 1.0 or density > 1.10:
        return None
    bf = (4.95 / density - 4.50) * 100.0
    return round(bf, 1) if 2 < bf < 55 else None


def _bf_deurenberg(weight_kg, height_cm, age, gender):
    """Deurenberg 1991 BMI-based formula."""
    bmi = weight_kg / (height_cm / 100) ** 2
    sex = 1 if gender == "male" else 0
    bf = 1.20 * bmi + 0.23 * age - 10.8 * sex - 5.4
    return round(bf, 1) if 2 < bf < 60 else None


def _bf_cunbae(weight_kg, height_cm, age, gender):
    """CUN-BAE equation (Gomez-Ambrosi 2012)."""
    bmi = weight_kg / (height_cm / 100) ** 2
    sex = 0 if gender == "male" else 1
    bf = (
        -44.988
        + 0.503 * age
        + 10.689 * sex
        + 3.172 * bmi
        - 0.026 * bmi**2
        + 0.181 * bmi * sex
        - 0.02 * bmi * age
        - 0.005 * bmi**2 * sex
        + 0.00021 * bmi**2 * age
    )
    return round(bf, 1) if 2 < bf < 60 else None


def _bf_rfm(height_cm, waist_cm, gender):
    """Relative Fat Mass index (Woolcott & Bergman 2018)."""
    ratio = height_cm / max(waist_cm, 1)
    sex = 0 if gender == "male" else 1
    bf = 64.0 - 20.0 * ratio + 12.0 * sex
    return round(bf, 1) if 2 < bf < 60 else None


def estimate_body_fat(measurements: dict, height_cm: float, weight_kg: float, gender: str, age: int) -> dict:
    """Five-method ensemble with outlier rejection."""
    waist = measurements.get("waist_circ_cm")
    neck = measurements.get("neck_circ_cm")
    hip = measurements.get("hip_circ_cm")
    vol = measurements.get("volume_l")

    estimates = {}
    if waist and neck:
        v = _bf_navy(height_cm, waist, neck, hip, gender)
        if v:
            estimates["navy_bf_pct"] = v
    if vol:
        v = _bf_siri(weight_kg, vol)
        if v:
            estimates["siri_bf_pct"] = v
    v = _bf_deurenberg(weight_kg, height_cm, age, gender)
    if v:
        estimates["deurenberg_bf_pct"] = v
    v = _bf_cunbae(weight_kg, height_cm, age, gender)
    if v:
        estimates["cunbae_bf_pct"] = v
    if waist:
        v = _bf_rfm(height_cm, waist, gender)
        if v:
            estimates["rfm_bf_pct"] = v

    weights = {
        "navy_bf_pct": 0.30,
        "cunbae_bf_pct": 0.25,
        "deurenberg_bf_pct": 0.20,
        "siri_bf_pct": 0.15,
        "rfm_bf_pct": 0.10,
    }
    values = [estimates[k] for k in weights if k in estimates]
    if values:
        median = float(np.median(values))
        mad = float(np.median([abs(v - median) for v in values]))
        threshold = max(mad * 1.5, 2.5)

        wsum = total_w = 0.0
        for key, w in weights.items():
            if key in estimates and abs(estimates[key] - median) <= threshold:
                wsum += estimates[key] * w
                total_w += w
        if total_w > 0:
            estimates["body_fat_pct"] = round(wsum / total_w, 1)

    estimates["bmi"] = round(weight_kg / (height_cm / 100) ** 2, 1)
    return estimates


def calibrate_measurements(m: dict, gender: str, qwen_waist: float | None = None) -> dict:
    """Apply empirical calibration corrections from tape-measure data.

    Male: proven linear factors (base + sens * BMI_delta) with per-measurement
    clamp ceilings. Waist gets a higher ceiling because SMPL-X systematically
    under-predicts abdominal girth at high BMI.

    Female: BMI-dependent factors derived via regression across 2 subjects
    (BMI 16–21). Both thin and average female body types are handled.
    """
    height = m.get("height_cm", 170)
    weight = m.get("weight_kg", 65)
    bmi = weight / (height / 100) ** 2
    bmi_delta = bmi - 23.0

    if gender == "male":
        #              (base,  sens,  clamp_lo, clamp_hi)
        specs = {
            "neck_cm":        (0.950, 0.014, 0.89, 1.10),
            "shoulder_cm":    (1.075, 0.013, 0.92, 1.22),
            "upper_arm_cm":   (1.041, 0.014, 0.85, 1.20),
            "upper_chest_cm": (0.915, 0.020, 0.86, 1.15),
            "waist_cm":       (0.967, 0.032, 0.85, 1.26),
            "hip_cm":         (0.940, 0.022, 0.90, 1.15),
            "thigh_cm":       (0.942, 0.017, 0.85, 1.18),
            "calf_cm":        (1.021, 0.020, 0.85, 1.15),
        }
        for key, (base, sens, lo, hi) in specs.items():
            if key in m and m[key] is not None:
                factor = max(lo, min(hi, base + sens * bmi_delta))
                if key == "waist_cm":
                    chest = m.get("upper_chest_cm")
                    shoulder = m.get("shoulder_cm")
                    waist_raw = m.get("waist_cm")
                    calibrated_waist_no_vtaper = waist_raw * factor if waist_raw else 0.0
                    if (
                        chest is not None
                        and shoulder is not None
                        and waist_raw is not None
                        and 24.0 <= bmi <= 29.0
                        and chest > waist_raw
                        and (shoulder / max(waist_raw, 1e-6)) > 0.55
                        and qwen_waist is not None
                        and calibrated_waist_no_vtaper / max(qwen_waist, 1e-6) > 1.07
                    ):
                        # Athletic V-taper: mesh over-expands waist. Guard: calibrated
                        # mesh >> Qwen estimate confirms the over-prediction is real.
                        factor *= 0.82
                m[key] = round(m[key] * factor, 1)
    else:
        bmi_excess = max(0.0, bmi - 21.0)
        specs = {
            "neck_cm":        (0.950, 0.014, 0.85, 1.15),
            "shoulder_cm":    (1.075, 0.014, 0.95, 1.22),
            "upper_arm_cm":   (0.940, 0.035, 0.85, 1.25),
            "upper_chest_cm": (0.970, 0.035, 0.85, 1.25),
            "waist_cm":       (0.960, 0.030, 0.85, 1.25),
            "hip_cm":         (0.880, 0.030, 0.85, 1.15),
            "thigh_cm":       (0.920, 0.018, 0.85, 1.20),
            "calf_cm":        (1.000, 0.030, 0.85, 1.25),
        }
        for key, (base, sens, lo, hi) in specs.items():
            if key in m and m[key] is not None:
                factor = max(lo, min(hi, base + sens * bmi_excess))
                m[key] = round(m[key] * factor, 1)
    return m


def clamp_by_anthropometric_tables(m: dict, height_cm: float, weight_kg: float, gender: str) -> dict:
    """Clamp measurements to plausible anthropometric ranges.

    Ranges scaled by height and widened for extreme BMI subjects.
    """
    h = height_cm
    bmi = weight_kg / (h / 100) ** 2
    bmi_expand = max(0.0, (bmi - 26) / 20) if bmi > 26 else max(0.0, (18 - bmi) / 20)
    expand = 1.0 + bmi_expand * 0.15

    ranges = {
        "neck_cm":        (h * 0.16,               h * 0.28 * expand),
        "shoulder_cm":    (h * 0.20,               h * 0.34 * expand),
        "upper_arm_cm":   (h * 0.11 / expand,      h * 0.26 * expand),
        "upper_chest_cm": (h * 0.42 / expand,      h * 0.75 * expand),
        "waist_cm":       (h * 0.35 / expand,      h * 0.80 * expand),
        "hip_cm":         (h * 0.40 / expand,      h * 0.80 * expand),
        "thigh_cm":       (h * 0.25 / expand,      h * 0.46 * expand),
        "calf_cm":        (h * 0.16,               h * 0.30 * expand),
    }
    for key, (lo, hi) in ranges.items():
        if key in m and m[key] is not None:
            m[key] = round(max(lo, min(hi, m[key])), 1)
    return m


def correct_mesh_underfit(m: dict, sil_measurements: dict, verbose: bool = False) -> dict:
    """Post-calibration waist boost using side-view depth.

    The side-view depth at waist height is uncontaminated by arms and
    correlates with actual waist circumference.  SMPL-X with 20 betas
    produces nearly identical mesh circumferences (~93 cm) regardless of
    BMI, so the calibration must do all the work.  For high-BMI subjects
    whose side depth exceeds a threshold, we add a small absolute boost
    that the linear calibration cannot reach.
    """
    sil_sd = sil_measurements.get("waist_side_depth_cm")
    waist = m.get("waist_cm")
    height = m.get("height_cm", 170)
    bmi = m.get("bmi", 23.0)
    if not sil_sd or not waist or bmi <= 24.5:
        return m

    shoulder = m.get("shoulder_cm", 0)
    waist_to_height = waist / max(height, 1)
    is_athletic = shoulder > 0 and (shoulder / max(waist, 1)) > 0.50 and waist_to_height < 0.56

    SD_THRESHOLD = 30.0
    BOOST_PER_CM = 0.90
    MAX_BOOST_PCT = 0.10

    if is_athletic:
        BOOST_PER_CM *= 0.3
        MAX_BOOST_PCT *= 0.3

    if sil_sd > SD_THRESHOLD:
        boost_cm = (sil_sd - SD_THRESHOLD) * BOOST_PER_CM
        boost_cm = min(boost_cm, waist * MAX_BOOST_PCT)
        if verbose:
            print(f"  waist depth-boost: sil_sd={sil_sd:.1f}  boost={boost_cm:.1f}cm  "
                  f"{waist:.1f} -> {waist + boost_cm:.1f}  athletic={is_athletic}")
        m["waist_cm"] = round(waist + boost_cm, 1)
    elif verbose:
        print(f"  waist depth-boost: sil_sd={sil_sd:.1f} < {SD_THRESHOLD} -> no correction")

    return m


def apply_clothing_adjustment(m: dict, clothing_level: str) -> dict:
    """Subtract estimated clothing bulk from circumference measurements.

    When Qwen-VL reports heavy clothing (jacket, coat, thick hoodie), the
    SMPL-X silhouette is inflated. We apply empirical per-measurement offsets
    to recover the underlying body size before calibration runs.

    clothing_level: "minimal" | "moderate" | "heavy"
    """
    if clothing_level == "heavy":
        adjustments = {
            "upper_chest_cm":  -3.0,
            "waist_cm":        -2.5,
            "hip_cm":          -1.5,
            "upper_arm_cm":    -1.5,
            "thigh_cm":        -1.0,
            "neck_cm":         -0.5,
        }
    elif clothing_level == "moderate":
        adjustments = {
            "upper_chest_cm":  -1.2,
            "waist_cm":        -1.0,
            "hip_cm":          -0.6,
            "upper_arm_cm":    -0.5,
        }
    else:
        return m

    result = dict(m)
    for key, delta in adjustments.items():
        if key in result and result[key] is not None:
            result[key] = round(float(result[key]) + delta, 1)
    return result


def blend_with_qwen_estimates(m: dict, qwen_est: dict, fit_loss: float = 0.0) -> dict:
    """Blend calibrated pipeline output with Qwen-VL visual measurement estimates.

    After SMPL-X calibration, residual errors are typically 1–3% and stem from
    individual-level variation that fixed calibration factors cannot capture.
    Qwen-VL provides an independent, image-derived signal to reduce this residual.

    Blend weights are conservative (10–35%) so that already-accurate SMPL-X
    predictions are not degraded when Qwen happens to be less precise.
    An outlier gate further reduces the Qwen contribution when it disagrees
    with the calibrated value by more than 12–20% (likely a Qwen error).

    ``fit_loss``: SMPL-X optimiser loss; higher loss → slightly more weight
    given to Qwen (less trust in the mesh fit).
    """
    # Base Qwen weight per measurement (derived from v4 benchmark residuals)
    weights = {
        "neck_cm":        0.30,  # ~3 % residual for some subjects
        "shoulder_cm":    0.05,  # Qwen under-predicts by 6-14%, near-zero blend
        "upper_arm_cm":   0.20,
        "upper_chest_cm": 0.20,
        "waist_cm":       0.30,  # ~2–3 % residual
        "hip_cm":         0.15,  # very accurate already
        "thigh_cm":       0.15,
        "calf_cm":        0.10,  # near-perfect already
    }

    # Slightly increase Qwen weight when mesh fit quality is poor
    loss_boost = min(0.10, max(0.0, (fit_loss - 0.004) * 15.0))

    result = dict(m)
    for key, base_w in weights.items():
        smpl_val = m.get(key)
        qwen_val = qwen_est.get(key)
        if smpl_val is None or qwen_val is None:
            continue

        smpl_f = float(smpl_val)
        qwen_f = float(qwen_val)

        # Outlier rejection: if Qwen is far from the calibrated value, discount it
        diff_pct = abs(qwen_f - smpl_f) / max(smpl_f, 1e-8)
        if diff_pct > 0.20:
            w = base_w * 0.20   # very large disagreement – probably Qwen error
        elif diff_pct > 0.12:
            w = base_w * 0.55   # moderate disagreement – be cautious
        else:
            w = min(base_w + loss_boost, 0.50)

        result[key] = round((1.0 - w) * smpl_f + w * qwen_f, 1)

    return result


def cross_validate_proportions(m: dict) -> dict:
    """Enforce known anatomical proportion relationships.

    Uses soft corrections (blend toward limit) rather than hard overrides
    to avoid collapsing accurate predictions when one measurement is off.
    """
    waist = m.get("waist_cm")
    hip = m.get("hip_cm")
    chest = m.get("upper_chest_cm")
    height = m.get("height_cm", 170)

    if waist and hip and waist > hip * 1.12:
        limit_waist = hip * 1.12
        m["waist_cm"] = round(0.5 * waist + 0.5 * limit_waist, 1)

    if chest and hip and chest > hip * 1.20:
        m["upper_chest_cm"] = round(hip * 1.10, 1)

    if chest and waist and chest < waist * 0.88:
        m["upper_chest_cm"] = round(waist * 0.98, 1)

    thigh = m.get("thigh_cm")
    calf = m.get("calf_cm")
    if thigh and calf and calf > thigh * 0.82:
        m["calf_cm"] = round(thigh * 0.72, 1)

    neck = m.get("neck_cm")
    shoulder = m.get("shoulder_cm")
    if neck and shoulder and neck > shoulder * 0.95:
        m["neck_cm"] = round(shoulder * 0.85, 1)

    if waist and height and waist > height * 0.72:
        m["waist_cm"] = round(height * 0.72, 1)

    return m
