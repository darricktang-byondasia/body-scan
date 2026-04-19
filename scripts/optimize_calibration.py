"""
Compute optimal calibration factors by analyzing benchmark predictions vs actuals.
Reverse-engineers raw (pre-calibration) measurements from the baseline results,
then finds optimal BMI-dependent factors via least-squares regression.
"""
import json

import numpy as np

MEASURE_KEYS = [
    "neck_cm", "shoulder_cm", "upper_arm_cm", "upper_chest_cm",
    "waist_cm", "hip_cm", "thigh_cm", "calf_cm",
]

CURRENT_MALE_SPECS = {
    "neck_cm":        (0.932, 0.021),
    "shoulder_cm":    (1.013, 0.014),
    "upper_arm_cm":   (1.041, 0.014),
    "upper_chest_cm": (0.909, 0.023),
    "waist_cm":       (0.967, 0.034),
    "hip_cm":         (0.915, 0.032),
    "thigh_cm":       (0.942, 0.013),
    "calf_cm":        (1.021, 0.024),
}

CURRENT_FEMALE_FACTORS = {
    "neck_cm": 0.95, "shoulder_cm": 1.02, "upper_arm_cm": 0.94,
    "upper_chest_cm": 0.97, "waist_cm": 0.96, "hip_cm": 0.88,
    "thigh_cm": 0.92, "calf_cm": 1.00,
}

SUBJECTS_META = {
    "deckson":   {"height_cm": 183, "weight_kg": 76, "gender": "male"},
    "darrick":   {"height_cm": 174, "weight_kg": 78, "gender": "male"},
    "vince":     {"height_cm": 170, "weight_kg": 80, "gender": "male"},
    "reza":      {"height_cm": 179, "weight_kg": 102, "gender": "male"},
    "umesh":     {"height_cm": 182, "weight_kg": 102, "gender": "male"},
    "ariana":    {"height_cm": 164, "weight_kg": 56, "gender": "female"},
    "cristelle": {"height_cm": 157, "weight_kg": 40, "gender": "female"},
}


def get_subject_base(name: str) -> str:
    return name.split("/")[0]


def get_bmi(h, w):
    return w / (h / 100) ** 2


def reverse_engineer_raw(pred, key, gender, bmi_delta):
    if gender == "male":
        base, sens = CURRENT_MALE_SPECS[key]
        factor = max(0.85, min(1.15, base + sens * bmi_delta))
    else:
        factor = CURRENT_FEMALE_FACTORS[key]
    return pred / factor


def main():
    with open("outputs/benchmarks/benchmark_baseline.json") as f:
        data = json.load(f)

    male_data = []   # (key, bmi_delta, raw, actual)
    female_data = []

    for s in data["subjects"]:
        name = s["name"]
        base = get_subject_base(name)
        if base not in SUBJECTS_META:
            continue
        meta = SUBJECTS_META[base]
        bmi = get_bmi(meta["height_cm"], meta["weight_kg"])
        bmi_delta = bmi - 23.0

        for key in MEASURE_KEYS:
            pred = s["predicted"].get(key)
            actual = s["actual"].get(key)
            if pred is None or actual is None:
                continue

            raw = reverse_engineer_raw(pred, key, meta["gender"], bmi_delta)

            if meta["gender"] == "male":
                male_data.append((key, bmi_delta, raw, actual, name))
            else:
                female_data.append((key, bmi_delta, raw, actual, name))

    print("=" * 70)
    print("MALE RAW MEASUREMENT ANALYSIS")
    print("=" * 70)
    for key in MEASURE_KEYS:
        entries = [(d, r, a, n) for k, d, r, a, n in male_data if k == key]
        if not entries:
            continue
        print(f"\n  {key}:")
        for d, r, a, n in entries:
            ratio = a / r if r > 0 else 0
            print(f"    {n:20s}  bmi_d={d:+6.2f}  raw={r:6.1f}  actual={a:6.1f}  ratio={ratio:.4f}")

        deltas = np.array([d for d, r, a, n in entries])
        ratios = np.array([a / r for d, r, a, n in entries])
        A = np.column_stack([np.ones_like(deltas), deltas])
        result = np.linalg.lstsq(A, ratios, rcond=None)
        base_opt, sens_opt = result[0]
        residuals = ratios - (base_opt + sens_opt * deltas)
        rmse = np.sqrt(np.mean(residuals ** 2))
        print(f"    -> optimal: base={base_opt:.4f}, sens={sens_opt:.5f}, RMSE={rmse:.5f}")

        # Also try quadratic fit
        A2 = np.column_stack([np.ones_like(deltas), deltas, deltas ** 2])
        result2 = np.linalg.lstsq(A2, ratios, rcond=None)
        b0, b1, b2 = result2[0]
        residuals2 = ratios - (b0 + b1 * deltas + b2 * deltas ** 2)
        rmse2 = np.sqrt(np.mean(residuals2 ** 2))
        print(f"    -> quadratic: b0={b0:.4f}, b1={b1:.5f}, b2={b2:.7f}, RMSE={rmse2:.5f}")

    print("\n" + "=" * 70)
    print("FEMALE RAW MEASUREMENT ANALYSIS")
    print("=" * 70)
    for key in MEASURE_KEYS:
        entries = [(d, r, a, n) for k, d, r, a, n in female_data if k == key]
        if not entries:
            continue
        print(f"\n  {key}:")
        for d, r, a, n in entries:
            ratio = a / r if r > 0 else 0
            print(f"    {n:25s}  bmi_d={d:+6.2f}  raw={r:6.1f}  actual={a:6.1f}  ratio={ratio:.4f}")

        deltas = np.array([d for d, r, a, n in entries])
        ratios = np.array([a / r for d, r, a, n in entries])
        if len(entries) >= 2:
            A = np.column_stack([np.ones_like(deltas), deltas])
            result = np.linalg.lstsq(A, ratios, rcond=None)
            base_opt, sens_opt = result[0]
            residuals = ratios - (base_opt + sens_opt * deltas)
            rmse = np.sqrt(np.mean(residuals ** 2))
            print(f"    -> optimal: base={base_opt:.4f}, sens={sens_opt:.5f}, RMSE={rmse:.5f}")
        else:
            print(f"    -> only 1 data point, flat factor = {ratios[0]:.4f}")


if __name__ == "__main__":
    main()
