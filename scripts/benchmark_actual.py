"""
Tape-measure benchmark vs ``compare_models`` output.

After changing fitting, mesh measurement, or postprocess calibration, verify:

  python -m pytest tests -q
  python -m scripts.benchmark_actual --all-children --ariana-set both \\
      --save-json outputs/benchmarks/benchmark_verify.json

Optional Qwen preflight (API cost): add ``--qwen-preflight``.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.body_scan_compare import compare_models

MEASURE_KEYS = [
    "neck_cm",
    "shoulder_cm",
    "upper_arm_cm",
    "upper_chest_cm",
    "waist_cm",
    "hip_cm",
    "thigh_cm",
    "calf_cm",
]


def _resolve_view_paths(base_dir: Path) -> tuple[Path, Path]:
    direct_front = base_dir / "front.jpeg"
    direct_side = base_dir / "side.jpeg"
    if direct_front.exists() and direct_side.exists():
        return direct_front, direct_side

    candidates = []
    for d in base_dir.iterdir():
        if not d.is_dir():
            continue
        front = d / "front.jpeg"
        side = d / "side.jpeg"
        if front.exists() and side.exists():
            try:
                score = int(d.name)
            except ValueError:
                score = -1
            candidates.append((score, d.name, front, side))
    if not candidates:
        raise FileNotFoundError(f"No front/side pair found under: {base_dir}")
    candidates.sort(key=lambda x: (x[0], x[1]))
    _, _, front, side = candidates[-1]
    return front, side


def _resolve_all_child_pairs(base_dir: Path) -> list[tuple[str, Path, Path]]:
    pairs: list[tuple[str, Path, Path]] = []
    direct_front = base_dir / "front.jpeg"
    direct_side = base_dir / "side.jpeg"
    if direct_front.exists() and direct_side.exists():
        pairs.append(("root", direct_front, direct_side))

    for d in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        front = d / "front.jpeg"
        side = d / "side.jpeg"
        if front.exists() and side.exists():
            pairs.append((d.name, front, side))
    return pairs


def _base_subject_templates(data_dir: Path, subjects_file: Path):
    raw = json.loads(subjects_file.read_text(encoding="utf-8"))
    subjects = []
    for item in raw:
        subject = {
            "name": item["name"],
            "base_dir": data_dir / item["name"],
            "height_cm": float(item["height_cm"]),
            "weight_kg": float(item["weight_kg"]),
            "gender": item["gender"],
            "age": int(item["age"]),
            "actual": {k: float(item["actual"][k]) for k in MEASURE_KEYS},
        }
        subjects.append(subject)
    return subjects


def _subjects(
    data_dir: Path,
    subjects_file: Path,
    ariana_set: str,
    all_children: bool,
    only_subject: str | None = None,
):
    subjects = []
    for t in _base_subject_templates(data_dir, subjects_file):
        entry = dict(t)
        name = entry["name"]
        base_dir = entry.pop("base_dir")
        if all_children:
            if name == "ariana":
                if ariana_set == "both":
                    target_children = {"without_jacket", "with_jacket"}
                else:
                    target_children = {ariana_set}
                for child, front, side in _resolve_all_child_pairs(base_dir):
                    if child != "root" and child not in target_children:
                        continue
                    s = dict(entry)
                    full_name = name if child == "root" else f"{name}/{child}"
                    if only_subject and not (
                        full_name == only_subject or full_name.startswith(f"{only_subject}/")
                    ):
                        continue
                    s["name"] = full_name
                    s["front"] = front
                    s["side"] = side
                    subjects.append(s)
            else:
                for child, front, side in _resolve_all_child_pairs(base_dir):
                    s = dict(entry)
                    full_name = name if child == "root" else f"{name}/{child}"
                    if only_subject and not (
                        full_name == only_subject or full_name.startswith(f"{only_subject}/")
                    ):
                        continue
                    s["name"] = full_name
                    s["front"] = front
                    s["side"] = side
                    subjects.append(s)
        else:
            if name == "ariana":
                selected = "without_jacket" if ariana_set == "both" else ariana_set
                front = base_dir / selected / "front.jpeg"
                side = base_dir / selected / "side.jpeg"
            else:
                front, side = _resolve_view_paths(base_dir)
            full_name = name
            if only_subject and not (
                full_name == only_subject or full_name.startswith(f"{only_subject}/")
            ):
                continue
            entry["front"] = front
            entry["side"] = side
            subjects.append(entry)
    return subjects


def _pct_error(pred: float, actual: float) -> float:
    return abs(pred - actual) / max(abs(actual), 1e-8) * 100.0


def run_benchmark(
    data_dir: Path,
    models_dir: Path,
    subjects_file: Path,
    ariana_set: str,
    all_children: bool,
    use_qwen_preflight: bool = False,
    only_subject: str | None = None,
    device: str = "auto",
):
    rows = []
    all_errors = []
    for s in _subjects(data_dir, subjects_file, ariana_set, all_children, only_subject=only_subject):
        print(f"\n=== Running {s['name']} ===")
        if not s["front"].exists() or not s["side"].exists():
            print("  [skip] Missing front or side image")
            continue
        metrics, _, _ = compare_models(
            front_image=str(s["front"]),
            side_image=str(s["side"]),
            height_cm=s["height_cm"],
            weight_kg=s["weight_kg"],
            models_dir=str(models_dir),
            gender=s["gender"],
            age=s["age"],
            use_qwen_preflight=use_qwen_preflight,
            device=device,
        )
        subject_errors = {}
        valid_keys = []
        for k in MEASURE_KEYS:
            actual_raw = s["actual"].get(k)
            pred_raw = metrics.get(k)
            if actual_raw is None or pred_raw is None:
                continue
            pred = float(pred_raw)
            actual = float(actual_raw)
            err_pct = _pct_error(pred, actual)
            subject_errors[k] = err_pct
            valid_keys.append(k)
            all_errors.append(err_pct)
        rows.append(
            {
                "name": s["name"],
                "predicted": {k: (float(metrics[k]) if metrics.get(k) is not None else None) for k in MEASURE_KEYS},
                "actual": s["actual"],
                "error_pct": {k: (round(subject_errors[k], 2) if k in subject_errors else None) for k in MEASURE_KEYS},
                "avg_error_pct": round(mean(subject_errors.values()), 2) if subject_errors else None,
                "n_measures_used": len(valid_keys),
                "fit_loss": float(metrics.get("fit_loss", 0.0)),
                "selected_model": metrics.get("selected_model"),
            }
        )

    per_measure_errors = {}
    for k in MEASURE_KEYS:
        vals = [r["error_pct"][k] for r in rows if r["error_pct"][k] is not None]
        per_measure_errors[k] = round(mean(vals), 2) if vals else None
    summary = {
        "subjects": rows,
        "per_measure_avg_error_pct": per_measure_errors,
        "overall_avg_error_pct": round(mean(all_errors), 2) if all_errors else None,
        "worst_single_error_pct": round(max(all_errors), 2) if all_errors else None,
        "n_subjects": len(rows),
    }
    return summary


def print_report(summary: dict):
    print("\n\n================ BENCHMARK REPORT ================")
    for s in summary["subjects"]:
        avg_txt = f"{s['avg_error_pct']:.2f}%" if s["avg_error_pct"] is not None else "N/A"
        print(f"\n[{s['name'].upper()}] avg error: {avg_txt} (measures used: {s.get('n_measures_used', 0)})")
        for k in MEASURE_KEYS:
            p = s["predicted"][k]
            a = s["actual"][k]
            e = s["error_pct"][k]
            p_txt = f"{p:6.1f}" if p is not None else "   N/A"
            a_txt = f"{a:6.1f}" if a is not None else "   N/A"
            e_txt = f"{e:5.2f}%" if e is not None else "  N/A"
            print(f"  {k:14s} pred={p_txt}  actual={a_txt}  err={e_txt}")
    print("\n[PER-MEASUREMENT AVG ERROR]")
    for k in MEASURE_KEYS:
        v = summary["per_measure_avg_error_pct"][k]
        v_txt = f"{v:5.2f}%" if v is not None else "  N/A"
        print(f"  {k:14s} {v_txt}")
    print("\n[OVERALL]")
    print(f"  subjects:              {summary['n_subjects']}")
    overall = summary["overall_avg_error_pct"]
    worst = summary["worst_single_error_pct"]
    overall_txt = f"{overall:.2f}%" if overall is not None else "N/A"
    worst_txt = f"{worst:.2f}%" if worst is not None else "N/A"
    print(f"  overall avg error:     {overall_txt}")
    print(f"  worst single error:    {worst_txt}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark body scan results against actual measurements.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument(
        "--subjects-file",
        default="scripts/benchmark_subjects.json",
        help="JSON file containing subject profile + actual measurements.",
    )
    parser.add_argument("--ariana-set", choices=["without_jacket", "with_jacket", "both"], default="without_jacket")
    parser.add_argument(
        "--all-children",
        action="store_true",
        help="Run all available front/side pairs under each subject folder in data.",
    )
    parser.add_argument(
        "--save-json",
        default="outputs/benchmarks/benchmark_results.json",
        help="Path to save benchmark JSON report.",
    )
    parser.add_argument(
        "--qwen-preflight",
        action="store_true",
        help="Run Qwen-VL swap/clothing check per subject (needs QWEN_API_KEY; slower, uses API quota).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device preference. auto=use CUDA when available, else CPU.",
    )
    parser.add_argument(
        "--only-subject",
        help=(
            "Run benchmark for a single subject only. "
            "Matches either the base name from the subjects file (e.g. 'ben') "
            "or a full name including child (e.g. 'ben/01')."
        ),
    )
    args = parser.parse_args()

    summary = run_benchmark(
        data_dir=Path(args.data_dir),
        models_dir=Path(args.models_dir),
        subjects_file=Path(args.subjects_file),
        ariana_set=args.ariana_set,
        all_children=args.all_children,
        use_qwen_preflight=args.qwen_preflight,
        only_subject=args.only_subject,
        device=args.device,
    )
    print_report(summary)

    out = Path(args.save_json)
    if out.parent and str(out.parent) not in {"", "."}:
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved JSON report to: {out}")


if __name__ == "__main__":
    main()
