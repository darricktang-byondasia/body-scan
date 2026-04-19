"""
Benchmark runtime differences between CPU and CUDA device modes.

Example:
  python -m scripts.benchmark_device_speed --all-children --repeats 1 \
      --save-json outputs/benchmarks/device_speed.json
"""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

from scripts.body_scan_compare import compare_models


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
            candidates.append((d.name, front, side))
    if not candidates:
        raise FileNotFoundError(f"No front/side pair found under: {base_dir}")
    candidates.sort(key=lambda x: x[0])
    _, front, side = candidates[-1]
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


def _load_subject_templates(data_dir: Path, subjects_file: Path) -> list[dict]:
    raw = json.loads(subjects_file.read_text(encoding="utf-8"))
    subjects = []
    for item in raw:
        subjects.append(
            {
                "name": item["name"],
                "base_dir": data_dir / item["name"],
                "height_cm": float(item["height_cm"]),
                "weight_kg": float(item["weight_kg"]),
                "gender": item["gender"],
                "age": int(item["age"]),
            }
        )
    return subjects


def _subjects(data_dir: Path, subjects_file: Path, ariana_set: str, all_children: bool) -> list[dict]:
    subjects = []
    for t in _load_subject_templates(data_dir, subjects_file):
        entry = dict(t)
        name = entry["name"]
        base_dir = entry.pop("base_dir")
        if all_children:
            if name == "ariana":
                allowed = {"without_jacket", "with_jacket"} if ariana_set == "both" else {ariana_set}
                for child, front, side in _resolve_all_child_pairs(base_dir):
                    if child != "root" and child not in allowed:
                        continue
                    s = dict(entry)
                    s["name"] = name if child == "root" else f"{name}/{child}"
                    s["front"] = front
                    s["side"] = side
                    subjects.append(s)
            else:
                for child, front, side in _resolve_all_child_pairs(base_dir):
                    s = dict(entry)
                    s["name"] = name if child == "root" else f"{name}/{child}"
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
            entry["front"] = front
            entry["side"] = side
            subjects.append(entry)
    return subjects


def _time_single_subject(subject: dict, models_dir: Path, device: str, use_qwen_preflight: bool) -> float:
    t0 = time.perf_counter()
    compare_models(
        front_image=str(subject["front"]),
        side_image=str(subject["side"]),
        height_cm=subject["height_cm"],
        weight_kg=subject["weight_kg"],
        models_dir=str(models_dir),
        gender=subject["gender"],
        age=subject["age"],
        use_qwen_preflight=use_qwen_preflight,
        device=device,
    )
    return time.perf_counter() - t0


def _run_device(
    subjects: list[dict], models_dir: Path, device: str, use_qwen_preflight: bool, repeats: int, warmup: bool
) -> dict:
    subject_rows = []
    all_times: list[float] = []

    if warmup and subjects:
        print(f"\n[WARMUP] device={device} subject={subjects[0]['name']}")
        _time_single_subject(subjects[0], models_dir, device, use_qwen_preflight)

    for subject in subjects:
        if not subject["front"].exists() or not subject["side"].exists():
            print(f"[skip] {subject['name']}: missing front/side image")
            continue
        run_times = []
        for rep in range(repeats):
            print(f"[run] device={device} subject={subject['name']} rep={rep + 1}/{repeats}")
            elapsed = _time_single_subject(subject, models_dir, device, use_qwen_preflight)
            run_times.append(elapsed)
            all_times.append(elapsed)
        subject_rows.append(
            {
                "name": subject["name"],
                "runs_sec": [round(x, 4) for x in run_times],
                "avg_sec": round(mean(run_times), 4),
                "min_sec": round(min(run_times), 4),
                "max_sec": round(max(run_times), 4),
            }
        )

    return {
        "device": device,
        "n_subjects": len(subject_rows),
        "repeats": repeats,
        "subject_times": subject_rows,
        "overall_avg_sec": round(mean(all_times), 4) if all_times else None,
        "overall_min_sec": round(min(all_times), 4) if all_times else None,
        "overall_max_sec": round(max(all_times), 4) if all_times else None,
        "total_time_sec": round(sum(all_times), 4),
    }


def _summarize(cpu: dict, cuda: dict) -> dict:
    cpu_total = cpu.get("total_time_sec") or 0.0
    cuda_total = cuda.get("total_time_sec") or 0.0
    speedup = (cpu_total / cuda_total) if cpu_total > 0 and cuda_total > 0 else None
    faster = "cuda" if speedup and speedup > 1 else ("cpu" if speedup and speedup < 1 else "tie")
    return {
        "cpu_total_time_sec": cpu_total,
        "cuda_total_time_sec": cuda_total,
        "speedup_cpu_over_cuda_x": round(speedup, 4) if speedup is not None else None,
        "faster_device": faster,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark processing speed: CPU vs CUDA mode.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--subjects-file", default="scripts/benchmark_subjects.json")
    parser.add_argument("--ariana-set", choices=["without_jacket", "with_jacket", "both"], default="without_jacket")
    parser.add_argument("--all-children", action="store_true")
    parser.add_argument("--qwen-preflight", action="store_true")
    parser.add_argument("--repeats", type=int, default=1, help="Number of timed runs per subject per device.")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one untimed warmup on first subject for each device.",
    )
    parser.add_argument(
        "--save-json",
        default="outputs/benchmarks/device_speed_compare.json",
        help="Path to save speed comparison JSON.",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    subjects = _subjects(Path(args.data_dir), Path(args.subjects_file), args.ariana_set, args.all_children)
    if not subjects:
        raise RuntimeError("No subjects resolved. Check data paths and subjects file.")

    print(f"Resolved subjects: {len(subjects)}")
    cpu_result = _run_device(subjects, Path(args.models_dir), "cpu", args.qwen_preflight, args.repeats, args.warmup)
    cuda_result = _run_device(subjects, Path(args.models_dir), "cuda", args.qwen_preflight, args.repeats, args.warmup)
    summary = _summarize(cpu_result, cuda_result)

    report = {
        "config": {
            "data_dir": args.data_dir,
            "models_dir": args.models_dir,
            "subjects_file": args.subjects_file,
            "ariana_set": args.ariana_set,
            "all_children": bool(args.all_children),
            "qwen_preflight": bool(args.qwen_preflight),
            "repeats": int(args.repeats),
            "warmup": bool(args.warmup),
        },
        "cpu": cpu_result,
        "cuda": cuda_result,
        "summary": summary,
    }

    print("\n=== SPEED SUMMARY ===")
    print(f"CPU total:  {summary['cpu_total_time_sec']:.4f}s")
    print(f"CUDA total: {summary['cuda_total_time_sec']:.4f}s")
    if summary["speedup_cpu_over_cuda_x"] is not None:
        print(f"CPU/CUDA speed ratio: {summary['speedup_cpu_over_cuda_x']:.4f}x")
    print(f"Faster device: {summary['faster_device']}")

    out = Path(args.save_json)
    if out.parent and str(out.parent) not in {"", "."}:
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved speed comparison JSON to: {out}")


if __name__ == "__main__":
    main()
