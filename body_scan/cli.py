import argparse
import json

from .pipeline import run_scan


def _parse():
    p = argparse.ArgumentParser(description="Multi-View Body Scanner v2")
    p.add_argument("--front", default="data/deckson/front.jpeg")
    p.add_argument("--side", default="data/deckson/side.jpeg")
    p.add_argument("--height-cm", type=float, default=175.0)
    p.add_argument("--weight-kg", type=float, default=70.0)
    p.add_argument("--models-dir", default="./models")
    p.add_argument("--export", default="outputs/output_body.glb")
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device preference. auto=use CUDA when available, else CPU.",
    )
    return p.parse_args()


def main():
    args = _parse()
    results = run_scan(
        front_path=args.front,
        side_path=args.side,
        height_cm=args.height_cm,
        weight_kg=args.weight_kg,
        models_dir=args.models_dir,
        export_path=args.export,
        device=args.device,
    )
    print("\n=== BODY SCAN RESULTS ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
