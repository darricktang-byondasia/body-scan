import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from body_scan.model_bootstrap import default_manifest_path, download_models, resolve_oss_bucket, resolve_oss_endpoint


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and verify model artifacts from Alibaba Cloud OSS.")
    parser.add_argument("--manifest", default="", help="Path to model manifest JSON (default: repo models.json).")
    parser.add_argument("--models-dir", default="models", help="Local models directory.")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("ALICLOUD_OSS_ENDPOINT", ""),
        help="OSS endpoint, e.g. oss-cn-hangzhou.aliyuncs.com (or set ALICLOUD_OSS_ENDPOINT).",
    )
    parser.add_argument(
        "--bucket",
        default=os.getenv("ALICLOUD_OSS_BUCKET", ""),
        help="OSS bucket name (or set ALICLOUD_OSS_BUCKET).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = _parse_args()
    manifest = Path(args.manifest) if args.manifest.strip() else default_manifest_path()
    endpoint = args.endpoint.strip() or resolve_oss_endpoint()
    bucket = args.bucket.strip() or resolve_oss_bucket()
    # CLI prints via logging in model_bootstrap when log=...; use print-friendly wrapper
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download_models(
        manifest_path=manifest,
        model_dir=Path(args.models_dir),
        endpoint=endpoint,
        bucket_name=bucket,
        log=logging.getLogger("download_models"),
    )


if __name__ == "__main__":
    main()
