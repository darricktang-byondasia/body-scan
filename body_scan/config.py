import os


class ConfigError(RuntimeError):
    """Raised when required environment configuration is missing/invalid."""


def resolve_alicloud_access_key() -> str:
    """Matches FC / CI that set ``ALIBABA_ACCESS_KEY_ID`` instead of ``ALICLOUD_ACCESS_KEY``."""
    for name in ("ALICLOUD_ACCESS_KEY", "ALIBABA_ACCESS_KEY_ID", "ALICLOUD_ACCESS_KEY_ID"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise ConfigError(
        "Missing credentials: set ALICLOUD_ACCESS_KEY or ALIBABA_ACCESS_KEY_ID (or ALICLOUD_ACCESS_KEY_ID)"
    )


def resolve_alicloud_secret_key() -> str:
    for name in ("ALICLOUD_SECRET_KEY", "ALIBABA_ACCESS_KEY_SECRET", "ALICLOUD_ACCESS_KEY_SECRET"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise ConfigError(
        "Missing credentials: set ALICLOUD_SECRET_KEY or ALIBABA_ACCESS_KEY_SECRET (or ALICLOUD_ACCESS_KEY_SECRET)"
    )
