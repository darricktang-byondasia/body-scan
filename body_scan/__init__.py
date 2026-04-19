__all__ = ["run_scan"]


def run_scan(*args, **kwargs):
    from .pipeline import run_scan as _run_scan

    return _run_scan(*args, **kwargs)
