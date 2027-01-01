"""Small, dependency-light statistics helpers used by the benchmark harness.

Everything here is pure Python so it can be unit-tested without a model,
PyTorch, or a network connection.
"""
from __future__ import annotations

import math
import os
import statistics
from typing import Iterable, Optional


def percentile(values: list[float], pct: float) -> float:
    """Return the ``pct``-th percentile (0-100) using linear interpolation.

    This matches NumPy's default ``linear`` method so numbers in the report
    can be reproduced with ``numpy.percentile``.
    """
    if not values:
        raise ValueError("percentile() needs at least one value")
    if not 0.0 <= pct <= 100.0:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def summarize(values: Iterable[float]) -> dict:
    """Summarise repeated measurements: mean / p50 / p95 / min / max / stdev."""
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None,
                "min": None, "max": None, "stdev": None}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "p50": round(percentile(vals, 50), 4),
        "p95": round(percentile(vals, 95), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "stdev": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
    }


def rss_mb() -> Optional[float]:
    """Resident set size of this process in MiB, or None if unavailable."""
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def system_info() -> dict:
    """Describe the machine a benchmark ran on (for honest reporting)."""
    import platform

    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "processor": platform.processor() or platform.machine(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
        info["ram_available_gb"] = round(vm.available / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch"] = None
    return info
