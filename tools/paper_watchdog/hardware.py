"""Hardware probe used by the feasibility gate."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _sysctl(name: str) -> str | None:
    try:
        result = subprocess.run(
            ["sysctl", "-n", name],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def _ram_bytes() -> int | None:
    if sys.platform == "darwin":
        value = _sysctl("hw.memsize")
        if value and value.isdigit():
            return int(value)
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
        except OSError:
            pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and pages > 0:
            return int(page_size * pages)
    except (ValueError, OSError, AttributeError):
        return None
    return None


def probe_hardware(*, with_torch: bool = True) -> dict[str, Any]:
    """Return a compact description of the machine the watchdog is running on."""
    info: dict[str, Any] = {
        "platform": sys.platform,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "processor": _sysctl("machdep.cpu.brand_string") if sys.platform == "darwin" else platform.processor() or None,
    }
    ram = _ram_bytes()
    info["ram_bytes"] = ram
    info["ram_gb"] = round(ram / (1024**3), 1) if ram else None
    try:
        usage = shutil.disk_usage(Path.cwd())
        info["disk_free_gb"] = round(usage.free / (1024**3), 1)
    except OSError:
        info["disk_free_gb"] = None
    if with_torch:
        try:
            import torch

            info["torch_version"] = torch.__version__
            mps = getattr(torch.backends, "mps", None)
            info["mps_available"] = bool(mps is not None and mps.is_available())
            info["cuda_available"] = bool(torch.cuda.is_available())
        except Exception as exc:  # pragma: no cover - torch is optional for the watcher
            info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info
