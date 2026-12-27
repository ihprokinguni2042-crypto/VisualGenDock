"""Local CPU, memory, accelerator, and encoder discovery."""

from __future__ import annotations

import csv
import importlib
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def accelerator_kind(torch: Any) -> str | None:
    """Return the accelerator exposed by this PyTorch installation."""
    try:
        if torch.cuda.is_available():
            return "rocm" if torch.version.hip else "cuda"
    except (AttributeError, RuntimeError, OSError):
        pass
    return None


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _number(text: str, multiplier: int = 1) -> int | None:
    try:
        value = int(text)
    except ValueError:
        return None
    return value * multiplier if value >= 0 else None


def _cpu_name(cpuinfo: Path) -> str:
    for line in _text(cpuinfo).splitlines():
        key, _, value = line.partition(":")
        if key.strip() in {"model name", "Hardware", "uarch"} and value.strip():
            return value.strip()
    return platform.processor() or platform.machine() or "Unknown CPU"


def _cpu_threads() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def _memory(meminfo: Path) -> dict[str, int | None]:
    values = {}
    for line in _text(meminfo).splitlines():
        key, _, value = line.partition(":")
        fields = value.split()
        if len(fields) == 2 and fields[1] == "kB":
            values[key] = _number(fields[0], 1024)
    return {
        "ram_total": values.get("MemTotal"),
        "ram_available": values.get("MemAvailable"),
    }


def _device(
    kind: str,
    index: int,
    name: str,
    total: int | None,
    free: int | None,
    usable: bool,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "index": index,
        "name": name,
        "vram_total": total,
        "vram_free": free,
        "usable": usable,
    }


def _torch_devices() -> tuple[str | None, list[dict[str, Any]]]:
    try:
        torch = importlib.import_module("torch")
    except (ImportError, RuntimeError, OSError):
        return None, []
    kind = accelerator_kind(torch)
    if kind is None:
        return None, []
    try:
        device_count = torch.cuda.device_count()
    except (RuntimeError, OSError):
        return None, []

    devices = []
    for index in range(device_count):
        try:
            properties = torch.cuda.get_device_properties(index)
        except (RuntimeError, OSError):
            continue
        try:
            free, _ = torch.cuda.mem_get_info(index)
        except (RuntimeError, OSError):
            free = None
        devices.append(_device(kind, index, properties.name, properties.total_memory, free, True))
    return (kind if devices else None), devices


def _nvidia_devices() -> list[dict[str, Any]]:
    cli = shutil.which("nvidia-smi")
    if cli is None:
        return []
    try:
        result = subprocess.run(
            [
                cli,
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    devices = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 4:
            continue
        raw_index, name, total, free = (field.strip() for field in row)
        index = _number(raw_index)
        if index is not None and name:
            devices.append(
                _device(
                    "cuda",
                    index,
                    name,
                    _number(total, 1024**2),
                    _number(free, 1024**2),
                    False,
                )
            )
    return devices


def _amd_devices(drm: Path) -> list[dict[str, Any]]:
    devices = []
    for card in sorted(drm.glob("card[0-9]*")):
        match = re.fullmatch(r"card(\d+)", card.name)
        if match is None:
            continue
        device = card / "device"
        if _text(device / "vendor") != "0x1002":
            continue
        name = _text(device / "product_name")
        if not name:
            product_id = _text(device / "device")
            name = f"AMD GPU {product_id}".rstrip()
        total = _number(_text(device / "mem_info_vram_total"))
        used = _number(_text(device / "mem_info_vram_used"))
        free = max(0, total - used) if total is not None and used is not None else None
        devices.append(_device("rocm", int(match[1]), name, total, free, False))
    return devices


def detect() -> dict[str, Any]:
    """Report resources in bytes and distinguish usable and driver-only devices."""
    kind, devices = _torch_devices()
    if kind != "cuda":
        devices.extend(_nvidia_devices())
    if kind != "rocm":
        devices.extend(_amd_devices(Path("/sys/class/drm")))
    return {
        "cpu": _cpu_name(Path("/proc/cpuinfo")),
        "cpu_threads": _cpu_threads(),
        **_memory(Path("/proc/meminfo")),
        "devices": devices,
        "recommended_device": "cuda" if kind is not None else "cpu",
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }
