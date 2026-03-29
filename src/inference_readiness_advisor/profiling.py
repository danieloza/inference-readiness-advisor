from __future__ import annotations

import csv
import platform
import subprocess
from io import StringIO

import psutil

from .models import GPUProfile, MachineProfile


def _round_gb(value: float) -> float:
    return round(value, 1)


def _run_command(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, check=False, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _detect_nvidia_gpus() -> list[GPUProfile]:
    output = _run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if not output:
        return []
    gpus: list[GPUProfile] = []
    reader = csv.reader(StringIO(output))
    for row in reader:
        if len(row) < 3:
            continue
        name, memory_mb, driver = [item.strip() for item in row[:3]]
        try:
            vram_gb = round(float(memory_mb) / 1024, 1)
        except ValueError:
            continue
        gpus.append(GPUProfile(name=name, vendor="nvidia", vram_gb=vram_gb, driver=driver))
    return gpus


def _detect_windows_gpus() -> list[GPUProfile]:
    if platform.system() != "Windows":
        return []
    output = _run_command(["wmic", "path", "win32_VideoController", "get", "Name,AdapterRAM", "/format:csv"])
    if not output:
        return []
    gpus: list[GPUProfile] = []
    reader = csv.DictReader(StringIO(output))
    for row in reader:
        name = (row.get("Name") or "").strip()
        ram_raw = (row.get("AdapterRAM") or "").strip()
        if not name:
            continue
        try:
            vram_gb = round(int(ram_raw) / (1024**3), 1) if ram_raw else 0.0
        except ValueError:
            vram_gb = 0.0
        lowered = name.lower()
        if "nvidia" in lowered:
            vendor = "nvidia"
        elif "amd" in lowered or "radeon" in lowered:
            vendor = "amd"
        elif "intel" in lowered or "arc" in lowered:
            vendor = "intel"
        else:
            vendor = "unknown"
        gpus.append(GPUProfile(name=name, vendor=vendor, vram_gb=vram_gb))
    return gpus


def detect_gpus() -> list[GPUProfile]:
    nvidia = _detect_nvidia_gpus()
    if nvidia:
        return nvidia
    windows = _detect_windows_gpus()
    if windows:
        return windows
    return []


def profile_machine() -> MachineProfile:
    memory = psutil.virtual_memory()
    architecture = platform.machine().lower()
    os_name = platform.system()
    cpu_name = platform.processor() or platform.uname().processor or "Unknown CPU"
    is_apple_silicon = os_name == "Darwin" and architecture in {"arm64", "aarch64"}
    return MachineProfile(
        os_name=os_name,
        os_version=platform.version(),
        architecture=architecture,
        cpu_name=cpu_name,
        cpu_physical_cores=psutil.cpu_count(logical=False) or 1,
        cpu_logical_cores=psutil.cpu_count(logical=True) or 1,
        total_ram_gb=_round_gb(memory.total / (1024**3)),
        available_ram_gb=_round_gb(memory.available / (1024**3)),
        gpus=detect_gpus(),
        is_apple_silicon=is_apple_silicon,
    )
