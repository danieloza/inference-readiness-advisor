from __future__ import annotations

from .models import GPUProfile, MachineProfile

SAMPLE_PROFILES: dict[str, MachineProfile] = {
    "budget-laptop": MachineProfile(
        os_name="Windows",
        os_version="11",
        architecture="amd64",
        cpu_name="Ryzen 5 5600H",
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        total_ram_gb=16.0,
        available_ram_gb=11.5,
        gpus=[],
        is_apple_silicon=False,
    ),
    "gaming-rig": MachineProfile(
        os_name="Linux",
        os_version="6.x",
        architecture="x86_64",
        cpu_name="Ryzen 9 7900X",
        cpu_physical_cores=12,
        cpu_logical_cores=24,
        total_ram_gb=64.0,
        available_ram_gb=52.0,
        gpus=[GPUProfile(name="RTX 4080 SUPER", vendor="nvidia", vram_gb=16.0)],
        is_apple_silicon=False,
    ),
    "apple-pro": MachineProfile(
        os_name="Darwin",
        os_version="15.x",
        architecture="arm64",
        cpu_name="Apple M3 Pro",
        cpu_physical_cores=12,
        cpu_logical_cores=12,
        total_ram_gb=36.0,
        available_ram_gb=30.0,
        gpus=[],
        is_apple_silicon=True,
    ),
    "workstation-4090": MachineProfile(
        os_name="Linux",
        os_version="6.x",
        architecture="x86_64",
        cpu_name="Intel Core i9-14900K",
        cpu_physical_cores=24,
        cpu_logical_cores=32,
        total_ram_gb=96.0,
        available_ram_gb=78.0,
        gpus=[GPUProfile(name="RTX 4090", vendor="nvidia", vram_gb=24.0)],
        is_apple_silicon=False,
    ),
}
