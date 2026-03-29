from __future__ import annotations

import platform
import shutil

from .catalog import RUNTIME_CATALOG
from .models import MachineProfile, RuntimeAvailability


RUNTIME_COMMANDS: dict[str, list[str]] = {
    "ollama": ["ollama"],
    "llama-cpp": ["llama-server", "llama-cli", "llama-cpp-server"],
    "lm-studio": ["lms", "lmstudio"],
    "mlx": ["mlx_lm", "mlx"],
    "vllm": ["vllm"],
}

INSTALL_HINTS: dict[str, str] = {
    "ollama": "Install from https://ollama.com/download and verify with `ollama --version`.",
    "llama-cpp": "Install llama.cpp binaries or build from source, then expose `llama-server` or `llama-cli` on PATH.",
    "lm-studio": "Install LM Studio desktop app and optional CLI tooling if you want shell-driven workflows.",
    "mlx": "Install `mlx-lm` on Apple Silicon with `python -m pip install mlx-lm`.",
    "vllm": "Install vLLM on a Linux NVIDIA box with CUDA-compatible drivers and `python -m pip install vllm`.",
}


def detect_runtime_availability(machine: MachineProfile) -> list[RuntimeAvailability]:
    current_os = platform.system()
    results: list[RuntimeAvailability] = []
    for runtime in RUNTIME_CATALOG:
        if runtime.apple_only and not machine.is_apple_silicon:
            results.append(
                RuntimeAvailability(
                    runtime=runtime.display_name,
                    status="unsupported-on-this-os",
                    evidence="requires Apple Silicon",
                    install_hint=INSTALL_HINTS.get(runtime.slug),
                )
            )
            continue
        if runtime.linux_only and current_os != "Linux":
            results.append(
                RuntimeAvailability(
                    runtime=runtime.display_name,
                    status="unsupported-on-this-os",
                    evidence="recommended only on Linux",
                    install_hint=INSTALL_HINTS.get(runtime.slug),
                )
            )
            continue
        found = next((cmd for cmd in RUNTIME_COMMANDS.get(runtime.slug, []) if shutil.which(cmd)), None)
        if found:
            results.append(
                RuntimeAvailability(
                    runtime=runtime.display_name,
                    status="installed",
                    evidence=f"found `{found}` on PATH",
                    install_hint=None,
                )
            )
        else:
            results.append(
                RuntimeAvailability(
                    runtime=runtime.display_name,
                    status="not-installed",
                    evidence="no known executable found on PATH",
                    install_hint=INSTALL_HINTS.get(runtime.slug),
                )
            )
    return results
