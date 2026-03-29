from __future__ import annotations

from math import floor

from .catalog import MODEL_CATALOG, QUANTIZATION_FACTORS, RUNTIME_CATALOG, SCENARIO_TARGET_MAP, TARGET_SETTINGS
from .models import MachineProfile, ModelSpec, ReadinessReport, Recommendation, RuntimeAvailability, RuntimeSpec, ScenarioProfile, TargetProfile
from .runtime_detection import detect_runtime_availability


def _runtime_supported(machine: MachineProfile, runtime: RuntimeSpec) -> bool:
    if runtime.apple_only and not machine.is_apple_silicon:
        return False
    if runtime.linux_only and machine.os_name != "Linux":
        return False
    if runtime.mode == "gpu":
        return any(gpu.vendor == "nvidia" and gpu.vram_gb >= runtime.min_vram_gb for gpu in machine.gpus)
    return True


def _memory_budget(machine: MachineProfile, runtime: RuntimeSpec) -> float:
    if runtime.mode == "gpu":
        candidate = max((gpu.vram_gb for gpu in machine.gpus if gpu.vendor == "nvidia"), default=0.0)
        return max(round(candidate - runtime.memory_headroom_gb, 1), 0.0)
    if runtime.mode == "unified":
        unified = min(machine.total_ram_gb * 0.72, max(machine.available_ram_gb * 0.9, machine.total_ram_gb * 0.5))
        return max(round(unified - runtime.memory_headroom_gb, 1), 0.0)
    cpu_budget = min(machine.total_ram_gb * 0.7, max(machine.available_ram_gb * 0.85, machine.total_ram_gb * 0.45))
    return max(round(cpu_budget - runtime.memory_headroom_gb, 1), 0.0)


def _estimate_memory_requirement(model: ModelSpec, runtime: RuntimeSpec, quantization: str) -> float:
    runtime_overhead = 0.9 if runtime.mode == "gpu" else 1.6
    if runtime.mode == "unified":
        runtime_overhead = 1.2
    quant_factor = QUANTIZATION_FACTORS[quantization]
    return round(model.params_b * quant_factor + runtime_overhead, 1)


def _latency_band(machine: MachineProfile, runtime: RuntimeSpec, model: ModelSpec) -> str:
    if runtime.mode == "gpu" and any(gpu.vram_gb >= 16 for gpu in machine.gpus):
        return "fast"
    if runtime.mode == "unified" and machine.total_ram_gb >= 24:
        return "fast"
    if machine.cpu_logical_cores >= 12 and model.params_b <= 8:
        return "moderate"
    return "slow"


def _readiness_tier(score: int) -> str:
    if score < 35:
        return "not-ready"
    if score < 55:
        return "starter"
    if score < 72:
        return "capable"
    if score < 88:
        return "strong"
    return "excellent"


def _fit_confidence(memory_requirement: float, memory_budget: float) -> str:
    if memory_budget <= 0:
        return "low"
    margin = memory_budget - memory_requirement
    ratio = margin / memory_budget
    if ratio >= 0.2:
        return "high"
    if ratio >= 0.05:
        return "medium"
    return "low"


def _target_quality_score(model: ModelSpec, target: TargetProfile) -> int:
    settings = TARGET_SETTINGS[target]
    ideal_params = float(settings["ideal_params"])
    min_context = int(settings["min_context"])
    low, high = settings["sweet_spot"]  # type: ignore[assignment]
    score = model.quality_score
    score -= int(abs(model.params_b - ideal_params) * 2.5)
    if model.context_k >= min_context:
        score += 4
    if target in model.strengths:
        score += 8
    if not (low <= model.params_b <= high):
        score -= 6
    return max(min(score, 100), 0)


def _runtime_score(machine: MachineProfile, runtime: RuntimeSpec, target: TargetProfile) -> int:
    score = 55
    if runtime.slug == "mlx" and machine.is_apple_silicon:
        score += 20
    if runtime.slug == "vllm" and any(gpu.vram_gb >= 16 for gpu in machine.gpus):
        score += 20
    if runtime.slug == "ollama":
        score += 8
    if target == "agentic" and runtime.slug in {"ollama", "vllm"}:
        score += 4
    if target == "coding" and runtime.slug in {"vllm", "mlx", "llama-cpp"}:
        score += 4
    return min(score, 100)


def _recommendations(machine: MachineProfile, target: TargetProfile) -> list[Recommendation]:
    recommendations: list[Recommendation] = []
    for runtime in RUNTIME_CATALOG:
        if not _runtime_supported(machine, runtime):
            continue
        memory_budget = _memory_budget(machine, runtime)
        if memory_budget <= 0:
            continue
        for model in MODEL_CATALOG:
            for quantization in QUANTIZATION_FACTORS:
                memory_requirement = _estimate_memory_requirement(model, runtime, quantization)
                if memory_requirement > memory_budget:
                    continue
                quality_score = _target_quality_score(model, target)
                readiness = floor((quality_score * 0.55) + (_runtime_score(machine, runtime, target) * 0.25))
                fit_margin = memory_budget - memory_requirement
                readiness += min(floor(fit_margin * 2), 15)
                if quantization == "BF16" and runtime.mode == "cpu":
                    readiness -= 8
                if runtime.slug == "lm-studio" and target == "agentic":
                    readiness -= 5
                if runtime.slug == "vllm" and model.params_b < 7:
                    readiness -= 4
                confidence = _fit_confidence(memory_requirement, memory_budget)
                rationale = [
                    f"{runtime.display_name} suits the detected {machine.os_name.lower()} runtime path.",
                    f"{model.display_name} aligns with the {target} target profile.",
                    f"Estimated memory usage {memory_requirement} GB fits inside a {memory_budget} GB budget.",
                ]
                if runtime.slug == "mlx":
                    rationale.append("Unified memory makes MLX a better fit than CPU-first desktop runtimes on this machine.")
                if runtime.slug == "vllm":
                    rationale.append("This path is oriented toward stronger throughput and API-style serving, not only desktop experimentation.")
                if quantization == "Q4_K_M":
                    rationale.append("Q4_K_M is treated as the safest starter quantization for constrained local setups.")
                if confidence == "low":
                    rationale.append("Fit margin is tight, so background load or larger context windows may hurt stability.")
                recommendations.append(
                    Recommendation(
                        runtime=runtime.display_name,
                        model=model.display_name,
                        quantization=quantization,
                        target=target,
                        readiness_score=max(min(readiness, 100), 0),
                        fit_confidence=confidence,  # type: ignore[arg-type]
                        memory_requirement_gb=memory_requirement,
                        memory_budget_gb=memory_budget,
                        latency_band=_latency_band(machine, runtime, model),  # type: ignore[arg-type]
                        rationale=rationale,
                    )
                )
    recommendations.sort(key=lambda item: (item.readiness_score, 1 if item.fit_confidence == "high" else 0, -item.memory_requirement_gb), reverse=True)
    deduped: list[Recommendation] = []
    seen: set[tuple[str, str]] = set()
    for item in recommendations:
        key = (item.runtime, item.model)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) == 5:
            break
    return deduped


def _device_class(machine: MachineProfile) -> str:
    max_vram = max((gpu.vram_gb for gpu in machine.gpus), default=0.0)
    if machine.is_apple_silicon and machine.total_ram_gb >= 24:
        return "unified-memory workstation"
    if max_vram >= 24:
        return "gpu-first inference box"
    if max_vram >= 8:
        return "hybrid developer workstation"
    if machine.total_ram_gb >= 32:
        return "cpu-heavy workstation"
    return "entry local inference machine"


def _bottlenecks(machine: MachineProfile, recommendations: list[Recommendation]) -> list[str]:
    issues: list[str] = []
    max_vram = max((gpu.vram_gb for gpu in machine.gpus), default=0.0)
    if max_vram < 8 and not machine.is_apple_silicon:
        issues.append("No strong GPU path detected, so most plans are CPU-bound and slower.")
    if machine.total_ram_gb < 16:
        issues.append("System RAM is the first hard limit for practical 7B+ local inference.")
    if machine.cpu_logical_cores < 8:
        issues.append("Lower CPU concurrency will make CPU-first runtimes feel sluggish under heavier prompts.")
    if not recommendations:
        issues.append("No stable local plan passed the fit heuristics for this machine.")
    return issues


def _upgrade_advice(machine: MachineProfile, recommendations: list[Recommendation]) -> list[str]:
    advice: list[str] = []
    max_vram = max((gpu.vram_gb for gpu in machine.gpus), default=0.0)
    if not recommendations:
        advice.append("Use hosted inference first, or upgrade to at least 16 GB RAM for a realistic local starting point.")
    if max_vram < 12 and not machine.is_apple_silicon:
        advice.append("A 12-16 GB NVIDIA GPU would unlock much stronger coding and agentic plans.")
    if machine.total_ram_gb < 32:
        advice.append("32 GB system RAM is a meaningful breakpoint for smoother 7B-14B local workflows.")
    if machine.is_apple_silicon and machine.total_ram_gb < 24:
        advice.append("An Apple Silicon machine with 24 GB+ unified memory would materially improve MLX options.")
    if not advice:
        advice.append("This machine is already viable for local work. Next gains come from faster storage and cleaner runtime setup.")
    return advice


def _next_steps(
    recommendations: list[Recommendation],
    runtime_availability: list[RuntimeAvailability],
    target: TargetProfile,
) -> list[str]:
    if not recommendations:
        return [
            "Use hosted inference first for this workload instead of forcing a weak local setup.",
            "Upgrade RAM or move to a stronger GPU box before targeting 7B+ production-like workflows.",
        ]
    top = recommendations[0]
    runtime_status = next((item for item in runtime_availability if item.runtime == top.runtime), None)
    steps = [f"Start with {top.runtime} and {top.model} at {top.quantization} for {target}."]
    if runtime_status and runtime_status.status != "installed":
        steps.append(f"Install {top.runtime} first; it is currently {runtime_status.status}.")
    else:
        steps.append(f"{top.runtime} already appears to be installed, so this plan is runnable without extra runtime setup.")
    if top.fit_confidence != "high":
        steps.append("Keep context windows conservative and close heavy background apps to avoid memory pressure.")
    if top.latency_band == "slow":
        steps.append("Treat this as an experimentation path, not a latency-sensitive daily driver.")
    if runtime_status and runtime_status.install_hint and runtime_status.status != "installed":
        steps.append(runtime_status.install_hint)
    return steps


def _hosted_recommendation(machine: MachineProfile, recommendations: list[Recommendation], target: TargetProfile) -> str:
    if not recommendations:
        return f"Hosted inference is the safer default for {target} on this machine."
    top = recommendations[0]
    if top.readiness_score < 50 or top.latency_band == "slow":
        return f"Use local inference for prototyping only; choose hosted inference for a smoother {target} daily workflow."
    if top.readiness_score < 72:
        return f"Local inference is viable for {target}, but hosted inference still wins on convenience and scale."
    return f"Local inference is credible for {target} on this machine; hosted inference is optional rather than mandatory."


def build_report(machine: MachineProfile, target: TargetProfile, scenario: ScenarioProfile | None = None) -> ReadinessReport:
    if scenario:
        target = SCENARIO_TARGET_MAP[scenario]
    recommendations = _recommendations(machine, target)
    available_runtimes = [runtime.display_name for runtime in RUNTIME_CATALOG if _runtime_supported(machine, runtime)]
    runtime_availability = detect_runtime_availability(machine)
    overall_score = recommendations[0].readiness_score if recommendations else 28
    return ReadinessReport(
        machine=machine,
        target=target,
        scenario=scenario,
        overall_score=overall_score,
        readiness_tier=_readiness_tier(overall_score),  # type: ignore[arg-type]
        device_class=_device_class(machine),
        available_runtimes=available_runtimes,
        runtime_availability=runtime_availability,
        recommendations=recommendations,
        bottlenecks=_bottlenecks(machine, recommendations),
        upgrade_advice=_upgrade_advice(machine, recommendations),
        next_steps=_next_steps(recommendations, runtime_availability, target),
        hosted_recommendation=_hosted_recommendation(machine, recommendations, target),
    )
