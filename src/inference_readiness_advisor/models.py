from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


TargetProfile = Literal["balanced", "chat", "coding", "rag", "agentic"]
ScenarioProfile = Literal["starter-chat", "private-rag", "coding-copilot", "agent-runner", "offline-lab"]


class GPUProfile(BaseModel):
    name: str
    vendor: str = "unknown"
    vram_gb: float = 0.0
    driver: str | None = None


class MachineProfile(BaseModel):
    os_name: str
    os_version: str
    architecture: str
    cpu_name: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    gpus: list[GPUProfile] = Field(default_factory=list)
    is_apple_silicon: bool = False


class RuntimeSpec(BaseModel):
    slug: str
    display_name: str
    mode: Literal["cpu", "gpu", "unified"]
    strengths: list[str]
    min_vram_gb: float = 0.0
    apple_only: bool = False
    linux_only: bool = False
    desktop_friendly: bool = False
    memory_headroom_gb: float = 2.0


class RuntimeAvailability(BaseModel):
    runtime: str
    status: Literal["installed", "not-installed", "unsupported-on-this-os"]
    evidence: str
    install_hint: str | None = None


class ModelSpec(BaseModel):
    slug: str
    display_name: str
    family: str
    params_b: float
    context_k: int
    quality_score: int
    strengths: list[str]


class Recommendation(BaseModel):
    runtime: str
    model: str
    quantization: str
    target: TargetProfile
    readiness_score: int
    fit_confidence: Literal["high", "medium", "low"]
    memory_requirement_gb: float
    memory_budget_gb: float
    latency_band: Literal["fast", "moderate", "slow"]
    rationale: list[str]


class ReadinessReport(BaseModel):
    machine: MachineProfile
    target: TargetProfile
    scenario: str | None = None
    overall_score: int
    readiness_tier: Literal["not-ready", "starter", "capable", "strong", "excellent"]
    device_class: str
    available_runtimes: list[str]
    runtime_availability: list[RuntimeAvailability]
    recommendations: list[Recommendation]
    bottlenecks: list[str]
    upgrade_advice: list[str]
    next_steps: list[str]
    hosted_recommendation: str
