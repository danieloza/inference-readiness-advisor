from __future__ import annotations

from .models import ModelSpec, RuntimeSpec, ScenarioProfile, TargetProfile

QUANTIZATION_FACTORS: dict[str, float] = {
    "Q4_K_M": 0.72,
    "Q5_K_M": 0.88,
    "Q6_K": 1.02,
    "BF16": 2.15,
}

TARGET_SETTINGS: dict[TargetProfile, dict[str, float | int | tuple[float, float]]] = {
    "balanced": {"ideal_params": 7.0, "min_context": 16, "sweet_spot": (3.0, 14.0)},
    "chat": {"ideal_params": 7.0, "min_context": 8, "sweet_spot": (3.0, 14.0)},
    "coding": {"ideal_params": 14.0, "min_context": 16, "sweet_spot": (7.0, 32.0)},
    "rag": {"ideal_params": 8.0, "min_context": 32, "sweet_spot": (7.0, 14.0)},
    "agentic": {"ideal_params": 14.0, "min_context": 16, "sweet_spot": (7.0, 32.0)},
}

SCENARIO_TARGET_MAP: dict[ScenarioProfile, TargetProfile] = {
    "starter-chat": "chat",
    "private-rag": "rag",
    "coding-copilot": "coding",
    "agent-runner": "agentic",
    "offline-lab": "balanced",
}

SCENARIO_DESCRIPTIONS: dict[ScenarioProfile, str] = {
    "starter-chat": "small local chat setup for interactive use",
    "private-rag": "local retrieval and summarization over private docs",
    "coding-copilot": "developer assistant or local code helper",
    "agent-runner": "tool-heavy agent flows and orchestration",
    "offline-lab": "general experimentation on a private machine",
}

MODEL_CATALOG: list[ModelSpec] = [
    ModelSpec(slug="llama-3.2-3b-instruct", display_name="Llama 3.2 3B Instruct", family="llama", params_b=3.0, context_k=128, quality_score=67, strengths=["chat", "balanced"]),
    ModelSpec(slug="qwen2.5-7b-instruct", display_name="Qwen 2.5 7B Instruct", family="qwen", params_b=7.0, context_k=128, quality_score=80, strengths=["chat", "rag", "balanced"]),
    ModelSpec(slug="mistral-7b-instruct-v0.3", display_name="Mistral 7B Instruct v0.3", family="mistral", params_b=7.0, context_k=32, quality_score=78, strengths=["chat", "balanced"]),
    ModelSpec(slug="gemma-3-4b-it", display_name="Gemma 3 4B IT", family="gemma", params_b=4.0, context_k=32, quality_score=70, strengths=["chat", "balanced"]),
    ModelSpec(slug="llama-3.1-8b-instruct", display_name="Llama 3.1 8B Instruct", family="llama", params_b=8.0, context_k=128, quality_score=82, strengths=["chat", "balanced", "rag"]),
    ModelSpec(slug="qwen2.5-coder-7b-instruct", display_name="Qwen 2.5 Coder 7B Instruct", family="qwen", params_b=7.0, context_k=128, quality_score=84, strengths=["coding", "agentic"]),
    ModelSpec(slug="phi-4-mini-instruct", display_name="Phi-4 Mini Instruct", family="phi", params_b=3.8, context_k=128, quality_score=72, strengths=["coding", "chat"]),
    ModelSpec(slug="gemma-3-12b-it", display_name="Gemma 3 12B IT", family="gemma", params_b=12.0, context_k=128, quality_score=87, strengths=["rag", "agentic", "chat"]),
    ModelSpec(slug="qwen2.5-14b-instruct", display_name="Qwen 2.5 14B Instruct", family="qwen", params_b=14.0, context_k=128, quality_score=89, strengths=["coding", "agentic", "rag"]),
    ModelSpec(slug="phi-4-14b", display_name="Phi-4 14B", family="phi", params_b=14.0, context_k=16, quality_score=88, strengths=["coding", "agentic"]),
    ModelSpec(slug="deepseek-r1-distill-qwen-14b", display_name="DeepSeek R1 Distill Qwen 14B", family="deepseek", params_b=14.0, context_k=128, quality_score=90, strengths=["coding", "agentic"]),
    ModelSpec(slug="deepseek-r1-distill-qwen-32b", display_name="DeepSeek R1 Distill Qwen 32B", family="deepseek", params_b=32.0, context_k=128, quality_score=95, strengths=["coding", "agentic"]),
    ModelSpec(slug="qwen2.5-32b-instruct", display_name="Qwen 2.5 32B Instruct", family="qwen", params_b=32.0, context_k=128, quality_score=94, strengths=["agentic", "rag", "coding"]),
    ModelSpec(slug="llama-3.3-70b-instruct", display_name="Llama 3.3 70B Instruct", family="llama", params_b=70.0, context_k=128, quality_score=98, strengths=["agentic", "rag", "chat"]),
    ModelSpec(slug="codestral-22b", display_name="Codestral 22B", family="mistral", params_b=22.0, context_k=32, quality_score=92, strengths=["coding", "agentic"]),
    ModelSpec(slug="qwen2.5-coder-14b-instruct", display_name="Qwen 2.5 Coder 14B Instruct", family="qwen", params_b=14.0, context_k=128, quality_score=91, strengths=["coding", "agentic"]),
    ModelSpec(slug="ministral-8b-instruct", display_name="Ministral 8B Instruct", family="mistral", params_b=8.0, context_k=128, quality_score=83, strengths=["balanced", "chat", "rag"]),
]

RUNTIME_CATALOG: list[RuntimeSpec] = [
    RuntimeSpec(slug="ollama", display_name="Ollama", mode="cpu", strengths=["simple setup", "cross-platform", "good starter runtime"], memory_headroom_gb=2.5, desktop_friendly=True),
    RuntimeSpec(slug="llama-cpp", display_name="llama.cpp", mode="cpu", strengths=["fine-grained control", "lightweight runtime", "works on modest hardware"], memory_headroom_gb=1.5),
    RuntimeSpec(slug="lm-studio", display_name="LM Studio", mode="cpu", strengths=["desktop workflow", "operator-friendly UI", "quick iteration"], memory_headroom_gb=2.5, desktop_friendly=True),
    RuntimeSpec(slug="mlx", display_name="MLX", mode="unified", strengths=["best Apple Silicon path", "fast local iteration", "good unified-memory story"], apple_only=True, memory_headroom_gb=4.0),
    RuntimeSpec(slug="vllm", display_name="vLLM", mode="gpu", strengths=["high-throughput serving", "best for stronger NVIDIA setups", "API-first inference"], min_vram_gb=16.0, linux_only=True, memory_headroom_gb=2.0),
]
