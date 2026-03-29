# Inference Readiness Advisor

> Hardware-aware CLI for planning local LLM inference: model fit, quantization, runtime selection, readiness scoring, and upgrade advice.

## Why this exists

Most local LLM tools answer only one question: "what can I run?"

This project answers the harder product question:

- is this machine actually ready for practical local inference
- which runtime fits this hardware best
- which model and quantization should I start with
- what bottleneck will break the experience first
- when should I stop fighting the hardware and use hosted inference instead

Inference Readiness Advisor treats local inference as a systems-planning problem, not just a model lookup.

## What it includes

- hardware profiling for CPU, RAM, OS, architecture, and detected GPUs
- strategy planning across `Ollama`, `llama.cpp`, `MLX`, `LM Studio`, and `vLLM`
- runtime detection from the local machine so the report knows what is already installed
- target-aware recommendations for `balanced`, `chat`, `coding`, `rag`, and `agentic` workloads
- scenario presets for `starter-chat`, `private-rag`, `coding-copilot`, `agent-runner`, and `offline-lab`
- quantization-aware memory estimates and fit checks
- readiness scoring with bottlenecks and upgrade advice
- JSON and Markdown export for machine reports
- polished terminal output with Rich tables and panels

## Quickstart

```bash
python -m pip install -e .[dev]
ira analyze --target coding
ira analyze --profile gaming-rig --target agentic
ira analyze --profile apple-pro --scenario agent-runner
ira compare --left budget-laptop --right workstation-4090 --scenario coding-copilot
ira doctor --profile budget-laptop --scenario coding-copilot
ira explain --profile apple-pro --scenario agent-runner --model "Qwen 2.5 14B Instruct"
ira scenarios
ira export --profile workstation-4090 --scenario coding-copilot --format markdown --output report.md
```

## Commands

- `ira analyze`
- `ira profiles`
- `ira compare`
- `ira scenarios`
- `ira export`
- `ira catalog`
- `ira doctor`
- `ira explain`

## Built-in showcase profiles

- `budget-laptop`
- `gaming-rig`
- `apple-pro`
- `workstation-4090`

These make the repo easier to demo, compare, and screenshot even when the current host machine is weak.

## Proof assets

- [`output/demo/budget-laptop-coding.txt`](output/demo/budget-laptop-coding.txt)
- [`output/demo/apple-pro-agent-runner.txt`](output/demo/apple-pro-agent-runner.txt)
- [`output/demo/doctor-budget-laptop.txt`](output/demo/doctor-budget-laptop.txt)
- [`output/demo/compare-budget-vs-4090.txt`](output/demo/compare-budget-vs-4090.txt)
- [`output/demo/workstation-4090-report.md`](output/demo/workstation-4090-report.md)

## Design angle

This is not a clone of "which model fits my laptop."

The core idea is different:

- `llmfit` style tools center on model fit ranking
- `Inference Readiness Advisor` centers on deployment strategy and operational readiness

The output is meant to help you decide:

- local vs hosted
- CPU vs GPU vs unified-memory path
- starter runtime choice
- practical first model for your workload
- whether your recommended runtime is already installed
- what to do next instead of only reading a score

## Project structure

- [`src/inference_readiness_advisor/profiling.py`](src/inference_readiness_advisor/profiling.py)
- [`src/inference_readiness_advisor/catalog.py`](src/inference_readiness_advisor/catalog.py)
- [`src/inference_readiness_advisor/advisor.py`](src/inference_readiness_advisor/advisor.py)
- [`src/inference_readiness_advisor/cli.py`](src/inference_readiness_advisor/cli.py)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md)

## What this proves

- local inference planning can be packaged as a product-quality developer tool
- hardware scoring is more useful when paired with runtime strategy and bottleneck analysis
- a portfolio project can feel operational and practical without copying an existing repo 1:1
