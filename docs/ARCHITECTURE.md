# Architecture

## Overview

Inference Readiness Advisor is split into four layers:

1. `profiling`
   inspects the host machine and normalizes hardware data
2. `catalog`
   defines model families, quantization assumptions, and runtime capabilities
3. `advisor`
   computes readiness scores, fit margins, bottlenecks, and upgrade paths
4. `cli`
   renders operator-facing output and JSON exports

## Key design choices

### Strategy-first output

The tool does not stop at "model X fits."

It produces a recommendation plan:

- runtime
- model
- quantization
- estimated memory requirement
- expected latency band
- confidence
- bottlenecks

### Heuristic, not benchmark theater

This project intentionally uses explainable heuristics instead of fake precise benchmarking.

Estimated memory and speed are derived from:

- parameter count
- quantization multiplier
- runtime overhead
- CPU class
- GPU VRAM
- unified-memory availability

### Runtime-aware fit

A model can "fit" in multiple ways:

- CPU-first through `Ollama` or `llama.cpp`
- Apple unified-memory through `MLX`
- discrete GPU through `vLLM`
- desktop-friendly through `LM Studio`

The recommendation engine scores these paths differently instead of treating them as equivalent.
