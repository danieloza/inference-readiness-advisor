# Inference Readiness Report

- overall score: **89/100**
- readiness tier: **excellent**
- target: **coding**
- scenario: **coding-copilot**
- device class: **gpu-first inference box**

## Machine

- os: Linux
- architecture: x86_64
- cpu: Intel Core i9-14900K
- ram: 96.0 GB total / 78.0 GB available
- gpu: RTX 4090 (24.0 GB)

## Runtime detection

- Ollama: not-installed (no known executable found on PATH)
- llama.cpp: not-installed (no known executable found on PATH)
- LM Studio: not-installed (no known executable found on PATH)
- MLX: unsupported-on-this-os (requires Apple Silicon)
- vLLM: unsupported-on-this-os (recommended only on Linux)

## Recommendations

- vLLM + Qwen 2.5 14B Instruct @ Q4_K_M | score 89 | fit high | latency fast
- vLLM + Phi-4 14B @ Q4_K_M | score 89 | fit high | latency fast
- vLLM + DeepSeek R1 Distill Qwen 14B @ Q4_K_M | score 89 | fit high | latency fast
- vLLM + Qwen 2.5 Coder 14B Instruct @ Q4_K_M | score 89 | fit high | latency fast
- Ollama + Qwen 2.5 14B Instruct @ Q4_K_M | score 85 | fit high | latency slow

## Bottlenecks


## Upgrade advice

- This machine is already viable for local work. Next gains come from faster storage and cleaner runtime setup.

## Hosted recommendation

- Local inference is credible for coding on this machine; hosted inference is optional rather than mandatory.

## Next steps

- Start with vLLM and Qwen 2.5 14B Instruct at Q4_K_M for coding.
- Install vLLM first; it is currently unsupported-on-this-os.
- Install vLLM on a Linux NVIDIA box with CUDA-compatible drivers and `python -m pip install vllm`.
