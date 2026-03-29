# Case Study

## Problem

Local LLM experimentation often starts with the wrong question:

"Which model should I download?"

The more useful question is:

"What is this machine realistically ready for?"

That depends on:

- RAM vs VRAM profile
- CPU-only fallback quality
- runtime trade-offs
- target workload like coding, RAG, or agentic orchestration

## Solution

Inference Readiness Advisor builds a small but opinionated planning layer:

- profile machine hardware
- classify available runtime paths
- rank practical model plans
- explain why larger plans are unsafe or wasteful
- recommend upgrades when local inference is the wrong bet

## Portfolio signal

This project shows:

- Python package design
- hardware introspection
- scoring heuristics
- developer-product CLI design
- practical AI infrastructure thinking
