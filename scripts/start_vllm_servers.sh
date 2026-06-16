#!/usr/bin/env bash
# Example commands to start open-source models with vLLM.
# Requires: pip install vllm  (and a CUDA-capable GPU)
#
# Run each server in a separate terminal.

set -euo pipefail

# Vision model — image + thermal specialists (port 8000)
# Qwen2.5-VL supports multimodal image input via OpenAI-compatible API
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image": 8}' \
  --allowed-local-media-path /

# Text model — geospatial analyst + coordinator (port 8001)
# Run in a second terminal:
# vllm serve Qwen/Qwen2.5-7B-Instruct \
#   --host 0.0.0.0 \
#   --port 8001 \
#   --dtype auto \
#   --max-model-len 8192

# Alternative vision models:
# vllm serve llava-hf/llava-1.5-7b-hf --port 8000 --limit-mm-per-prompt '{"image": 8}'
# vllm serve OpenGVLab/InternVL2-8B --port 8000 --trust-remote-code

# Alternative text models:
# vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8001
# vllm serve mistralai/Mistral-7B-Instruct-v0.3 --port 8001
