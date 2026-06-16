# Start vision vLLM server (port 8000)
vllm serve Qwen/Qwen2.5-VL-7B-Instruct `
  --host 0.0.0.0 `
  --port 8000 `
  --dtype auto `
  --max-model-len 8192 `
  --limit-mm-per-prompt '{\"image\": 8}' `
  --allowed-local-media-path /

# Start text vLLM server in a second terminal (port 8001):
# vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8001 --dtype auto --max-model-len 8192
