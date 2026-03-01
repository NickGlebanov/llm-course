#!/usr/bin/env bash

nohup bash -c \
"python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dtype auto \
  --api-key "1111" \
  --gpu-memory-utilization 0.5 \
  --max-model-len 4096 \
  --port 8000" \
  &