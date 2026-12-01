#!/bin/sh
# Serve the call model with vLLM (NVIDIA): Gemma 4 31B instruct + the call LoRA adapter, OpenAI-style at http://0.0.0.0:8000/v1.
#   sh serve/vllm.sh <adapter folder> [port]      then MODEL_BASE_URL=http://<host>:8000/v1 and MODEL_NAME=call in .env
# Needs: pip install vllm, two GPUs with 80 GB each (tensor parallel 2) as written. One GPU: --tensor-parallel-size 1
# and a shorter --max-model-len. Drop the two fp8 lines on GPUs without FP8. Add --api-key <key> if the port is public.
set -eu
exec vllm serve google/gemma-4-31B-it \
  --port "${2:-8000}" \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len 65536 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.80 \
  --max-num-seqs 64 \
  --seed 42 \
  --enable-prefix-caching \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --enable-lora --max-lora-rank 64 \
  --lora-modules call="$1"
