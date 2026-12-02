#!/bin/sh
# Serve the call model with vLLM 0.31.0 (NVIDIA), OpenAI-style at http://127.0.0.1:$PORT/v1, as model name `call`.
#   sh serve/vllm.sh <weights: Hugging Face id or folder> [port]      then MODEL_BASE_URL=http://<host>:8000/v1, MODEL_NAME=call
#   ADAPTER=<id or folder> sh serve/vllm.sh google/gemma-4-31B-it      base model + the LoRA adapter, served as `call`
# uv installs vLLM on first run; an id is downloaded on first start into the Hugging Face cache.
# Needs two GPUs with 80 GB each (tensor parallel 2) as written. One GPU: --tensor-parallel-size 1
# and a shorter --max-model-len. Drop the two fp8 lines on GPUs without FP8. It listens on this computer only; to serve other machines set HOST=0.0.0.0 and add --api-key <key>.
set -eu
weights="$1" port="${2:-8000}"
if [ -n "${ADAPTER:-}" ]; then
  set -- --enable-lora --max-lora-rank 64 --lora-modules call="$ADAPTER"
else
  set -- --served-model-name call
fi
exec uv run --no-project --python 3.12 --with vllm==0.31.0 vllm serve "$weights" \
  --host "${HOST:-127.0.0.1}" --port "$port" \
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
  "$@"
