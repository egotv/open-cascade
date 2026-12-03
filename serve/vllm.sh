#!/bin/sh
# Serve the call model with vLLM 0.31.0 (NVIDIA), OpenAI-style at http://127.0.0.1:$PORT/v1, as model name `call`.
#   sh serve/vllm.sh <weights: Hugging Face id or folder> [port]      then MODEL_BASE_URL=http://<host>:8000/v1, MODEL_NAME=call
#   ADAPTER=<id or folder> sh serve/vllm.sh google/gemma-4-31B-it      base model + the LoRA adapter, served as `call`
# uv installs vLLM on first run; an id is downloaded on first start into the Hugging Face cache.
# One GPU by default (TP=2 for two). Weights already quantized (config.json has quantization_config, e.g. a 4-bit W4A16
# compressed-tensors build) load as they are; others are quantized to FP8 at load. vLLM's FP8 needs compute capability
# 7.5+; cards without FP8 compute (Ampere: A100, A40, A6000, RTX 30xx) run it as Marlin weight-only FP8. The KV cache is
# FP8 only on 8.9+ (Ada, Hopper, Blackwell): vLLM 0.31.0's Triton attention, which Gemma 4 uses there, refuses it below.
# --max-model-len 16384: the persona (up to 8000 characters, ~2,000 tokens) plus about 60 turns of short talk (estimate,
# not measured); a call that runs past it gets an error from vLLM. MAX_LEN sets it. One full-length call's KV cache:
# 13.8 GiB in bf16 (measured, A40), about half in FP8; vLLM will not start if GPU_MEM leaves less. A 48 GB Ampere card
# (A40, A6000) has 1.7 GiB left after the FP8 weights (30.6 GiB): MAX_LEN=2000. Our 2 x 80 GB production setting was TP=2 and 65536.
# GPU_MEM is the share of GPU memory vLLM takes (default 0.80); the rest is for the local voice (serve/speech.py: Breeze TTS 2 up to 8.25 GiB on an A40).
# It listens on this computer only; to serve other machines set HOST=0.0.0.0 and add --api-key <key>.
set -eu
weights="$1" port="${2:-8000}"
if [ -n "${ADAPTER:-}" ]; then
  set -- --enable-lora --max-lora-rank 64 --lora-modules call="$ADAPTER"
else
  set -- --served-model-name call
fi
# already quantized? (read from config.json; an id's is fetched into the Hugging Face cache, where vLLM looks for it too)
quantized=$(uv run --no-project --python 3.12 --with vllm==0.31.0 python -c 'import json, os, sys
w = sys.argv[1]
if not os.path.isdir(w):
    from huggingface_hub import hf_hub_download
    w = os.path.dirname(hf_hub_download(w, "config.json"))
print(int("quantization_config" in json.load(open(os.path.join(w, "config.json")))))' "$weights")
[ "$quantized" = 1 ] || set -- "$@" --quantization fp8
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
[ "$cap" -ge 89 ] && set -- "$@" --kv-cache-dtype fp8
exec uv run --no-project --python 3.12 --with vllm==0.31.0 vllm serve "$weights" \
  --host "${HOST:-127.0.0.1}" --port "$port" \
  --tensor-parallel-size "${TP:-1}" \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len "${MAX_LEN:-16384}" \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization "${GPU_MEM:-0.80}" \
  --max-num-seqs 64 \
  --seed 42 \
  --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  "$@"
