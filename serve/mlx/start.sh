#!/bin/sh
# Serve the call model on a Mac (Apple Silicon) at http://127.0.0.1:$PORT/v1, OpenAI-style.
#   sh serve/mlx/start.sh <model folder> [port]      then MODEL_BASE_URL=http://127.0.0.1:8201/v1 in .env
# Needs: python3 -m venv venv && venv/bin/pip install mlx-lm==0.32.2   (the patch in mlxserve.py is pinned to it)
# mlxserve.py is mlx_lm.server with the call prompt kept in cache between turns (see its header); stock mlx_lm.server works
# too but re-reads the whole prompt every turn, because a note follows the caller's line. Old prompts are kept up to 2 GB
# and MLX's free-buffer cache is capped at 2 GB (in mlxserve.py); without both the server's memory keeps growing.
set -eu
cd "$(dirname "$0")"
exec ../../venv/bin/python mlxserve.py --model "$1" --host 127.0.0.1 --port "${2:-8201}" \
  --chat-template-args '{"enable_thinking":false}' --prompt-cache-size 16 --prompt-cache-bytes 2GB
