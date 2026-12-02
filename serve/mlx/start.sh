#!/bin/sh
# Serve the call model on a Mac (Apple Silicon) at http://127.0.0.1:$PORT/v1, OpenAI-style.
#   sh serve/mlx/start.sh <weights: Hugging Face id or folder> [port]
#   then in .env: MODEL_BASE_URL=http://127.0.0.1:8201/v1 and MODEL_NAME=default_model (mlx_lm.server's name for --model,
#   an id or a folder alike). An id is downloaded on first start into the Hugging Face cache.
# uv makes the Python environment with mlx-lm 0.32.2 on first run (mlxserve.py is pinned to it).
# mlxserve.py is mlx_lm.server with the call prompt kept in cache between turns (see its header); stock mlx_lm.server works
# too but re-reads the whole prompt every turn, because a note follows the caller's line. Old prompts are kept up to 2 GB
# and MLX's free-buffer cache is capped at 2 GB (in mlxserve.py); without both the server's memory keeps growing.
set -eu
exec uv run --no-project --python 3.12 --with mlx-lm==0.32.2 python "$(dirname "$0")/mlxserve.py" --model "$1" \
  --host 127.0.0.1 --port "${2:-8201}" \
  --chat-template-args '{"enable_thinking":false}' --prompt-cache-size 16 --prompt-cache-bytes 2GB
