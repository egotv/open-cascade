#!/bin/sh
# Optional Behaviour Model v3.5.1 pre-steer server (serve/bm_server.py) on http://127.0.0.1:8303.
#   sh serve/bm.sh
# Strict Apache-2.0: Policy v3.5.1 reuses open-cascade's local LLM endpoint (MODEL_BASE_URL / BM_LLM_URL),
# adding 0 GiB of duplicate LLM weights. Optional audio sensor abacusai/Smaug-Decisions (Apache-2.0) runs
# only when BM_SENSOR=smaug (or SMAUG_DIR is set without BM_SENSOR=off).
# - BM_SENSOR=off: runs with Python stdlib only (0 extra packages!).
# - BM_SENSOR=smaug: builds a cached relocatable venv under ~/.cache/open-cascade/bm-venv (override BM_VENV).
set -eu
dir=$(dirname "$0")

export BM_HOST="${BM_HOST:-127.0.0.1}"
export BM_PORT="${BM_PORT:-8303}"
export LLM_URL="${BM_LLM_URL:-${MODEL_BASE_URL:-http://127.0.0.1:8000/v1}}"
export LLM_MODEL="${BM_LLM_MODEL:-${MODEL_NAME:-call}}"
export LLM_KEY="${BM_LLM_KEY:-${MODEL_API_KEY:-}}"
if [ -z "${BM_KEY:-}" ] && [ -n "${BM_API_KEY:-}" ]; then
  export BM_KEY="$BM_API_KEY"
fi

sensor=$(printf '%s' "${BM_SENSOR:-off}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')
if [ "$sensor" = "off" ] || [ -z "$sensor" ]; then
  unset SMAUG_DIR || true
  exec uv run --no-project --python 3.12 python "$dir/bm_server.py"
fi

export SMAUG_DIR="${SMAUG_DIR:-abacusai/Smaug-Decisions}"
venv="${BM_VENV:-$HOME/.cache/open-cascade/bm-venv}"
if [ ! -x "$venv/bin/python" ]; then
  mkdir -p "$(dirname "$venv")"
  tmp="${venv}.tmp.$$"
  trap 'rm -rf "$tmp"' EXIT INT TERM HUP
  uv venv --relocatable --python 3.12 "$tmp"
  uv pip install --python "$tmp/bin/python" \
    "torch>=2.6" "torchvision" "torchaudio" "av" "transformers>=5.20.2" \
    "huggingface-hub>=0.30.0" "safetensors" "accelerate" "soundfile" \
    "pillow" "scipy" "librosa" "sentencepiece" "protobuf" "numpy"
  if [ ! -x "$venv/bin/python" ]; then
    rm -rf "$venv"
    mv "$tmp" "$venv"
  else
    rm -rf "$tmp"
  fi
  trap - EXIT INT TERM HUP
fi

exec "$venv/bin/python" "$dir/bm_server.py"
