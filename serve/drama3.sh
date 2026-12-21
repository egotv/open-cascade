#!/bin/sh
# Serve Fish Audio Drama 3 on NVIDIA via sglang-omni at http://127.0.0.1:$PORT (default 8302).
#   sh serve/drama3.sh [model: drama3|drama3-int4|<HF id or folder>] [port]
# serve/speech.py proxies /v1/audio/speech here and resamples 44.1 kHz PCM to 24 kHz mono PCM.
# On first run, uv builds a cached relocatable venv under ~/.cache/open-cascade/drama3-venv (override with DRAMA3_VENV)
# with sglang-omni, sglang, and descript-audiotools / descript-audio-codec installed with --no-deps for
# protobuf compatibility with sglang 1.0+.
# Fish Audio Drama 3 is licensed under FACL v1.0 (royalty-free commercial use under USD 500,000 annual revenue;
# "Built with Fish Audio" attribution; prior consent for real voices; hosted TTS/cloning API/SaaS ban except
# your own product's characters/companion replies; anti-distillation). See THIRD-PARTY.md.
set -eu
model_arg="${1:-drama3}"
port="${2:-8302}"
low=$(printf '%s' "$model_arg" | tr '[:upper:]' '[:lower:]')
case "$low" in
  "" | drama3 | drama-3 | fish-audio-drama-3) model="fishaudio/drama-3" ;;
  drama3-int4) model="fishaudio/drama-3-int4" ;;
  *) model="$model_arg" ;;
esac

venv="${DRAMA3_VENV:-$HOME/.cache/open-cascade/drama3-venv}"
if [ ! -x "$venv/bin/sgl-omni" ] || [ ! -x "$venv/bin/python" ]; then
  mkdir -p "$(dirname "$venv")"
  tmp="${venv}.tmp.$$"
  trap 'rm -rf "$tmp"' EXIT INT TERM HUP
  uv venv --relocatable --python 3.12 "$tmp"
  uv pip install --python "$tmp/bin/python" "sglang-omni==0.3.0" "sglang==1.0.0" "soundfile" "scipy"
  # descript-audiotools pins protobuf<3.20 while sglang 1.0 requires protobuf>=6.33.5; install codec deps cleanly with --no-deps
  uv pip install --python "$tmp/bin/python" --no-deps "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0"
  uv pip install --python "$tmp/bin/python" "argbind" "audioread" "einops" "flatten-dict" "julius" "markdown2" "matplotlib" "pystoi" "randomname" "rich" "tensorboard"
  # Only install torchaudio if not already provided by sglang, and pin with --no-deps so torch CUDA ABI is never altered
  if ! "$tmp/bin/python" -c 'import torchaudio' >/dev/null 2>&1; then
    torch_ver=$("$tmp/bin/python" -c 'import torch; print(torch.__version__.split("+")[0])')
    uv pip install --python "$tmp/bin/python" --no-deps "torchaudio==$torch_ver" || \
      uv pip install --python "$tmp/bin/python" --no-deps "torchaudio"
  fi
  if [ ! -x "$venv/bin/sgl-omni" ]; then
    rm -rf "$venv"
    mv "$tmp" "$venv"
  else
    rm -rf "$tmp"
  fi
  trap - EXIT INT TERM HUP
fi

set -- --model-path "$model" --host "${HOST:-127.0.0.1}" --port "$port"
if [ -n "${DRAMA3_MEM_FRACTION:-}" ]; then
  set -- "$@" --tts_engine.gpu_memory_fraction "$DRAMA3_MEM_FRACTION"
fi
# Optional extra flags (word-split intentionally when provided, e.g. DRAMA3_EXTRA_ARGS="--config ...")
if [ -n "${DRAMA3_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2086
  set -- "$@" $DRAMA3_EXTRA_ARGS
fi
exec "$venv/bin/python" "$venv/bin/sgl-omni" serve "$@"
