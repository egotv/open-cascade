#!/bin/sh
# Local speech to text and voice (serve/speech.py) on http://127.0.0.1:8301, for STT_PROVIDER=local / TTS_PROVIDER=local.
#   sh serve/speech.sh mlx|cuda|cpu [--stt [WEIGHTS]] [--stt-backend qwen3-asr|parakeet] [--tts [WEIGHTS]] [--voice mika] [--port 8301]
# uv makes the Python environment on first run; the models are downloaded on first start into the Hugging Face cache:
# speech to text: Qwen3-ASR 0.6B (Apache-2.0, 52+ languages), ~1.0 GB on a Mac (8-bit MLX), ~1.9 GB on NVIDIA (bf16);
# optional 1.7B (`--stt 1.7b`), ~2.5 GB on Mac / ~4.7 GB on NVIDIA; optional CPU-only fallback Parakeet TDT 0.6B v3 int8
# ONNX (`--stt parakeet`), ~0.7 GB. Voice mika: Breeze TTS 2, ~3.0 GB on a Mac (4-bit MLX port), ~7.7 GB on NVIDIA
# (the maker's bf16 weights); a preset voice instead: ~2.5 GB (Qwen3-TTS 12Hz 0.6B CustomVoice, bf16).
# Breeze TTS 2 is for research and non-commercial use only (BreezeBlue Research and Non-Commercial License 1.1).
# mlx: mlx-audio (Apple Silicon). cuda: PyTorch 2.9.1 (CUDA 12.8 wheels, so drivers from the 12.x line on work), qwen-tts,
# qwen-asr (installed alongside qwen-tts on the shared transformers 4.57.3 runtime), and Breeze TTS 2's own inference
# code, which is not on PyPI: its source at one commit, fetched once into ~/.cache. cpu: Parakeet ONNX CPU-only fallback.
set -eu
engine=$1; shift
case "$engine" in
  mlx) set -- --with mlx-audio==0.6.9 python "$(dirname "$0")/speech.py" --engine mlx "$@" ;;
  cuda) code=$HOME/.cache/open-cascade/breeze-tts-a43d19e7
    [ -d "$code" ] || uv run --no-project --python 3.12 python -c 'import io, os, sys, tarfile, urllib.request
url = "https://github.com/breezeblue-ai/breeze-tts/archive/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21.tar.gz"
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())).extractall(sys.argv[1] + ".tmp", filter="data")
os.rename(sys.argv[1] + ".tmp/breeze-tts-a43d19e718b322e1cb3b2aa66f6d37d7945f4b21", sys.argv[1])' "$code"
    asr=$HOME/.cache/open-cascade/qwen-asr-0.0.6
    if [ ! -d "$asr/qwen_asr" ]; then
      mkdir -p "$(dirname "$asr")"
      tmp=$(mktemp -d "${asr}.tmp.XXXXXX")
      trap 'rm -rf "$tmp"' EXIT INT TERM HUP
      uv pip install --python 3.12 --target "$tmp" --no-deps qwen-asr==0.0.6
      uv run --no-project --python 3.12 python -c 'import os, sys
try:
    os.rename(sys.argv[1], sys.argv[2])
except OSError:
    if not os.path.isdir(os.path.join(sys.argv[2], "qwen_asr")):
        raise' "$tmp" "$asr"
      rm -rf "$tmp"
      trap - EXIT INT TERM HUP
    fi
    export PYTHONPATH=$code:$asr${PYTHONPATH:+:$PYTHONPATH}
    set -- --with qwen-tts==0.1.1 --with nagisa==0.2.11 --with torch==2.9.1 --with torchaudio==2.9.1 --with soundfile --with huggingface-hub \
      python "$(dirname "$0")/speech.py" --engine cuda "$@" ;;
  cpu) set -- python "$(dirname "$0")/speech.py" --engine cpu "$@" ;;
  *) echo "usage: sh serve/speech.sh mlx|cuda|cpu [--stt [WEIGHTS]] [--tts [WEIGHTS]] [--voice mika]"; exit 1 ;;
esac
exec uv run --no-project --python 3.12 --with aiohttp --with numpy --with "onnx-asr[cpu,hub]==0.12.0" "$@"
