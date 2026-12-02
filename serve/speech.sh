#!/bin/sh
# Local speech to text and voice (serve/speech.py) on http://127.0.0.1:8301, for STT_PROVIDER=local / TTS_PROVIDER=local.
#   sh serve/speech.sh mlx|cuda [--stt] [--tts [WEIGHTS]] [--port 8301]          ./up.sh runs this for you
# uv makes the Python environment on first run; the models are downloaded on first start into the Hugging Face cache:
# speech to text ~0.7 GB (Parakeet TDT 0.6B v3 int8 ONNX), voice ~2.5 GB (Qwen3-TTS 12Hz 0.6B CustomVoice, bf16).
# mlx: mlx-audio (Apple Silicon). cuda: qwen-tts with PyTorch 2.10 (CUDA 12.8 wheels, so drivers from the 12.x line on work).
set -eu
engine=$1; shift
case "$engine" in
  mlx) set -- --with mlx-audio==0.6.9 python "$(dirname "$0")/speech.py" --engine mlx "$@" ;;
  cuda) set -- --with qwen-tts==0.1.1 --with torch==2.10.0 --with torchaudio==2.10.0 \
          python "$(dirname "$0")/speech.py" --engine cuda "$@" ;;
  *) echo "usage: sh serve/speech.sh mlx|cuda [--stt] [--tts [WEIGHTS]]"; exit 1 ;;
esac
exec uv run --no-project --python 3.12 --with aiohttp --with numpy --with "onnx-asr[cpu,hub]==0.12.0" "$@"
