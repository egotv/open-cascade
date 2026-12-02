#!/bin/sh
# Local speech to text and voice (serve/speech.py) on http://127.0.0.1:8301, for STT_PROVIDER=local / TTS_PROVIDER=local.
#   sh serve/speech.sh mlx|cuda [--stt] [--tts [WEIGHTS]] [--voice mika] [--port 8301]          ./up.sh runs this for you
# uv makes the Python environment on first run; the models are downloaded on first start into the Hugging Face cache:
# speech to text ~0.7 GB (Parakeet TDT 0.6B v3 int8 ONNX); voice mika: Breeze TTS 2, ~3.0 GB on a Mac (4-bit MLX port),
# ~7.7 GB on NVIDIA (the maker's bf16 weights); a preset voice instead: ~2.5 GB (Qwen3-TTS 12Hz 0.6B CustomVoice, bf16).
# Breeze TTS 2 is for research and non-commercial use only (BreezeBlue Research and Non-Commercial License 1.1).
# mlx: mlx-audio (Apple Silicon). cuda: PyTorch 2.9.1 (CUDA 12.8 wheels, so drivers from the 12.x line on work), qwen-tts,
# and Breeze TTS 2's own inference code, which is not on PyPI: its source at one commit, fetched once into ~/.cache.
set -eu
engine=$1; shift
case "$engine" in
  mlx) set -- --with mlx-audio==0.6.9 python "$(dirname "$0")/speech.py" --engine mlx "$@" ;;
  cuda) code=$HOME/.cache/open-cascade/breeze-tts-a43d19e7
    [ -d "$code" ] || uv run --no-project --python 3.12 python -c 'import io, os, sys, tarfile, urllib.request
url = "https://github.com/breezeblue-ai/breeze-tts/archive/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21.tar.gz"
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())).extractall(sys.argv[1] + ".tmp", filter="data")
os.rename(sys.argv[1] + ".tmp/breeze-tts-a43d19e718b322e1cb3b2aa66f6d37d7945f4b21", sys.argv[1])' "$code"
    export PYTHONPATH=$code
    set -- --with qwen-tts==0.1.1 --with torch==2.9.1 --with torchaudio==2.9.1 --with soundfile --with huggingface-hub \
      python "$(dirname "$0")/speech.py" --engine cuda "$@" ;;
  *) echo "usage: sh serve/speech.sh mlx|cuda [--stt] [--tts [WEIGHTS]] [--voice mika]"; exit 1 ;;
esac
exec uv run --no-project --python 3.12 --with aiohttp --with numpy --with "onnx-asr[cpu,hub]==0.12.0" "$@"
