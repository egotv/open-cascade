#!/bin/sh
# Local speech to text and voice (serve/speech.py) on http://127.0.0.1:8301, for STT_PROVIDER=local / TTS_PROVIDER=local.
#   sh serve/speech.sh mlx|cuda|cpu [--stt [WEIGHTS]] [--stt-backend qwen3-asr|parakeet] [--tts [WEIGHTS]] [--voice mika] [--port 8301]
# uv makes the Python environment on first run; the models are downloaded on first start into the Hugging Face cache:
# speech to text: Qwen3-ASR 0.6B (Apache-2.0, 52+ languages), ~1.0 GB on a Mac (8-bit MLX), ~1.9 GB on NVIDIA (bf16);
# optional 1.7B (`--stt 1.7b`), ~2.5 GB on Mac / ~4.7 GB on NVIDIA; optional CPU-only fallback Parakeet TDT 0.6B v3 int8
# ONNX (`--stt parakeet`), ~0.7 GB. Clip voices: Breeze TTS 2 (~3.0 GB on a Mac 4-bit, ~7.7 GB on NVIDIA bf16; research
# and non-commercial only) or Fish Audio Drama 3 (`--tts drama3`, ~23.8 GB on a Mac 4-bit via mlx-audio, ~41.5 GB FP8/BF16
# or ~24.0 GB int4 on NVIDIA via serve/drama3.sh sglang-omni; FACL v1.0). Preset voices: ~2.5 GB (Qwen3-TTS 12Hz 0.6B
# CustomVoice, Apache-2.0).
# mlx: mlx-audio (Apple Silicon). cuda: PyTorch 2.9.1 (CUDA 12.8 wheels, so drivers from the 12.x line on work), qwen-tts,
# qwen-asr (installed alongside qwen-tts on the shared transformers 4.57.3 runtime), scipy (polyphase resampling), and
# Breeze TTS 2's own inference code (fetched once into ~/.cache). cpu: Parakeet ONNX CPU-only fallback.
set -eu
engine=$1; shift
dir=$(dirname "$0")
drama3_pid=""
speech_pid=""
case "$engine" in
  mlx) set -- --with mlx-audio==0.6.9 python "$dir/speech.py" --engine mlx "$@" ;;
  cuda)
    code=$HOME/.cache/open-cascade/breeze-tts-a43d19e7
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
    # Detect whether a valid CUDA Drama 3 model + clip voice was requested without an already-configured DRAMA3_URL
    drama3_model=""
    voice_arg=""
    prev=""
    for arg in "$@"; do
      val=""
      if [ "$prev" = "--tts" ]; then
        val="$arg"
      elif [ "$prev" = "--voice" ]; then
        voice_arg="$arg"
      else
        case "$arg" in
          --tts=*) val=${arg#--tts=} ;;
          --voice=*) voice_arg=${arg#--voice=} ;;
        esac
      fi
      if [ -n "$val" ]; then
        low=$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')
        case "$low" in
          drama3-4bit | drama3-8bit | drama3-bf16 | *mlx-community*drama* | *fish-audio-drama-3-*bit* | *fish-audio-drama-3-bf16*)
            ;; # MLX-only build: let speech.py fail fast with a clear error instead of spawning sglang-omni
          drama3 | drama-3 | fish-audio-drama-3 | drama3-int4 | *drama-3* | *drama3*)
            drama3_model="$val" ;;
        esac
      fi
      prev="$arg"
    done
    voice_l=$(printf '%s' "${voice_arg:-mika}" | tr '[:upper:]' '[:lower:]')
    if [ -n "$drama3_model" ] && [ -z "${DRAMA3_URL:-}" ] && [ -f "$dir/voices/${voice_l}.wav" ]; then
      drama3_port="${DRAMA3_PORT:-8302}"
      set -m
      sh "$dir/drama3.sh" "$drama3_model" "$drama3_port" &
      drama3_pid=$!
      set +m
      cleanup_drama3() {
        trap - EXIT INT TERM HUP
        [ -n "${speech_pid:-}" ] && { kill -TERM "$speech_pid" 2>/dev/null || true; }
        [ -n "${drama3_pid:-}" ] && { kill -TERM -- "-$drama3_pid" 2>/dev/null || kill -TERM "$drama3_pid" 2>/dev/null || true; }
        wait 2>/dev/null || true
      }
      trap cleanup_drama3 EXIT
      trap 'cleanup_drama3; exit 130' INT
      trap 'cleanup_drama3; exit 143' TERM HUP
      export DRAMA3_URL="http://127.0.0.1:$drama3_port"
      until curl -sf -m 5 "$DRAMA3_URL/health" >/dev/null 2>&1; do
        kill -0 "$drama3_pid" 2>/dev/null || { echo "drama3 server exited early" >&2; exit 1; }
        sleep 2
      done
    fi
    export PYTHONPATH=$code:$asr${PYTHONPATH:+:$PYTHONPATH}
    set -- --with qwen-tts==0.1.1 --with nagisa==0.2.11 --with torch==2.9.1 --with torchaudio==2.9.1 --with soundfile --with scipy --with huggingface-hub \
      python "$dir/speech.py" --engine cuda "$@" ;;
  cpu) set -- python "$dir/speech.py" --engine cpu "$@" ;;
  *) echo "usage: sh serve/speech.sh mlx|cuda|cpu [--stt [WEIGHTS]] [--tts [WEIGHTS]] [--voice mika]"; exit 1 ;;
esac
if [ -n "$drama3_pid" ]; then
  uv run --no-project --python 3.12 --with aiohttp --with numpy --with "onnx-asr[cpu,hub]==0.12.0" "$@" &
  speech_pid=$!
  wait "$speech_pid"
else
  exec uv run --no-project --python 3.12 --with aiohttp --with numpy --with "onnx-asr[cpu,hub]==0.12.0" "$@"
fi
