# Third-party software, models and services

This repo's own code is Apache-2.0 (`LICENSE`). It installs, downloads or calls the parts below. Each has its own licence or terms. You accept them when you install, download or use that part. Hosted services (speech to text, voices, LiveKit Cloud, a hosted model) need your own account and are under that provider's terms.

## Installed by this repo

| Component | Licence | Notes |
|---|---|---|
| livekit-agents, livekit-api, livekit (Python) | Apache-2.0 | |
| livekit-plugins-silero, -openai, -deepgram, -cartesia, -elevenlabs | Apache-2.0 (code) | The hosted services they call need your own account and terms |
| Silero VAD model | MIT, Copyright (c) 2020-present Silero Team | Ships inside the livekit-plugins-silero wheel, which carries no licence file for it: include Silero's MIT notice when you redistribute an image |
| livekit-local-inference (code) | Apache-2.0 | Runs the turn detector and VAD on your machine |
| LiveKit turn-detector model (`v1-mini`, inside livekit-local-inference) | LiveKit Model License | The package declares `Apache-2.0 AND LicenseRef-LiveKit-Model` and ships `MODEL_LICENSE`. Use it only with LiveKit Agents, never on its own or with another framework, and do not train other models on it or its outputs |
| livekit-server (docker image `livekit/livekit-server`) | Apache-2.0 | |
| livekit-client (JavaScript, loaded from a CDN by `web/index.html`) | Apache-2.0 | |
| python-dotenv | BSD-3-Clause | |

## Used to serve the model (you install these)

| Component | Licence | Notes |
|---|---|---|
| Gemma 4 (`google/gemma-4-31B-it`) | Apache-2.0 | The base model |
| The call LoRA adapter | To be stated when the weights are published | Not published yet |
| vLLM | Apache-2.0 | `serve/vllm.sh` |
| mlx-lm | MIT, Copyright (c) 2023 Apple Inc. | `serve/mlx/mlxserve.py` patches mlx_lm.server at run time |

## Local speech (downloaded on first start by `serve/speech.sh`)

| Component | Licence | Notes |
|---|---|---|
| NVIDIA Parakeet TDT 0.6B v3 (`nvidia/parakeet-tdt-0.6b-v3`) and its ONNX export (`istupakov/parakeet-tdt-0.6b-v3-onnx`) | CC-BY-4.0 | Speech to text. Commercial use allowed; give credit to NVIDIA when you redistribute it |
| onnx-asr | MIT | Runs Parakeet |
| ONNX Runtime | MIT | |
| Qwen3-TTS 12Hz CustomVoice 0.6B / 1.7B and the 12Hz speech tokenizer (`Qwen/...`, MLX ports `mlx-community/...`) | Apache-2.0 | The local voice |
| mlx-audio | MIT | Runs the voice on a Mac |
| qwen-tts | Apache-2.0 | Runs the voice on NVIDIA |
| PyTorch | BSD-3-Clause | NVIDIA only |

## Voices you might plug in (not part of this repo)

| Component | Licence | Notes |
|---|---|---|
| Breeze TTS 2 weights and their mlx ports | BreezeBlue Research and Non-Commercial License v1.1 | Not for commercial use. A commercial licence is only from BreezeBlue (https://breezeblue.ai, contact@breeze.blue) |
| Kokoro-82M | Apache-2.0 | |
