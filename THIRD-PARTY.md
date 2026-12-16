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
| The call model `ego-ai/Gemma-4-31B-Persona-Voice` (Gemma 4 31B with our call fine-tune merged in), and its builds (MLX 4/6-bit, W4A16, GGUF) | Apache-2.0 | Like the base model. The default voice's licence does not apply to the model |
| vLLM | Apache-2.0 | `serve/vllm.sh` |
| mlx-lm | MIT, Copyright (c) 2023 Apple Inc. | `serve/mlx/mlxserve.py` patches mlx_lm.server at run time |
| llama.cpp (llama-server) | MIT | Only if you serve the GGUF build yourself |

## Local speech (downloaded on first start by `serve/speech.sh`)

| Component | Licence | Notes |
|---|---|---|
| NVIDIA Parakeet TDT 0.6B v3 (`nvidia/parakeet-tdt-0.6b-v3`) and its ONNX export (`istupakov/parakeet-tdt-0.6b-v3-onnx`) | CC-BY-4.0 | Speech to text. Commercial use allowed; give credit to NVIDIA when you redistribute it |
| onnx-asr | MIT | Runs Parakeet |
| ONNX Runtime | MIT | |
| Breeze TTS 2 weights (`BreezeBlue/Breeze-TTS-2`) and their MLX ports (`mlx-community/Breeze-TTS-2-mlx-4bit`, `-8bit`, `-mlx`) | BreezeBlue Research and Non-Commercial License 1.1 | The default local voice. Research and non-commercial use only, outputs included; a commercial licence is only from BreezeBlue (https://breezeblue.ai, contact@breeze.blue). "Breeze TTS 2 is licensed under the BreezeBlue Research and Non-Commercial License Agreement. Copyright (c) 2026 RESONIA, INC. All Rights Reserved." |
| Breeze TTS 2 inference code (`github.com/breezeblue-ai/breeze-tts`, commit a43d19e7) | Apache-2.0 | Runs the default voice on NVIDIA; fetched by `serve/speech.sh cuda`. Its audio tokenizer code is based on Qwen3-TTS (Apache-2.0) |
| `serve/voices/mika.wav` (and `mika.txt`, its words) | BreezeBlue Research and Non-Commercial License 1.1 (an output of Breeze TTS 2) | The default voice's reference clip, made with Breeze TTS 2 from a written description; no recording of a person |
| Qwen3-TTS 12Hz CustomVoice 0.6B / 1.7B and the 12Hz speech tokenizer (`Qwen/...`, MLX ports `mlx-community/...`) | Apache-2.0 | The preset local voices (`TTS_VOICE=aiden`, ...) |
| mlx-audio | MIT | Runs the voice (Breeze TTS 2 or a preset) on a Mac |
| qwen-tts | Apache-2.0 | Runs a preset voice on NVIDIA; Breeze TTS 2's code uses its audio tokenizer |
| PyTorch | BSD-3-Clause | NVIDIA only |

## Voices you might plug in (not part of this repo)

| Component | Licence | Notes |
|---|---|---|
| Kokoro-82M | Apache-2.0 | |

## Optional turn detector (off by default; only when `TURN_DETECTOR=fish-atd`)

| Component | Licence | Notes |
|---|---|---|
| Fish Audio Realtime1-Mini-ATD (`fishaudio/realtime1-mini-atd`) and external `atd_server` (`fishaudio/fish-realtime`, reached via `FISH_ATD_URL`) | Fish Audio Community License Agreement, Version 1.1 (FACL v1.1) | Opt-in only (`TURN_DETECTOR=fish-atd`, off by default). Free for research, non-commercial use, and commercial use below USD 500,000 annual revenue (including affiliates and client when deployed as a consultant/integrator); no Hosted Service and no training/distilling other models on its outputs; commercial use at or above the threshold requires a separate written licence from Fish Audio (https://fish.audio, business@fish.audio). Attribution notice: "These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.1. Copyright © 39 AI, INC. All Rights Reserved." Products or services using it must prominently display "Built with Fish Audio" and bind end users to Section IV(b) restrictions. Upstream notices in the model repo cover Qwen3.5 / Qwen3-Omni (Apache-2.0) and LibriSpeech (CC-BY-4.0). This repo does not bundle or download Fish weights or `fish-realtime` code; `kit/fish_atd.py` and `kit/atd_loop.py` are clean-room Apache-2.0 WebSocket protocol client glue. |
