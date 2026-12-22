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
| Qwen3-ASR 0.6B / 1.7B (`Qwen/Qwen3-ASR-0.6B`, `Qwen/Qwen3-ASR-1.7B`) and their MLX ports (`mlx-community/Qwen3-ASR-0.6B-8bit`, `mlx-community/Qwen3-ASR-1.7B-8bit`) | Apache-2.0 | Default local speech to text (52+ languages and dialects with auto language detection) |
| qwen-asr | Apache-2.0 | Runs Qwen3-ASR on NVIDIA (`serve/speech.sh cuda`) |
| nagisa | MIT | Dependency imported by `qwen-asr` on NVIDIA |
| NVIDIA Parakeet TDT 0.6B v3 (`nvidia/parakeet-tdt-0.6b-v3`) and its ONNX export (`istupakov/parakeet-tdt-0.6b-v3-onnx`) | CC-BY-4.0 | Optional CPU-only speech to text fallback (`STT_MODEL=parakeet`). Commercial use allowed; give credit to NVIDIA when you redistribute it |
| onnx-asr | MIT | Runs the optional Parakeet CPU fallback |
| ONNX Runtime | MIT | |
| Breeze TTS 2 weights (`BreezeBlue/Breeze-TTS-2`) and their MLX ports (`mlx-community/Breeze-TTS-2-mlx-4bit`, `-8bit`, `-mlx`) | BreezeBlue Research and Non-Commercial License 1.1 | The default local voice. Research and non-commercial use only, outputs included; a commercial licence is only from BreezeBlue (https://breezeblue.ai, contact@breeze.blue). "Breeze TTS 2 is licensed under the BreezeBlue Research and Non-Commercial License Agreement. Copyright (c) 2026 RESONIA, INC. All Rights Reserved." |
| Breeze TTS 2 inference code (`github.com/breezeblue-ai/breeze-tts`, commit a43d19e7) | Apache-2.0 | Runs the default voice on NVIDIA; fetched by `serve/speech.sh cuda`. Its audio tokenizer code is based on Qwen3-TTS (Apache-2.0) |
| `serve/voices/mika.wav` (and `mika.txt`, its words) | BreezeBlue Research and Non-Commercial License 1.1 (an output of Breeze TTS 2) | The default voice's reference clip, made with Breeze TTS 2 from a written description; no recording of a person. Supplying your own consented voice clip (`TTS_VOICE=<name>` with `serve/voices/<name>.wav` and `<name>.txt`) clears BreezeBlue's notice when using Fish Audio Drama 3 |
| Fish Audio Drama 3 weights (`fishaudio/drama-3`, `fishaudio/drama-3-int4`) and MLX ports (`mlx-community/fish-audio-drama-3-4bit`, `-8bit`, `-bf16`) | Fish Audio Community License Agreement, Version 1.0 (`FACL v1.0`) | Built with Fish Audio. Optional local clip-cloning voice (auto-selected on large hardware). Royalty-free commercial use applies only while trailing 12-month aggregate gross revenue (Licensee and Affiliates) is under USD 500,000. Offering Drama 3 as a hosted TTS or voice-cloning API, SDK, or SaaS service is prohibited regardless of revenue (except generating speech for your own product's characters or AI companion replies). Requires prominent "Built with Fish Audio" attribution, prior consent before cloning or imitating any identifiable real person, and prohibits distilling or training competing speech/audio models on Drama 3 or its outputs |
| sglang-omni, sglang | Apache-2.0 | Runs Fish Audio Drama 3 on NVIDIA (`serve/drama3.sh`) |
| descript-audio-codec, descript-audiotools | MIT | Audio codec dependency for Fish Audio Drama 3 on NVIDIA (`serve/drama3.sh`) |
| Qwen3-TTS 12Hz CustomVoice 0.6B / 1.7B and the 12Hz speech tokenizer (`Qwen/...`, MLX ports `mlx-community/...`) | Apache-2.0 | The preset local voices (`TTS_VOICE=aiden`, ...) |
| Abacus.AI Smaug-Decisions (`abacusai/Smaug-Decisions`, pinned rev `659438c0ed99ef5736cd09f01efcd476d6baab30`) | Apache-2.0 | Optional Behaviour Model v3.5.1 vocal-cue sensor (`BM_ENABLED=1` with `BM_SENSOR=smaug` or `auto` on large hardware; OFF by default) |
| mlx-audio | MIT | Runs Qwen3-ASR and the local voice (Breeze TTS 2, Fish Audio Drama 3, or a preset) on a Mac |
| qwen-tts | Apache-2.0 | Runs a preset voice on NVIDIA; Breeze TTS 2's code uses its audio tokenizer |
| PyTorch | BSD-3-Clause | NVIDIA only |

## Voices you might plug in (not part of this repo)

| Component | Licence | Notes |
|---|---|---|
| Kokoro-82M | Apache-2.0 | |
