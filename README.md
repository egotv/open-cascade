# open-cascade

**Open-source humanlike speech-to-speech, fully local alternative to GPT-Live (beat it 17 to 9 in blind calls)**

LiveKit for the room, Qwen3-ASR (Apache-2.0, 52+ languages) for speech to text, our [Gemma 4 31B fine-tune](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF) for replies, and local voice cloning via Breeze TTS 2 or Fish Audio Drama 3 (auto-selected on large hardware, or opt-in via `TTS_MODEL=drama3`). Every part runs fully local on your own Mac or GPU, or swaps in `.env` for `TTS_PROVIDER=cartesia`, Deepgram STT, LiveKit Cloud, or any `/v1/chat/completions` model.

In blind human phone calls against OpenAI GPT-Live, 31 paid callers picked `open-cascade + Cartesia voice` nearly 2 to 1 overall and rated it **4.00 out of 5** on sounding like a real person.

[![Try it in your browser](https://img.shields.io/badge/-Try%20it%20in%20your%20browser-10B981?style=for-the-badge)](https://oc.egoai.com/) [![Model on Hugging Face](https://img.shields.io/badge/-Model%20on%20Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF) [![Download GGUF](https://img.shields.io/badge/-Download%20GGUF-475569?style=for-the-badge)](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF) [![Licence Apache-2.0](https://img.shields.io/badge/-Apache--2.0-334155?style=for-the-badge)](LICENSE) [![Join Discord](https://img.shields.io/badge/-Join%20Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/MTSG8Cw72)

Calls on the try page are recorded and kept by Ego (audio, words and timing). [Connect your own client](https://oc.egoai.com/#connect).

[![One real 82-second call (watch)](docs/call.jpg)](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice/blob/main/video/one-call.mp4)

One real call with our hosted build, in one of our character voices.

## Results

**Overall preference: callers picked open-cascade nearly 2 to 1 over GPT-Live (17 vs 9).**

| Blind human calls | open-cascade (hosted) | GPT-Live | About the same |
|---|---:|---:|---:|
| **31 callers** | **17** | 9 | 5 |

**Ratings out of 5: open-cascade beat GPT-Live on sounding like a real person (4.00 vs 3.68) and on voice (3.84 vs 3.58).**

| Score (1-5, 31 callers) | open-cascade (hosted) | GPT-Live |
|---|---:|---:|
| **Sounds like a real person** | **4.00** | 3.68 |
| **Voice** | **3.84** | 3.58 |
| **Replies** | 3.77 | **3.90** |

Each caller scored each call from 1 (worst) to 5 (best); the table shows the average over the 31 callers. **Sounds like a real person:** how much the AI on the call came across as a real person. **Voice:** how good the voice itself sounded. **Replies:** how good the AI's answers were, meaning what it said.

31 paid callers on Prolific, two blind calls of up to 5 minutes each, random order, same character prompt. `open-cascade + Cartesia voice` (Deepgram STT + Cartesia voice "Cathy" on `sonic-3.6`) vs OpenAI GPT-Live (`gpt-live-1`, voice "gleam").

**Why callers picked open-cascade:**
- **The voice sounded like a real person (8):** "Her voice actually sounded like a real person"; "its tempo when speaking was always on point".
- **The conversation felt natural (6):** "the flow of the convo and just the overall sound"; "it really felt like talking to someone that I know".
- **The laugh (3):** "The laughter and all just really would've sold me".

> "I was eerily scary how lifelike and human the AI sounded and behaved. I am completely blownn out of my mind."

The voice is what people hear. With a Cartesia voice, real callers picked our open stack nearly 2 to 1 over GPT-Live (17 to 9). `open-cascade` switches to Cartesia with one line in `.env` (`TTS_PROVIDER=cartesia`).

**Fine-tune, speed, and footprint: 72% AI judge win rate over GPT-Live at matching reply speed.**

| Metric | Value |
|---|---|
| AI judge: fine-tune vs GPT-Live | **72%** (77 replies, 10 calls; **82%** vs 32% passing as a real turn) |
| AI judge: fine-tune vs base Gemma 4 31B | **68%** (193 replies, 21 scripted calls) |
| Median reply time (A100) | 1.83 s |
| Median reply time (Mac Studio local) | 2.02 s |
| Median reply time (GPT-Live) | 1.79 s |
| Mac Studio peak (fully local) | 29.72 GB (48 GB+ Mac) |
| GGUF Q4_K_M | 18.7 GB (fits 24 GB GPU) |

The default Breeze TTS 2 voice is research and non-commercial. `TTS_VOICE=aiden` selects a local Apache-2.0 voice, or swap with `TTS_PROVIDER`.

```
browser (mic, speaker)
   |  WebRTC
room server (LiveKit: local or LiveKit Cloud)
   |
agent.py:  VAD -> turn detector -> speech to text -> the model (/v1/chat/completions) -> text to speech
                                                         ^ your prompt from the page + per-turn call notes (kit/)
```

[Quick start: one command](#quick-start-one-command)

## Quick start: one command

```sh
git clone https://github.com/egotv/open-cascade && cd open-cascade && ./up.sh
```

Then open http://127.0.0.1:8080, paste a prompt and press Call. Headphones help. An AI coding agent setting this up for you: point it at [AGENTS.md](AGENTS.md).

On first run `./up.sh` makes `.env` from `.env.example`, shows the licence notice for the parts this setup downloads or runs, once each (accept; use the Apache-2.0 voice `aiden` instead of Breeze TTS 2; or quit; the accepted parts are kept in `.env` as `ACCEPT_LICENCES`; a part you add later, such as the Breeze voice again, is asked for on its own), installs `uv` and `livekit-server` with their makers' installers if they are missing (`NO_INSTALL=1` prints the command and stops instead), picks the model build for this computer when `MODEL_WEIGHTS` is blank and says why, and checks memory and disk before any download. Then it starts and waits for each part:

1. the model server (Mac: `serve/mlx/start.sh`; NVIDIA: `serve/vllm.sh`). The first start downloads the weights and takes minutes; it prints progress every 10 s.
2. the local speech server (`serve/speech.sh`, port 8301): speech to text and the voice. The first start downloads about 4 GB on a Mac (about 9.6 GB on NVIDIA).
3. `livekit-server --dev`, the agent and the page.

Running it again skips what is done and asks nothing it asked before. In a script: `ACCEPT_LICENCES=1 ./up.sh`, once you have read the notice.

| this computer | what `./up.sh` does |
|---|---|
| Apple Silicon Mac, 96 GB+ | everything local, 6-bit model + Fish Audio Drama 3 4-bit (`TTS_MODEL=breeze` pins Breeze TTS 2) |
| Apple Silicon Mac, 64 GB | everything local, 6-bit model + Breeze TTS 2 4-bit |
| Apple Silicon Mac, 48 GB | everything local, 4-bit model + Breeze TTS 2 4-bit |
| Apple Silicon Mac, 36 GB | 4-bit model local; it asks for hosted speech in `.env` |
| Linux, NVIDIA 141 GB (H200) or 2x 80 GB (`TP=1`) | everything local, merged weights (FP8 at load) + Fish Audio Drama 3 (`TTS_MODEL=breeze` pins Breeze TTS 2) |
| Linux, NVIDIA 80 GB | everything local, merged weights (FP8 at load) + Breeze TTS 2 |
| Linux, NVIDIA 48 GB | merged weights (FP8, `MAX_LEN=2000`); with local voice, set `STT_MODEL=parakeet` (CPU) or hosted STT |
| Linux, NVIDIA 24 GB | 4-bit W4A16 model local; it asks for hosted speech |
| smaller, an Intel Mac, Linux without NVIDIA | it says how to point `MODEL_BASE_URL` at a hosted model and pick hosted speech; the room server, agent and page still run here |
| Windows | in WSL2 (Ubuntu), the same command |

Each writes to `logs/<name>.log`. Ctrl-C stops everything it started. If one of them stops, it stops the rest.
With `MODEL_BASE_URL` set to your own endpoint, it starts no model server. With hosted speech providers, it starts no speech server. With `LIVEKIT_URL` not local (LiveKit Cloud), it starts no room server.

By hand, in five terminals: `sh serve/mlx/start.sh <MODEL_WEIGHTS>` (or `sh serve/vllm.sh <MODEL_WEIGHTS>`), `sh serve/speech.sh mlx --stt --tts` (or `cuda`), `livekit-server --dev`, `uv run agent.py dev`, `uv run web/server.py`, with `MODEL_BASE_URL` and `MODEL_NAME` set as in "Getting a model endpoint".

The web server prints an `InsecureKeyLengthWarning` for each token: that is the short dev secret `secret`, and it is fine on your own computer. The voice detector and the turn detector ship inside the installed packages.

## Linux with an NVIDIA card

The same one command, `./up.sh`. You need the NVIDIA driver (`nvidia-smi` works); `./up.sh` installs uv and `livekit-server` if missing. Nothing else is installed by hand: `serve/vllm.sh` and `serve/speech.sh` make their own Python environments with uv (vLLM 0.31.0; PyTorch 2.9.1 with CUDA 12.8 wheels for the voice).

On one GPU the model and local speech share the card: vLLM takes `GPU_MEM` of it (default 0.80; set it in `.env`, as `TP`), and local speech takes the rest: Breeze TTS 2 took up to 8.25 GiB on an A40 and Qwen3-ASR 0.6B adds about 1.9 GB of weights plus activations (`1.7b` adds ~4.7 GB of weights; set `STT_MODEL=parakeet` to keep speech to text on the CPU instead). `MAX_LEN` (default 16384) is the longest call in tokens; the FP8 weights take 30.6 GiB, and what is left after local speech holds the calls. On an 80 GB card, FP8 + Breeze TTS 2 + Qwen3-ASR 0.6B fit together (1.7B is tighter; lower `GPU_MEM` if needed). On a 48 GB card, FP8 + Breeze TTS 2 already peaked at 44.3 GiB with CPU Parakeet, so `./up.sh` refuses local GPU Qwen3-ASR alongside FP8 + local voice before downloading and asks for `STT_MODEL=parakeet` or hosted speech.

| GPU memory | build | `.env` | measured |
|---|---|---|---|
| 141 GB (H200) | merged weights (FP8 + FP8 KV) + Fish Audio Drama 3 (`fishaudio/drama-3`) + Qwen3-ASR 0.6B | auto-configured (`GPU_MEM=0.42`, `DRAMA3_MEM_FRACTION=0.40`, `TTS_MODEL=drama3`) | H200 141 GB (`1x` GPU): whole-stack 4-turn live call, 4/4 turns + hello answered, reply gap median 1.53-1.55 s, Drama 3 direct first audio 48.0-49.3 ms median (RTF 0.117), GPU peak 130.3-130.6 GiB (`133,467-133,691 MiB`) |
| 80 GB (A100, H100) | merged weights, FP8 at load | as the example (Qwen3-ASR 0.6B fits on GPU alongside FP8 + Breeze; `STT_MODEL=1.7b` is tighter — lower `GPU_MEM` if needed) | A100 SXM 80 GB: a 13-minute call, 82 of 82 caller lines answered, reply gap median 1.83 s (max 2.96 s), first audio from the voice 0.21 s, GPU peak 71.2 GiB (measured with CPU Parakeet; leaves ~8 GiB headroom for Qwen3-ASR 0.6B); room for 35,148 tokens of calls (2.1 full-length calls) |
| 48 GB (A40, A6000, L40S) | merged weights, FP8 at load | `MAX_LEN=2000`, plus `STT_MODEL=parakeet` (CPU fallback) or hosted STT when using local voice (or hosted TTS to keep Qwen3-ASR on GPU) | A40 48 GB (with CPU Parakeet + Breeze TTS 2): a 3-minute call, 15 of 15 answered, reply gap median 2.17 s (max 4.21 s), first audio 0.20-0.27 s, GPU peak 44.3 GiB (no GPU headroom left for Qwen3-ASR 0.6B/1.7B alongside local TTS; ~1.7 GiB left for ~2,000 tokens). An L40S (FP8 cache) holds about twice as much context, not measured |
| 24 GB (RTX 4090, 3090, A10) | 4-bit W4A16 (`ego-ai/Gemma-4-31B-Persona-Voice-W4A16`) with hosted speech, or GGUF Q4_K_M in llama.cpp | `GPU_MEM=0.95`, `TTS_PROVIDER` and `STT_PROVIDER` hosted (or `STT_MODEL=parakeet` CPU fallback with hosted TTS) | the model alone (RTX PRO 6000 held to 22.9 GiB): weights 17.4 GiB, 12,966 tokens of context with one call at a time (`--max-num-seqs 1`); a whole call on a 24 GB card not measured |

First start on those pods: the model ready in 90-283 s (it compiles once), the speech server in 50-161 s (it downloads 8 GB the first time).

FP8 needs compute capability 7.5 or newer. Cards without FP8 compute (Ampere: A100, A40, A6000) run FP8 weights as Marlin weight-only kernels. The FP8 KV cache is used only on 8.9 and newer (Ada, Hopper, Blackwell). Weights that are already quantized (`quantization_config` in their `config.json`) load as they are. `serve/vllm.sh` decides all three by itself. Two GPUs: `TP=2`.

## Quick start with docker

1. `cp .env.example .env`
2. Linux with an NVIDIA card and the NVIDIA container toolkit: set `MODEL_WEIGHTS` in `.env`, then `docker compose --profile nvidia up`. This adds three GPU services: `model` (vLLM 0.31.0 on one GPU, image `vllm/vllm-openai:v0.31.0`), `speech` (the local speech server on port `8301`), and `drama3` (optional `sglang-omni` Fish Audio Drama 3 backend on port `8302`; exits immediately when `TTS_MODEL` does not select Drama 3). Weights already quantized (a 4-bit build): also `VLLM_EXTRA_ARGS=` in `.env`.
3. Anywhere else (a Mac: MLX does not run in a container): run the model and the speech server on the computer itself (`sh serve/mlx/start.sh <MODEL_WEIGHTS>` and `HOST=0.0.0.0 sh serve/speech.sh mlx --stt --tts`), set in `.env` `MODEL_BASE_URL=http://host.docker.internal:8201/v1`, `MODEL_NAME=default_model`, `STT_BASE_URL=http://host.docker.internal:8301/v1`, `TTS_BASE_URL=http://host.docker.internal:8301`, then `docker compose up`. Or pick hosted providers in `.env`.
4. Open http://localhost:8080, paste a prompt and press Call. Headphones help.

The docker path is checked by `docker compose config` and review; it has not been run end to end yet (the `nvidia` profile included).

This runs three containers from one image: `livekit` (a dev room server with the keys from `.env`), `agent`, and `web` (the page and its token), plus `model`, `speech`, and optional `drama3` with `--profile nvidia`.

## Calling from another computer

A browser gives a page the microphone only on `localhost` or over HTTPS, and an HTTPS page can only reach the room server over WSS. So a call from another computer needs the page on HTTPS and the room server on WSS (a TLS proxy in front of both, plus the room server's media ports reachable, `LIVEKIT_NODE_IP` for the docker one). The simpler way: LiveKit Cloud (below) and the page behind an HTTPS proxy.
The page's `/token` hands a room token to anyone who can reach it, which spends your model, speech-to-text and voice accounts, and its `/voices` saves voice clips to disk (JSON up to 4 MB, WAV checked, names `a-z 0-9 - _` only). It listens on this computer only (`WEB_HOST=127.0.0.1`; docker publishes it on `127.0.0.1:8080`). Put authentication in front of it before you open it to anyone else.

## LiveKit Cloud instead of a local room server

Create a project at https://cloud.livekit.io. Put its URL (`wss://<project>.livekit.cloud`), API key and secret in `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`. Then skip the room server: `./up.sh` does that by itself when `LIVEKIT_URL` is not local. With docker, also set `AGENT_LIVEKIT_URL` and `LIVEKIT_PUBLIC_URL` to the same `wss://` URL, and run `docker compose up --no-deps agent web` (no local room server).

## Choosing providers

| setting | choices | key |
|---|---|---|
| `STT_PROVIDER` | `local` (default), `deepgram`, `openai`, `openai-compatible` | none, `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`, or `STT_BASE_URL` + `STT_API_KEY` |
| `TTS_PROVIDER` | `local` (default), `cartesia`, `elevenlabs`, `openai`, `openai-compatible` | none, `CARTESIA_API_KEY`, `ELEVEN_API_KEY`, `OPENAI_API_KEY`, or `TTS_BASE_URL` + `TTS_API_KEY` |

`STT_MODEL`, `STT_LANGUAGE`, `TTS_MODEL` and `TTS_VOICE` pick a model, language hint, and voice. For `STT_PROVIDER=local`, `STT_MODEL` defaults to Qwen3-ASR 0.6B (`1.7b` selects Qwen3-ASR 1.7B, any compatible Qwen3-ASR Hugging Face repo id for your engine works — MLX on Apple Silicon, transformers/bf16 on CUDA — and `parakeet` opts into the CPU-only Parakeet TDT 0.6B v3 int8 ONNX fallback); `STT_LANGUAGE` defaults to auto language detection across 52+ languages (`auto` or blank), or accepts an ISO code (`en`, `es`, `fr`, `de`, `zh`, `ja`, `ar`, `tr`, `ru`, ...). For hosted providers, blank means the plugin's default; pick a voice from your provider's voice library.
`openai-compatible` speech to text is any server with OpenAI's `/v1/audio/transcriptions` (a self-hosted Whisper, for example). The agent sends each turn's audio after the caller stops.

### The local speech server

`serve/speech.py`, one process on `127.0.0.1:8301`, the same code on a Mac and on Linux:

| part | model | runs on | download | memory |
|---|---|---|---|---|
| speech to text (default) | Qwen3-ASR 0.6B (Apache-2.0, 52+ languages & dialects): Mac `mlx-community/Qwen3-ASR-0.6B-8bit`; NVIDIA `Qwen/Qwen3-ASR-0.6B` (`STT_MODEL=1.7b` for 1.7B) | Mac: MLX ([mlx-audio](https://github.com/Blaizzy/mlx-audio)); NVIDIA: the GPU ([qwen-asr](https://github.com/QwenLM/Qwen3-ASR)) | Mac 1.01 GB (1.7B: 2.47 GB); NVIDIA 1.88 GB (1.7B: 4.70 GB) | Mac: ~1.0 GB active / 1.85 GB peak (measured); NVIDIA: ~2 GB |
| speech to text (CPU fallback, `STT_MODEL=parakeet`) | NVIDIA Parakeet TDT 0.6B v3, int8 ONNX ([onnx-asr](https://github.com/istupakov/onnx-asr)) | the CPU, any platform (`--engine cpu` too) | 0.67 GB | about 1 GB |
| voice (clip default on 48-64 GB Mac / 48-80 GB NVIDIA) | Breeze TTS 2: Mac `mlx-community/Breeze-TTS-2-mlx-4bit`; NVIDIA `BreezeBlue/Breeze-TTS-2` (bf16) | Mac: MLX ([mlx-audio](https://github.com/Blaizzy/mlx-audio)); NVIDIA: the GPU ([the maker's code](https://github.com/breezeblue-ai/breeze-tts)) | Mac 3.0 GB; NVIDIA 7.7 GB | Mac: measured below; NVIDIA: 8.25 GiB peak (measured, A40) |
| voice (clip default on 96 GB+ Mac / 141 GB H200 / 2x 80 GB NVIDIA, or `TTS_MODEL=drama3`) | Fish Audio Drama 3 (Built with Fish Audio): Mac `mlx-community/fish-audio-drama-3-4bit` (`drama3-8bit`, `drama3-bf16` optional); NVIDIA `fishaudio/drama-3` (`drama3-int4` optional) | Mac: MLX ([mlx-audio](https://github.com/Blaizzy/mlx-audio)); NVIDIA: internal `sglang-omni` on port `8302` (`serve/drama3.sh`), proxied & resampled `44.1 -> 24 kHz` by `serve/speech.py` | Mac 23.8 GB (4-bit); NVIDIA 41.5 GB (FP8/BF16) / 24.0 GB (int4) | Mac: 26.0 GB peak w/ Qwen3-ASR (measured); NVIDIA: 130.3 GiB peak w/ Gemma 4 FP8 + Qwen3-ASR on 1x H200 (measured) |
| voice (a preset instead) | Qwen3-TTS 12Hz 0.6B CustomVoice, bf16 | Mac: MLX (mlx-audio); NVIDIA: the GPU ([qwen-tts](https://github.com/QwenLM/Qwen3-TTS)) | 2.5 GB | about 3 GB |

Speech to text is not streaming: LiveKit's voice detector waits for the caller to stop (0.55 s of quiet), then the turn's audio goes to the server (`language` is omitted for auto-detect unless `STT_LANGUAGE` is set, and silent/near-silent clips return `""` before invoking ASR). Qwen3-ASR 0.6B 8-bit transcribes a turn in ~0.1 s on Apple Silicon. The voice streams as it is made, except a Qwen3-TTS preset voice on NVIDIA, where each sentence comes whole.

**Fish Audio Drama 3 (Built with Fish Audio):** Set `TTS_MODEL=drama3` (also accepts `drama-3`, `fish-audio-drama-3`; `drama3-8bit` / `drama3-bf16` on Apple Silicon; `drama3-int4` on NVIDIA) or leave `TTS_MODEL` blank on a 96 GB+ Apple Silicon Mac, a 141 GB H200, or a 2x 80 GB NVIDIA host (`TP=1`) for automatic selection. Set `TTS_MODEL=breeze` to pin Breeze TTS 2 on any machine. When Drama 3 is active (or `TTS_STAGE_TAGS=1`), the system prompt (`SPOKEN_DRAMA3`) guides replies toward sparse inline vocal cues from `[laughs]`, `[chuckles]`, `[giggles]`, `[sighs]`, `[gasp]`, and `[whispering]` (at most one per reply; set `TTS_STAGE_TAGS=0` to disable), while the pre-TTS sanitizer allowlists and normalizes those cues (e.g., `[laughter]` -> `[laughs]`, without enforcing a count cap) and strips leaked `<think>` blocks, markdown, URLs, and arbitrary non-vocal brackets. Measured whole-stack calls with `mika`:
- **Apple Silicon (M5 Ultra, `Gemma-4-31B-Persona-Voice-mlx-4bit` + `fish-audio-drama-3-4bit` + `Qwen3-ASR-0.6B-8bit`):** direct first audio **105.0–106.2 ms** median, RTF **0.300–0.301**, 4-turn LiveKit call median reply gap **2.15–2.34 s**, `phys_footprint` **20.0 GB** model + **26.0 GB** speech (**46.0 GB** combined peak).
- **NVIDIA (`1x` H200 141 GB, `ego-ai/Gemma-4-31B-Persona-Voice` FP8 `GPU_MEM=0.42` + `fishaudio/drama-3` `DRAMA3_MEM_FRACTION=0.40` + `Qwen3-ASR-0.6B`):** direct first audio **48.0–49.3 ms** median, RTF **0.117**, 4-turn LiveKit call median reply gap **1.53–1.55 s**, GPU peak **130.3–130.6 GiB** (`133,467–133,691 MiB`). (`fishaudio/drama-3-int4` loaded at `98.5 GiB` beside vLLM on H200 but stalled during prefill CUDA graph capture on `sglang-omni 0.3.0`; `fishaudio/drama-3` is the verified NVIDIA default.)

**The default voice is Mika** (`TTS_VOICE=mika`, or blank): Breeze TTS 2 or Drama 3 clones `serve/voices/mika.wav` (its words in `mika.txt`), a voice made with Breeze TTS 2 from a written description; no person's voice was recorded. Because `serve/voices/mika.wav` is Breeze TTS 2 output, it carries BreezeBlue's Research and Non-Commercial License 1.1 notice even when cloned with Fish Audio Drama 3. Any `<name>.wav` (about 10 s of clean speech) with its exact words in `<name>.txt` that you put in `serve/voices/` works the same way; the server reads the clip on every sentence, so a voice added while it runs works at once, and the page lists it.

**Commercial use with a custom voice clip (Drama 3):** Supplying your own consented ~10 s voice clip (`serve/voices/<name>.wav` + `<name>.txt`, or saving one via *Make a voice*) and setting `TTS_VOICE=<name>` with `TTS_MODEL=drama3` clears the BreezeBlue non-commercial notice from `serve/voices/mika.wav`. For a commercial-only first run, place `serve/voices/<name>.wav` and `<name>.txt` and set `TTS_VOICE=<name>` in `.env` before first start so `serve/voices/mika.wav` is never touched. Under Fish Audio Drama 3's `FACL v1.0` terms, royalty-free commercial use is then permitted while your trailing 12-month aggregate gross revenue (Licensee and Affiliates) is under USD 500,000, with zero hosted TTS or voice-cloning API/SDK/SaaS offerings regardless of revenue (generating speech for your own product's characters or AI companion replies is allowed), prominent **"Built with Fish Audio"** attribution, prior consent for any identifiable real voice, and no distilling or training competing speech models.

**Make your own voice on the page.** Under *Make a voice*: record yourself reading the line shown (about 10 s), upload a clip with its exact words, or (with Breeze TTS 2 only) describe a voice in words. When Fish Audio Drama 3 is active, `GET /voices` returns `"voice_design": false`, the page hides the *Describe* tab, and `POST /voices` returns HTTP `400` for descriptions (Record and Upload continue to work identically). Name it, tick "Use only your own voice, or a voice you have the person's permission to use.", save, press *Hear* for a sample, and call. Saved voices go to `serve/voices/<name>.wav` + `<name>.txt` (16-bit mono WAV, 3-30 s; git ignores them) and work exactly like Mika, also as `TTS_VOICE=<name>` in `.env`. The maker shows for any local clip-cloning voice (Breeze TTS 2 or Fish Audio Drama 3); with a preset voice the page lists the presets, and with a hosted voice the voice is the one in `.env`.

**Voice licences:** Breeze TTS 2 weights and `serve/voices/mika.wav` are under the BreezeBlue Research and Non-Commercial License 1.1 (research and non-commercial use only, outputs included). Fish Audio Drama 3 is under the Fish Audio Community License Agreement, Version 1.0 (`FACL v1.0`): royalty-free commercial use applies only while trailing 12-month aggregate gross revenue (Licensee and Affiliates) is under USD 500,000; offering Drama 3 as a hosted TTS/voice-cloning API, SDK, or SaaS service is prohibited regardless of revenue (except generating speech for your own product's characters or AI companion replies); requires prominent **"Built with Fish Audio"** attribution, prior consent for any identifiable real voice, and prohibits distilling/training competing speech models. For unrestricted Apache-2.0 local speech, set `TTS_VOICE=aiden` (`ryan`, `serena`, `vivian`, `ono_anna`, `sohee`, `uncle_fu`, `eric`, `dylan`), or swap `TTS_PROVIDER` to `cartesia`, `elevenlabs`, `openai`, or `openai-compatible`. The server loads one voice model, chosen by the voice and `TTS_MODEL` it was started with (`./up.sh` and docker compose pass both; by hand, `speech.sh ... --tts drama3 --voice mika` or `--voice aiden`). Either answers 400 to a voice it cannot speak.

On a Mac the default is the 4-bit MLX port. Measured on an M5 Ultra (one process, the 8 test lines cloning Mika; first audio and real-time factor per line; word errors = Parakeet's transcript against the text, 83 words):

| Breeze TTS 2 on MLX | memory after load | after 8 lines (peak) | first audio | real-time factor | word errors |
|---|---|---|---|---|---|
| 4-bit (default) | 3.6 GB | 5.8 GB (6.1) | 0.11-0.16 s | 0.26-0.29 | 1 |
| 8-bit | 5.2 GB | 7.3 GB (7.6) | 0.13-0.19 s | 0.34-0.37 | 3 |
| bf16 | 8.2 GB | 10.3 GB (10.5) | 0.14-0.24 s | 0.37-0.41 | 4 |

Another size: `TTS_MODEL=mlx-community/Breeze-TTS-2-mlx-8bit` or `mlx-community/Breeze-TTS-2-mlx`. On NVIDIA the maker's code is fetched on first start (it is not on PyPI: `github.com/breezeblue-ai/breeze-tts` at commit `a43d19e7`, into `~/.cache/open-cascade/`), runs with PyTorch 2.9.1 and two of the maker's fast stages (CUDA graphs), and makes each sentence from the whole text, streaming its audio. Measured on an A40: first audio 0.15-0.19 s, real-time factor 0.61-0.80, peak 8.25 GiB.

## Add your own TTS

Set `TTS_PROVIDER=openai-compatible` and `TTS_BASE_URL`. The agent sends one sentence at a time to `{TTS_BASE_URL}/v1/audio/speech`:

- `TTS_FORM=json`: the OpenAI body `{"model", "input", "voice", "response_format": "pcm"}`.
- `TTS_FORM=form`: multipart form fields `text` and `voice`.

It plays the reply as WAV if the server says `audio/wav`, and otherwise as 16-bit mono PCM at `TTS_SAMPLE_RATE` (default 24000).
Anything else (another body, another path, an auth header) is one function: `speech_request` in `agent.py`.
A voice provider with its own LiveKit plugin: install the plugin and add two lines to `make_tts` in `agent.py`.

## Getting a model endpoint

The agent talks to any OpenAI-compatible `/v1/chat/completions`. Set `MODEL_BASE_URL`, `MODEL_API_KEY` and `MODEL_NAME`. Temperature is 0.9. `MODEL_EXTRA_BODY` is added to every request; its default turns off Gemma 4's thinking (`chat_template_kwargs`), which vLLM and mlx_lm.server both accept.

Both scripts take `MODEL_WEIGHTS`: a Hugging Face id (downloaded on first start into the Hugging Face cache) or a local folder. `./up.sh` runs the right one for you. Each makes its own Python environment with uv on first run.

- **MLX (Apple Silicon):** `sh serve/mlx/start.sh <MODEL_WEIGHTS>` serves it on http://127.0.0.1:8201/v1. Then `MODEL_BASE_URL=http://127.0.0.1:8201/v1` and `MODEL_NAME=default_model` (mlx_lm.server's name for its `--model`, an id or a folder alike). `serve/mlx/mlxserve.py` is mlx_lm.server 0.32.2 with its prompt cache patched: each turn ends with a note after the caller's line, and stock mlx_lm.server then re-reads the whole prompt every turn.
- **vLLM (NVIDIA):** `sh serve/vllm.sh <MODEL_WEIGHTS>` serves it as model `call` on port 8000, with vLLM 0.31.0, on one GPU (`TP=2` for two), with a 16384-token context. Then `MODEL_BASE_URL=http://<host>:8000/v1`, `MODEL_NAME=call`. Base model plus a LoRA adapter instead of merged weights: `ADAPTER=<id or folder> sh serve/vllm.sh google/gemma-4-31B-it`.
- **llama.cpp (GGUF, any machine llama.cpp runs on):** start llama-server with a build from [Gemma-4-31B-Persona-Voice-GGUF](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF), then point `./up.sh` at it; it starts no model server of its own:

  ```sh
  llama-server --hf-repo ego-ai/Gemma-4-31B-Persona-Voice-GGUF --hf-file Gemma-4-31B-Persona-Voice-Q4_K_M.gguf \
    --jinja --reasoning off -ngl 999 -fa on -c 16384 --alias call --host 127.0.0.1 --port 8090
  MODEL_BASE_URL=http://127.0.0.1:8090/v1 MODEL_NAME=call ./up.sh
  ```

  `--jinja --reasoning off` uses the model's own chat template with thinking off. Measured on a Mac Studio M5 Ultra with llama.cpp b13132: Q4_K_M loaded in 7 s and a scripted 6-line call through `./up.sh` with local speech got 6 of 6 replies, 38-42 tokens/s.
- **Anything else** that speaks the OpenAI chat API: point `MODEL_BASE_URL` at it. Set `MODEL_EXTRA_BODY={}` if it rejects unknown fields.

## MODEL_WEIGHTS

The call model is Gemma 4 31B instruct with our call fine-tune merged in, Apache-2.0: [Gemma-4-31B-Persona-Voice](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF).

| `MODEL_WEIGHTS` | for | size |
|---|---|---|
| `ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit` | a Mac (MLX, the default; no convert step) | 17.3 GB |
| `ego-ai/Gemma-4-31B-Persona-Voice-mlx-6bit` | a Mac, optional | 24.9 GB |
| `ego-ai/Gemma-4-31B-Persona-Voice` | NVIDIA, merged BF16 (vLLM, FP8 at load), 48 GB+ | 62.5 GB |
| `ego-ai/Gemma-4-31B-Persona-Voice-W4A16` | NVIDIA 24 GB cards (vLLM) | 19.1 GB |
| `ego-ai/Gemma-4-31B-Persona-Voice-GGUF` | llama.cpp, LM Studio, Ollama: not a `MODEL_WEIGHTS` value; serve it yourself and set `MODEL_BASE_URL` (see llama.cpp above) | 16.7-32.6 GB per file |

The Mac builds, measured on an M5 Ultra (memory = the model server's footprint; the peak is from a test driver that keeps 16 long prompts cached, more than a call does):

| build | memory after load | test-driver peak | decode tokens/s (median) | reply gap on a 7-turn call (median) |
|---|---|---|---|---|
| 4-bit (default) | 17 GB | 30 GB | 43.9 | 1.48 s |
| 6-bit | 24 GB | 37 GB | 35.0 | 1.65 s |
| 8-bit | 31 GB | 45 GB | 24.4 | 1.76 s |

A model judge comparing replies line by line found 4-bit no worse than 8-bit (4-bit preferred in 0.51 of pairs, 95% interval 0.46 to 0.56; 32 lines, 6 samples each).

### What Mac you need

On a real 13-minute call with the 4-bit build, the whole stack (model server, agent, room server, page; hosted speech) peaked at **25.2 GB**, of which the model server was 24.5 GB: 17.6 GB of weights, the rest the cached call history (the server keeps up to 2 GB of older prompts, `--prompt-cache-bytes`) and working memory. With local speech (measured with Parakeet and Mika on Breeze TTS 2, 4-bit), a 14-minute call (82 caller lines) on the same build peaked at **29.7 GB** for the whole stack: model server 22.7 GB, speech server 6.7 GB, the rest under 0.5 GB each. Reply gap (caller's line end to the first audio of the reply) median 2.02 s, max 4.68 s; 5 of 82 lines got no reply of their own. Speech to text took 0.65 s after the caller stopped (median).

macOS lets the GPU use about three quarters of memory by default (measured: 28.1 GB of 36 GB on an M5 Max, 240 GB of 256 GB on an M5 Ultra; other sizes assume the same share).

| Mac memory | 4-bit, hosted speech | 4-bit, local speech | status |
|---|---|---|---|
| 16 or 24 GB | does not fit (weights alone 17.6 GB, above the GPU limit) | does not fit | inferred |
| 32 GB | no: GPU limit ~25 GB, 0.5 GB margin | no | inferred |
| 36 GB | yes, tight: ~3.6 GB under the GPU limit | unlikely: the stack peaked at 29.7 GB against a 28.1 GB GPU limit (part of the speech server is CPU memory) | GPU limit measured, stacks measured on 256 GB |
| 48 GB | yes | yes: ~6 GB under a ~36 GB GPU limit | stacks measured on 256 GB, limit inferred |
| 64 GB and up | yes | yes | inferred; measured on 256 GB |

6-bit and 8-bit need about 7 and 14 GB more than 4-bit.

`MODEL_WEIGHTS` takes either id, or a local folder with the same files.

## Your prompt and what the engine adds

The prompt you paste on the page (up to 8000 characters) is the whole persona. It travels in the caller's room token, and the engine logs only its length (LiveKit's own `LK_OPENAI_DEBUG=1` logs the whole chat, prompt included, if you turn it on). `livekit-server --dev` logs at debug level, and its log prints each caller's token grants, prompt included. The page starts with a default persona in the box (Mika, `DEFAULT_PROMPT` in `kit/helpers.py`); edit or replace it. With an empty box, the agent uses `PROMPT_FILE`, and with no file, that same default persona.

On top of it the engine adds only what a voice call needs. The text of each is in `kit/helpers.py`; each has a switch in `.env`.

| part | switch | what |
|---|---|---|
| spoken-output line | always (`TTS_STAGE_TAGS` switches Drama 3 cues) | Appended to the prompt: everything is spoken aloud, so only the words you would say; no lists, markdown, emoji or stage directions; numbers as said. When Fish Audio Drama 3 vocal cues are active (`SPOKEN_DRAMA3`), allows at most one sparse cue per reply from `[laughs]`, `[chuckles]`, `[giggles]`, `[sighs]`, `[gasp]`, or `[whispering]` while still forbidding action stage directions |
| `kit/speech.md` | `SPEECH_SECTION=0` | Our fine-tuned model was trained with this section in its prompt; turn it on with that model if you want its trained manner |
| size note | `SIZE_NOTE=1` | After each caller line, one note on how long to answer (a seeded draw over four lengths). No note on a goodbye, a hang-up threat, rudeness or a request |
| hello note | `HELLO_NOTE=1` | The agent speaks first: one short greeting, as your prompt says it is |
| goodbye note | `GOODBYE_NOTE=1` | When the caller says goodbye: say goodbye back, one line |
| silence prompts | `SILENCE_NUDGE_S=12` | After that many seconds of quiet: first the model decides whose word is next (carry on in one line, or check they are still with it); if still quiet, it asks if they are there; then it says it cannot hear them, call back, bye, and the call ends. Starts over when the caller speaks, and never fires while the caller is actively speaking or a paused speech handle is pending. `0` turns it off |
| turn-taking & anti-cutoff | `TURN_HOLD=1`, `BACKGROUND_GATE=1`, `WORDS_PAUSE=1`, `STT_ENDPOINTING_MS=150` | ON by default (`0 GiB` extra VRAM). `LinguisticTurnDetector` (`0.55–1.50 s`, `unlikely_threshold=0.055`, `preemptive_tts=False`) holds incomplete clauses (`"Alright, so..."`, `"I went to the..."`) on both streaming and batch STT; `BackgroundGate` filters quieter TV/room chatter (`6 dB` margin while speaking) while preserving quiet sentence endings (`14 dB` margin while listening, `active_room_only=True`); `WordsPause` ignores backchannels (`"mm hmm"`) and lone fillers (`"so"`, `"um"`) during playback on streaming STT |
| laughter & farewell guard | `LAUGH_BUDGET=1`, `EARLY_FAREWELL_GUARD=1` | ON by default. `LaughBudget` calibrates Cartesia `[laughter]` and Drama 3 `[laughs]`/`[chuckles]`/`[giggles]` to a natural `12–16%` rate (`max=3 / 300 s`, cooldown `3` turns, blocks Turn 0–1 greeting laughs, neutral short acknowledgments like `"Right"`/`"That's fair"`, setbacks, and persistently suppresses once a caller asks to dial it back). `EARLY_FAREWELL_GUARD` confirms short ambiguous early-call farewells (`< 90 s` or `< 4` turns, `<= 3` words like `"Bye bye."`) before ending the call while keeping explicit multi-word goodbyes immediate |

The size and goodbye notes go in as a system message right after the caller's line, for that turn only. They never stay in the history. The text of each note is in `kit/helpers.py`.

## Optional Behaviour Model v3.5.1 (`BM_ENABLED=1`, Apache-2.0)

`BM_ENABLED=0` is the default, so existing setups have zero extra downloads and zero extra VRAM. Setting `BM_ENABLED=1` enables optional Apache-2.0 **Behaviour Model v3.5.1** pre-reply steering (`kit/bm_client.py` + `serve/bm_server.py` + `serve/bm.sh`):

- **Shared reply LLM (`0 GiB` extra LLM weights):** Local `serve/bm.sh` runs `Policy v3.5.1` against your already-running `MODEL_BASE_URL` (vLLM `:8000/v1` or MLX `:8201/v1`) and injects at most one concise ephemeral steer right after the caller's line (`users[-1] + 1`, deferring `SIZE_NOTE` on steered turns) for full KV prefix-cache reuse.
- **Optional audio sensor (`BM_SENSOR=auto|smaug|off`):** Uses Apache-2.0 `abacusai/Smaug-Decisions` (`4B`, `17 GB` disk, `16.1 GiB` VRAM) only when VRAM headroom is verified; `BM_SENSOR=off` runs `serve/bm_server.py` with Python stdlib only (`0` extra packages, `0.0 GiB` extra VRAM).
- **Hardware VRAM guards in `plan()`:**
  - **1× H200 (`141 GB`) + `BM_ENABLED=1`:** Drama 3 (`130.6 GiB`) + Smaug-4B (`16.1 GiB`) would OOM (`~146.7 GiB`), and `fishaudio/drama-3-int4` stalls during prefill CUDA graph capture on `sglang-omni 0.3.0`, so `plan()` cleanly sets `BM_SENSOR=off` (`0.0 GiB` extra VRAM, `130.6 GiB` safe) whenever `fishaudio/drama-3` is active on a single H200. Hosted TTS (`~105–109 GiB`) and Breeze TTS 2 (`~113–117 GiB`) run Smaug-4B directly (`GPU_MEM=0.60`).
  - **2× `>= 70 GB` GPUs (`TP=1`):** Full Drama 3 runs on GPU 1 while vLLM + Smaug-4B run on GPU 0.
  - **1× `80 GB` / `48 GB` GPU or `48–64 GB` Apple Silicon Mac:** `BM_SENSOR=auto` cleanly sets `BM_SENSOR=off` (`0.0 GiB` extra VRAM); `96–256 GB` Mac Studios run `BM_SENSOR=smaug` natively on Apple Silicon MPS `bfloat16` (~83 ms p50 for 2.5 s audio, ~17 GB footprint on M5 Ultra, with automatic `preemptive_generation=False` and `BM_INLINE_WAIT_S=1.20` when sharing `:8201` MLX).
- **Remote BM server:** Set `BM_ENABLED=1`, `BM_URL=https://your-bm-host/v0/pre_steer`, and `BM_API_KEY=<token>` to steer remotely with zero local BM footprint.

## Tests

`uv run pytest -q`. They need no network and no models.

## Licences

This repo is Apache-2.0 (`LICENSE`). The parts it installs or calls have their own licences, listed in `THIRD-PARTY.md`. `./up.sh` shows the parts with terms you must respect that your setup uses, once each, before anything downloads, and asks you to accept them, switch to the Apache-2.0 voice `aiden`, or quit. The default local speech-to-text model (Qwen3-ASR) is Apache-2.0 (if you opt into the CPU-only Parakeet fallback via `STT_MODEL=parakeet`, it is CC-BY-4.0: credit NVIDIA when you ship it). Note that LiveKit's turn-detector model may only be used with LiveKit Agents. Breeze TTS 2 (and `serve/voices/mika.wav`, made with it) is under the BreezeBlue Research and Non-Commercial License 1.1 (research and non-commercial use only). Fish Audio Drama 3 (Built with Fish Audio) is under `FACL v1.0` (royalty-free commercial use under USD 500,000 annual gross revenue, no hosted TTS/cloning API/SaaS offerings outside your own product's characters, prior consent for real voices, anti-distillation; supplying your own consented clip clears BreezeBlue's `mika.wav` notice). Switch `TTS_PROVIDER` or set `TTS_VOICE=aiden` (Apache-2.0) for unrestricted local or hosted speech.
