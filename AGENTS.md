# AGENTS.md: installing and running open-cascade for your user

open-cascade is a voice-call engine: a browser page calls a LiveKit room, an agent turns the caller's speech into text
(Qwen3-ASR 0.6B, Apache-2.0, 52+ languages), asks a chat model (our Gemma 4 31B call fine-tune, or any OpenAI-compatible
endpoint) and speaks the reply (Breeze TTS 2, or Fish Audio Drama 3 on large hardware / via `TTS_MODEL=drama3`).
Everything can run on one Apple Silicon Mac or one Linux machine with an NVIDIA GPU, with no accounts.

## The rule on licences

Before you set `ACCEPT_LICENCES=1`, show your user the licence notice that `./up.sh` prints (or `THIRD-PARTY.md`) and get
their yes. Never accept for them. If they decline Breeze TTS 2 (research and non-commercial use only) or Fish Audio
Drama 3 (`FACL v1.0`, royalty-free commercial use only under USD 500,000 annual revenue, `"Built with Fish Audio"`
attribution, prior consent for real voices, hosted TTS/cloning API/SaaS ban outside your own product's characters), use
`TTS_VOICE=aiden` (Apache-2.0) or a hosted voice. Note that `serve/voices/mika.wav` carries BreezeBlue's non-commercial
notice; supplying a consented ~10 s custom voice clip (`TTS_VOICE=<name>` with `serve/voices/<name>.wav` + `<name>.txt`)
clears BreezeBlue's notice under Fish Audio Drama 3 so only `FACL v1.0` applies (< $500k trailing 12-month gross revenue,
zero hosted TTS/cloning SaaS, prominent `"Built with Fish Audio"` credit).

## The one command

```sh
git clone https://github.com/egotv/open-cascade && cd open-cascade && ./up.sh
```

In a script or without a terminal: `ACCEPT_LICENCES=1 ./up.sh` (after the user said yes). Settings live in `.env`, made
from `.env.example` on first run; the shell environment wins over `.env`.

| switch | what |
|---|---|
| `ACCEPT_LICENCES=1` | the user accepted the notice; the accepted parts are kept in `.env`, so each is asked once |
| `NO_INSTALL=1` | do not install `uv` or `livekit-server`: print the installer command and stop |
| `MODEL_WEIGHTS=<HF id or folder>` | the model build; blank = `./up.sh` picks one for this machine and says why |
| `MODEL_BASE_URL`, `MODEL_API_KEY`, `MODEL_NAME` | use a model endpoint you already have; then no model is served here |
| `STT_PROVIDER`, `STT_MODEL`, `STT_LANGUAGE`, `TTS_PROVIDER`, `TTS_MODEL`, `TTS_VOICE`, `TTS_STAGE_TAGS` | speech to text and voice: `local` (Qwen3-ASR 0.6B default, `1.7b`, or `parakeet` CPU fallback; `TTS_MODEL` blank = Breeze on 48–64 GB Macs / 48–80 GB GPUs or Drama 3 auto-selected on 96 GB+ Macs / 141 GB H200 / 2x 80 GB GPUs; `drama3`/`drama3-8bit`/`drama3-bf16`/`drama3-int4`/`breeze`; `TTS_STAGE_TAGS` auto-enables sparse Drama 3 vocal cues in both prompt and sanitizer) or hosted providers (README, Choosing providers) |
| `TURN_HOLD`, `BACKGROUND_GATE`, `WORDS_PAUSE`, `LAUGH_BUDGET`, `EARLY_FAREWELL_GUARD`, `STT_ENDPOINTING_MS`, `SILENCE_NUDGE_S` | Turn-taking & anti-cutoff harness (all ON by default, 0 GiB extra VRAM): dynamic linguistic turn-hold (`0.55..1.50 s`, `unlikely_threshold=0.055`, `preemptive_tts=False`), Deepgram `150 ms` endpointing, `12 s` silence nudge, `6 dB` speaking / `14 dB` listening-tail background gate, streaming-STT backchannel/filler guard, calibrated `LaughBudget` (`3/300 s`, cooldown `3`, Turn 0–1 + neutral-ack block, persistent caller dial-back), and early STT farewell-hallucination guard |
| `BM_ENABLED`, `BM_URL`, `BM_API_KEY`, `BM_SENSOR`, `BM_PORT` | Optional Apache-2.0 Behaviour Model v3.5.1 pre-reply steering (`BM_ENABLED=0` by default = 0 extra VRAM/downloads). When `BM_ENABLED=1`, `serve/bm.sh` shares the local reply LLM (`0 GiB` extra LLM weights) and enables `abacusai/Smaug-Decisions` (`16.1 GiB`) only when hardware headroom is verified (auto-sets `BM_SENSOR=off` when `fishaudio/drama-3` is active on single H200, on 48–64 GB Macs, and on `<= 80 GB` single GPUs; runs Smaug on single H200 with Breeze/hosted TTS, 2+ GPUs, and 96+ GB Apple Silicon Macs) |

## What it does, in order

1. Makes `.env` if missing. Prints the licence notice for the parts this setup downloads or runs (Breeze TTS 2, Fish
   Audio Drama 3, the model, the turn detector, a hosted service, or Parakeet if `STT_MODEL=parakeet`), only those not
   accepted before: `y` accept, `a` use the Apache-2.0 voice `aiden` (when Breeze or Drama 3 is listed), `q` quit. A part
   added later is asked for on its own. No terminal and no `ACCEPT_LICENCES=1`: exit code 2, nothing downloaded.
2. Installs `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`) if missing, then makes `.venv` (about 0.4 GB).
3. Picks the model build and local voice backend: Mac 96 GB+ 6-bit MLX (24.9 GB) + Drama 3 4-bit (23.8 GB), Mac 64 GB
   6-bit MLX + Breeze TTS 2 4-bit (3.0 GB), Mac 48 GB 4-bit MLX (17.3 GB) + Breeze TTS 2 4-bit; NVIDIA 141 GB (H200) or
   2x 80 GB (`TP=1`) merged weights (62.5 GB, FP8 at load) + Drama 3 (`fishaudio/drama-3`, 41.5 GB; single H200 auto-sets
   `GPU_MEM=0.42` and `DRAMA3_MEM_FRACTION=0.40`), NVIDIA 80 GB merged FP8 + Breeze TTS 2 (7.7 GB), NVIDIA 48 GB merged
   FP8 (`MAX_LEN=2000`, with `STT_MODEL=parakeet` CPU fallback or hosted STT when using Breeze), NVIDIA 24 GB W4A16
   (19.1 GB, hosted speech or CPU Parakeet + hosted TTS). Explicit `TTS_MODEL=drama3` on undersized hardware fails fast
   before downloading; `TTS_MODEL=breeze` pins Breeze TTS 2 on any hardware.
4. Checks free disk against the downloads it lists (speech: Qwen3-ASR 0.6B 1.01 GB on Mac / 1.88 GB on NVIDIA, or
   optional Parakeet CPU fallback 0.67 GB; voice: Breeze TTS 2 3.0 GB on Mac / 7.7 GB on NVIDIA, Fish Audio Drama 3
   23.8 GB on Mac / 41.5 GB on NVIDIA, or `aiden` 2.5 GB) before any of them starts.
5. Installs `livekit-server` if missing (Mac: `brew install livekit`; Linux: LiveKit's script into `~/.local/bin`).
6. Starts the model server, internal Drama 3 server on port `8302` (`serve/drama3.sh`, NVIDIA Drama 3 only unless
   `DRAMA3_URL` is already set), the speech server (port 8301), `livekit-server --dev` (7880), the agent and the page
   (8080). First start: minutes for the downloads; later starts skip them.

## How to tell it worked

- `./up.sh` prints `open http://127.0.0.1:8080, paste a prompt and press Call.` and keeps running (Ctrl-C stops all).
- `curl -s http://127.0.0.1:8301/health` answers 200 (local speech); `curl -s http://127.0.0.1:8201/v1/models` (Mac) or
  `:8000/v1/models` (NVIDIA) lists the model; `logs/agent.log` has `registered worker`.
- The user opens the page in a browser on the same computer, pastes a prompt, presses Call and talks (headphones help).

## Usual failures

| printed | fix |
|---|---|
| `No terminal to answer in` | show the user the notice, then `ACCEPT_LICENCES=1 ./up.sh` |
| `too little for the model here` / `fits only with hosted speech` | follow the printed `.env` lines (hosted model or speech) |
| `Not enough disk` | free the space it names, or use hosted parts |
| `... needs DEEPGRAM_API_KEY` (or another key) | the user puts their own key in `.env` |
| `the model server stopped` / `the speech server stopped` | read `logs/model.log` / `logs/speech.log` (out of memory, a typo in `MODEL_WEIGHTS`) |
| port already in use | another copy is running: stop it, or change `WEB_PORT` |
| Windows | run in WSL2 (Ubuntu), as `./up.sh` says |

## Swapping parts

- Model: `MODEL_WEIGHTS` (another build), or `MODEL_BASE_URL` + `MODEL_API_KEY` + `MODEL_NAME` (any OpenAI-compatible
  `/v1`, e.g. llama-server with the GGUF build on port 8090: README, Getting a model endpoint).
- Speech to text: `STT_MODEL=1.7b` (Qwen3-ASR 1.7B) or `STT_MODEL=parakeet` (CPU-only ONNX fallback); `STT_LANGUAGE`
  (blank/`auto` for auto-detection, or ISO code like `en`, `es`, `fr`, `de`, `zh`, `ja`, `ar`, `tr`, `ru`); or hosted
  `STT_PROVIDER=deepgram` + `DEEPGRAM_API_KEY`, `openai` + `OPENAI_API_KEY`, or `openai-compatible` + `STT_BASE_URL`.
- Voice: `TTS_MODEL=drama3` (Fish Audio Drama 3: Built with Fish Audio, `FACL v1.0`; `drama3-8bit`/`drama3-bf16` on Mac,
  `drama3-int4` on NVIDIA) or `TTS_MODEL=breeze` (pins Breeze TTS 2); `TTS_VOICE=aiden` (or ryan, serena, ...: local,
  Apache-2.0); `TTS_PROVIDER=cartesia`, `elevenlabs`, `openai` with the key; or `openai-compatible` + `TTS_BASE_URL`. A
  clip `<name>.wav` + `<name>.txt` in `serve/voices/` is a voice; use only a voice the user has the right to use. The
  page's *Make a voice* saves one (record or upload on Breeze and Drama 3; describe on Breeze only — hidden and returns
  400 on Drama 3; the user ticks the consent box themselves, never an agent for them); no restart needed.
- Room server: LiveKit Cloud via `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`.

Tests: `uv run pytest -q` (no network, no models). More detail: `README.md`.
