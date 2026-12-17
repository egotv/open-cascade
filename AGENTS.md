# AGENTS.md: installing and running open-cascade for your user

open-cascade is a voice-call engine: a browser page calls a LiveKit room, an agent turns the caller's speech into text
(Qwen3-ASR 0.6B, Apache-2.0, 52+ languages), asks a chat model (our Gemma 4 31B call fine-tune, or any OpenAI-compatible
endpoint) and speaks the reply (Breeze TTS 2). Everything can run on one Apple Silicon Mac or one Linux machine with an
NVIDIA GPU, with no accounts.

## The rule on licences

Before you set `ACCEPT_LICENCES=1`, show your user the licence notice that `./up.sh` prints (or `THIRD-PARTY.md`) and get
their yes. Never accept for them. If they decline the default voice's terms (Breeze TTS 2: research and non-commercial use
only), use `TTS_VOICE=aiden` (Apache-2.0) or a hosted voice.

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
| `STT_PROVIDER`, `STT_MODEL`, `STT_LANGUAGE`, `TTS_PROVIDER`, `TTS_VOICE` | speech to text and voice: `local` (Qwen3-ASR 0.6B default, `1.7b`, or `parakeet` CPU fallback; `STT_LANGUAGE` blank/`auto` or ISO code) or a hosted provider (README, Choosing providers) |

## What it does, in order

1. Makes `.env` if missing. Prints the licence notice for the parts this setup downloads or runs (the Breeze voice,
   the model, the turn detector, a hosted service, or Parakeet if `STT_MODEL=parakeet`), only those not accepted before:
   `y` accept, `a` use the voice `aiden` (when Breeze is listed), `q` quit. A part added later (say, back to the Breeze
   voice) is asked for on its own. No terminal and no `ACCEPT_LICENCES=1`: exit code 2, nothing downloaded.
2. Installs `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`) if missing, then makes `.venv` (about 0.4 GB).
3. Picks the model build: Mac 64 GB+ 6-bit MLX (24.9 GB), 48 GB 4-bit MLX (17.3 GB); NVIDIA 70 GB+ merged weights
   (62.5 GB, FP8 at load), 44 GB+ the same with `MAX_LEN=2000` (with local voice, needs `STT_MODEL=parakeet` CPU fallback
   or hosted STT because FP8 + Breeze already peaked at 44.3 GiB), 22 GB+ W4A16 (19.1 GB, hosted speech or CPU Parakeet +
   hosted TTS). Smaller, or not an Apple Silicon Mac and no NVIDIA GPU: it stops and says how to use a hosted model and
   hosted speech instead.
4. Checks free disk against the downloads it lists (speech: Qwen3-ASR 0.6B 1.01 GB on Mac / 1.88 GB on NVIDIA, or
   optional Parakeet CPU fallback 0.67 GB; voice: Breeze TTS 2 3.0 GB on a Mac, 7.7 GB on NVIDIA; `aiden` 2.5 GB) before
   any of them starts.
5. Installs `livekit-server` if missing (Mac: `brew install livekit`; Linux: LiveKit's script into `~/.local/bin`).
6. Starts the model server, the speech server (port 8301), `livekit-server --dev` (7880), the agent and the page (8080).
   First start: minutes for the downloads; later starts skip them.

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
- Voice: `TTS_VOICE=aiden` (or ryan, serena, ...: local, Apache-2.0); `TTS_PROVIDER=cartesia`, `elevenlabs`, `openai`
  with the key; or `openai-compatible` + `TTS_BASE_URL`. A clip `<name>.wav` + `<name>.txt` in `serve/voices/` is a voice;
  use only a voice the user has the right to use. The page's *Make a voice* saves one (record, upload, or describe;
  the user ticks the consent box themselves, never an agent for them); no restart needed.
- Room server: LiveKit Cloud via `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`.

Tests: `uv run pytest -q` (no network, no models). More detail: `README.md`.
