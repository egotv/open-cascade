# open-cascade

A voice-call engine. Open the page, paste a prompt, press Call, and talk: the prompt is who answers. The model is any OpenAI-compatible endpoint. Speech to text, the voice, the model host and the room server are all plug-ins chosen in `.env`. You bring your own accounts and licences for each.

The call model's weights are not published yet (see MODEL_WEIGHTS). Until they are, point `MODEL_BASE_URL` at any OpenAI-compatible chat model, and set `MODEL_EXTRA_BODY={}` if it rejects unknown fields.

Both quick starts run everything on one computer and you call from a browser on that same computer.

```
browser (mic, speaker)
   |  WebRTC
room server (LiveKit: local or LiveKit Cloud)
   |
agent.py:  VAD -> turn detector -> speech to text -> the model (/v1/chat/completions) -> text to speech
                                                         ^ your prompt from the page + per-turn call notes (kit/)
```

## Quick start with docker

1. `cp .env.example .env`
2. In `.env`, set `MODEL_BASE_URL` (see "Getting a model endpoint"), `DEEPGRAM_API_KEY` and `CARTESIA_API_KEY` (or pick other providers; the agent stops at start if the chosen provider's key is missing).
   A model server on the same computer is `http://host.docker.internal:<port>/v1` from inside docker. On Linux, that server must listen on an address the container can reach, not only `127.0.0.1`.
3. `docker compose up`
4. Open http://localhost:8080, paste a prompt and press Call. Headphones help.

The docker path is checked by `docker compose config` and review; it has not been run end to end yet.

This runs three containers from one image: `livekit` (a dev room server with the keys from `.env`), `agent`, and `web` (the page and its token).

## Quick start without docker: one command

You need [uv](https://docs.astral.sh/uv/) and `livekit-server` (`brew install livekit`, or the install script at https://docs.livekit.io/home/self-hosting/local/).

1. `cp .env.example .env`
2. In `.env`, set `DEEPGRAM_API_KEY` and `CARTESIA_API_KEY` (or pick other providers) and `MODEL_WEIGHTS` (see [MODEL_WEIGHTS](#model_weights)). Keep the `LIVEKIT_` lines as they are.
3. `./up.sh`
4. Open http://127.0.0.1:8080, paste a prompt and press Call.

`./up.sh` checks `.env`, then starts the model server (an Apple Silicon Mac: MLX; a machine with `nvidia-smi`: vLLM) and waits until it answers. The first start downloads the weights and takes minutes; it prints progress every 10 s. Then it starts `livekit-server --dev`, the agent and the page. Each writes to `logs/<name>.log`. Ctrl-C stops everything it started. If one of them stops, it stops the rest.
With `MODEL_BASE_URL` set to your own endpoint, it starts no model server. With `LIVEKIT_URL` not local (LiveKit Cloud), it starts no room server.

By hand, in four terminals: `sh serve/mlx/start.sh <MODEL_WEIGHTS>` (or `sh serve/vllm.sh <MODEL_WEIGHTS>`), `livekit-server --dev`, `uv run agent.py dev`, `uv run web/server.py`, with `MODEL_BASE_URL` and `MODEL_NAME` set as in "Getting a model endpoint".

The web server prints an `InsecureKeyLengthWarning` for each token: that is the short dev secret `secret`, and it is fine on your own computer. Nothing needs `download-files`: the voice detector and the turn detector ship inside the installed packages.

## Calling from another computer

A browser gives a page the microphone only on `localhost` or over HTTPS, and an HTTPS page can only reach the room server over WSS. So a call from another computer needs the page on HTTPS and the room server on WSS (a TLS proxy in front of both, plus the room server's media ports reachable, `LIVEKIT_NODE_IP` for the docker one). The simpler way: LiveKit Cloud (below) and the page behind an HTTPS proxy.
The page's `/token` hands a room token to anyone who can reach it, which spends your model, speech-to-text and voice accounts. It listens on this computer only (`WEB_HOST=127.0.0.1`; docker publishes it on `127.0.0.1:8080`). Put authentication in front of it before you open it to anyone else.

## LiveKit Cloud instead of a local room server

Create a project at https://cloud.livekit.io. Put its URL (`wss://<project>.livekit.cloud`), API key and secret in `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`. Then skip the room server: `./up.sh` does that by itself when `LIVEKIT_URL` is not local. With docker, also set `AGENT_LIVEKIT_URL` and `LIVEKIT_PUBLIC_URL` to the same `wss://` URL, and run `docker compose up --no-deps agent web` (no local room server).

## Choosing providers

| setting | choices | key |
|---|---|---|
| `STT_PROVIDER` | `deepgram` (default), `openai`, `openai-compatible` | `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`, or `STT_BASE_URL` + `STT_API_KEY` |
| `TTS_PROVIDER` | `cartesia` (default), `elevenlabs`, `openai`, `openai-compatible` | `CARTESIA_API_KEY`, `ELEVEN_API_KEY`, `OPENAI_API_KEY`, or `TTS_BASE_URL` + `TTS_API_KEY` |

`STT_MODEL`, `TTS_MODEL` and `TTS_VOICE` pick a model and a voice; blank means the plugin's default. Pick a voice from your provider's voice library.
`openai-compatible` speech to text is any server with OpenAI's `/v1/audio/transcriptions` (a self-hosted Whisper, for example). The agent sends each turn's audio after the caller stops.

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
- **vLLM (NVIDIA):** `sh serve/vllm.sh <MODEL_WEIGHTS>` serves it as model `call` on port 8000, with vLLM 0.31.0. Then `MODEL_BASE_URL=http://<host>:8000/v1`, `MODEL_NAME=call`. Base model plus the LoRA adapter instead of merged weights: `ADAPTER=<id or folder> sh serve/vllm.sh google/gemma-4-31B-it`. The script's header says how to fit one GPU.
- **Anything else** that speaks the OpenAI chat API: point `MODEL_BASE_URL` at it. Set `MODEL_EXTRA_BODY={}` if it rejects unknown fields.

## MODEL_WEIGHTS

The call model is Gemma 4 31B instruct with our call fine-tune merged in. Not published yet; it will be two Hugging Face repos:

- `egotv/<name>-mlx-6bit` for a Mac: MLX, 6-bit, ready to serve (no convert or fuse step). About 23 GB of disk. Use a Mac with at least 48 GB of memory. 6-bit is the size we offer; we do not offer a smaller one.
- `egotv/<name>` for NVIDIA: merged weights for vLLM.

`MODEL_WEIGHTS` takes either id, or a local folder with the same files.

## Your prompt and what the engine adds

The prompt you paste on the page (up to 8000 characters) is the whole persona. It travels in the caller's room token, and the engine logs only its length (LiveKit's own `LK_OPENAI_DEBUG=1` logs the whole chat, prompt included, if you turn it on). `livekit-server --dev` logs at debug level, and its log prints each caller's token grants, prompt included. With no prompt, the agent uses `PROMPT_FILE`, and with no file, one neutral line: "You are a helpful voice assistant on a phone call."

On top of it the engine adds only what a voice call needs. The text of each is in `kit/helpers.py`; each has a switch in `.env`.

| part | switch | what |
|---|---|---|
| spoken-output line | always | Appended to the prompt: everything is spoken aloud, so only the words you would say; no lists, markdown, emoji or stage directions; numbers as said |
| `kit/speech.md` | `SPEECH_SECTION=0` | Our fine-tuned model was trained with this section in its prompt; turn it on with that model if you want its trained manner |
| size note | `SIZE_NOTE=1` | After each caller line, one note on how long to answer (a seeded draw over four lengths). No note on a goodbye, a hang-up threat, rudeness or a request |
| hello note | `HELLO_NOTE=1` | The agent speaks first: one short greeting, as your prompt says it is |
| goodbye note | `GOODBYE_NOTE=1` | When the caller says goodbye: say goodbye back, one line |
| silence prompts | `SILENCE_NUDGE_S=8` | After that many seconds of quiet: first the model decides whose word is next (carry on in one line, or check they are still with it); if still quiet, it asks if they are there; then it says it cannot hear them, call back, bye, and the call ends. Starts over when the caller speaks. `0` turns it off |

The size and goodbye notes go in as a system message right after the caller's line, for that turn only. They never stay in the history. The text of each note is in `kit/helpers.py`.

## Tests

`uv run pytest -q`. They need no network and no models.

## Licences

This repo is Apache-2.0 (`LICENSE`). The parts it installs or calls have their own licences, listed in `THIRD-PARTY.md`. Note that LiveKit's turn-detector model may only be used with LiveKit Agents.
