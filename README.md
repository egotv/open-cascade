# open-cascade

A small voice server. You call it from a browser and talk with a call model served at any OpenAI-compatible endpoint. Speech to text, the voice, the model host and the room server are all plug-ins chosen in `.env`. You bring your own accounts and licences for each.

```
browser (mic, speaker)
   |  WebRTC
room server (LiveKit: local or LiveKit Cloud)
   |
agent.py:  VAD -> turn detector -> speech to text -> the model (/v1/chat/completions) -> text to speech
                                                         ^ prompt kit (kit/): character, speech section, per-turn notes
```

## Quick start with docker

1. `cp .env.example .env`
2. In `.env`, set `MODEL_BASE_URL` (see "Getting a model endpoint"), `DEEPGRAM_API_KEY` and `CARTESIA_API_KEY` (or pick other providers).
   A model server on the same machine is `http://host.docker.internal:<port>/v1` from inside docker.
3. `docker compose up`
4. Open http://localhost:8080 and press Call. Headphones help.

This runs three containers: `livekit` (a dev room server with the keys from `.env`), `agent`, and `web` (the page and its token).
To call from another machine, set `LIVEKIT_NODE_IP` to this machine's address and `LIVEKIT_PUBLIC_URL=ws://<address>:7880` in `.env`. Browsers allow the microphone only on `localhost` or `https`.

## Quick start without docker

You need [uv](https://docs.astral.sh/uv/) and `livekit-server` (`brew install livekit`, or the install script at https://docs.livekit.io/home/self-hosting/local/).

1. `cp .env.example .env` and fill it in as above. Keep `LIVEKIT_URL=ws://127.0.0.1:7880`, `LIVEKIT_API_KEY=devkey`, `LIVEKIT_API_SECRET=secret`.
2. `uv sync`
3. Terminal 1: `livekit-server --dev` (dev keys `devkey` / `secret`, listens on 127.0.0.1:7880).
4. Terminal 2: `uv run agent.py dev`
5. Terminal 3: `uv run web/server.py`
6. Open http://127.0.0.1:8080 and press Call.

## LiveKit Cloud instead of a local room server

Create a project at https://cloud.livekit.io. Put its URL (`wss://<project>.livekit.cloud`), API key and secret in `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`. Then skip the room server: without docker, run steps 4 and 5 only; with docker, run `docker compose up agent web` and set `LIVEKIT_PUBLIC_URL` to the same `wss://` URL.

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

- **vLLM (NVIDIA):** `sh serve/vllm.sh <adapter folder>` serves `google/gemma-4-31B-it` with the call adapter as model `call` on port 8000. Then `MODEL_BASE_URL=http://<host>:8000/v1`, `MODEL_NAME=call`. The script's header says how to fit one GPU.
- **MLX (Apple Silicon):** merge the adapter into the base and convert it with mlx-lm, then `sh serve/mlx/start.sh <model folder>` serves it on port 8201. `serve/mlx/mlxserve.py` is mlx_lm.server with its prompt cache patched: each turn ends with a note after the caller's line, and stock mlx_lm.server then re-reads the whole prompt every turn.
- **Anything else** that speaks the OpenAI chat API: point `MODEL_BASE_URL` at it. Set `MODEL_EXTRA_BODY={}` if it rejects unknown fields.

## MODEL_WEIGHTS

Hugging Face repo: to be published.

## The prompt kit

`kit/` holds the prompt and the per-turn notes. Each part has a switch in `.env`.

| part | switch | what |
|---|---|---|
| `kit/character.md` | `CHARACTER_FILE` | An example character, Juno. Write your own and point `CHARACTER_FILE` at it |
| `kit/speech.md` | `SPEECH_SECTION=1` | How the character sounds on a call: the speech section the model was trained with, verbatim |
| size note | `SIZE_NOTE=1` | After each caller line, one note on how long to answer (a seeded draw over four lengths). No note on a goodbye, a hang-up threat, rudeness or a request |
| hello note | `HELLO_NOTE=1` | The character speaks first |
| goodbye note | `GOODBYE_NOTE=1` | When the caller says goodbye: say goodbye back, one line |
| bad-news note | `BAD_NEWS_NOTE=0` | Adds "no laugh, be on their side first" to every size note |
| silence nudge | `SILENCE_NUDGE_S=8`, `SILENCE_NUDGE_MAX=2` | After that many seconds of quiet, the character asks if they are there; at most that many times until the caller speaks. `0` turns it off |

The notes go in as a system message right after the caller's line, for that turn only. They never stay in the history. The text of each note is in `kit/helpers.py`.

## Tests

`uv run pytest -q`. They need no network and no models.

## Licences

This repo is Apache-2.0 (`LICENSE`). The parts it installs or calls have their own licences, listed in `THIRD-PARTY.md`. Note that LiveKit's turn-detector model may only be used with LiveKit Agents.
