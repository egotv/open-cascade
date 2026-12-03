#!/bin/bash
# One command: the model server (if MODEL_WEIGHTS is set and MODEL_BASE_URL is blank or a local default), the local speech
# server (if STT_PROVIDER or TTS_PROVIDER is local), the room server (if LIVEKIT_URL is local), the agent and the page. Logs in logs/. Ctrl-C stops everything this script started, and nothing else.
set -eu
cd "$(dirname "$0")"
[ -f .env ] || { echo "No .env: cp .env.example .env and fill it in."; exit 1; }
mkdir -p logs
pids=""
stop() { trap - EXIT INT TERM; for p in $pids; do kill -TERM -- "-$p" 2>/dev/null || true; done; wait 2>/dev/null; }
trap stop EXIT
trap exit INT TERM
# each process started gets its own process group (set -m around the &), so stop() takes its children too
start() {
  name=$1; shift; echo "starting $name (logs/$name.log)"
  set -m; "$@" </dev/null >"logs/$name.log" 2>&1 & pids="$pids $!"; set +m
}

# settings and keys first: fail now, not after a long model download. .env is read by python-dotenv, as the agent reads it
# (the shell environment wins over .env); the values this script needs come back shell-quoted.
eval "$(uv run python -c 'import os, platform, shlex, shutil; from dotenv import load_dotenv; load_dotenv()
from kit.helpers import config, platform as pick
cfg = config(os.environ)
for k in ("MODEL_WEIGHTS", "MODEL_BASE_URL", "LIVEKIT_URL", "WEB_PORT"): print(k.lower() + "=" + shlex.quote(os.environ.get(k, "").strip()))
for k in ("STT_PROVIDER", "TTS_PROVIDER", "TTS_MODEL", "TTS_VOICE"): print(k.lower() + "=" + shlex.quote(cfg[k]))
for k in ("TP", "GPU_MEM", "MAX_LEN", "ADAPTER", "HOST"):  # serve/vllm.sh reads these from the environment
    if os.environ.get(k): print("export " + k + "=" + shlex.quote(os.environ[k]))
print("engine=" + (pick(platform.system(), platform.machine(), bool(shutil.which("nvidia-smi"))) or ""))')"

weights=$model_weights
case "$model_base_url" in "" | http://127.0.0.1:8000/v1 | http://127.0.0.1:8201/v1) local_model=1 ;; *) local_model= ;; esac
if [ -n "$weights" ] && [ -n "$local_model" ]; then
  case "$engine" in
    mlx) start model sh serve/mlx/start.sh "$weights" 8201
      export MODEL_BASE_URL=http://127.0.0.1:8201/v1 MODEL_NAME=default_model ;;
    cuda) start model sh serve/vllm.sh "$weights" 8000
      export MODEL_BASE_URL=http://127.0.0.1:8000/v1 MODEL_NAME=call ;;
    *) echo "MODEL_WEIGHTS is set, but this is neither an Apple Silicon Mac nor a machine with nvidia-smi."
      echo "Serve the model elsewhere and set MODEL_BASE_URL in .env."
      exit 1 ;;
  esac
  # ready = it answers a 1-token chat (mlx_lm.server lists /v1/models before the weights are loaded)
  echo "waiting for the model: the first start downloads and loads the weights, which takes minutes"
  t0=$SECONDS
  until curl -sf -m 10 "$MODEL_BASE_URL/chat/completions" -H "Content-Type: application/json" \
      -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" >/dev/null; do
    kill -0 "${pids##* }" 2>/dev/null || { echo "the model server stopped: see logs/model.log"; exit 1; }
    echo "  $((SECONDS - t0)) s: $(tail -c 300 logs/model.log | tr '\r' '\n' | grep . | tail -1 | cut -c1-120)"
    sleep 10
  done
  echo "model ready after $((SECONDS - t0)) s"
fi

# local speech to text and voice: one server (serve/speech.py) on 8301 for whichever of the two is local
set --
[ "$stt_provider" = local ] && set -- --stt
[ "$tts_provider" = local ] && set -- "$@" --tts "$tts_model" --voice "$tts_voice"
if [ $# -gt 0 ]; then
  [ -n "$engine" ] || { echo "STT_PROVIDER or TTS_PROVIDER is local, but this is neither an Apple Silicon Mac nor a machine"
    echo "with nvidia-smi. Pick hosted providers in .env (see README, Choosing providers)."; exit 1; }
  start speech sh serve/speech.sh "$engine" "$@"
  echo "waiting for local speech: the first start downloads about 4 GB"
  t0=$SECONDS
  until curl -sf -m 5 http://127.0.0.1:8301/health >/dev/null; do
    kill -0 "${pids##* }" 2>/dev/null || { echo "the speech server stopped: see logs/speech.log"; exit 1; }
    echo "  $((SECONDS - t0)) s: $(tail -c 300 logs/speech.log | tr '\r' '\n' | grep . | tail -1 | cut -c1-120)"
    sleep 10
  done
  echo "speech ready after $((SECONDS - t0)) s"
fi

case "$livekit_url" in
  "" | ws://127.0.0.1* | ws://localhost*)
    command -v livekit-server >/dev/null || { echo "livekit-server not found. Mac: brew install livekit."
      echo "Linux: curl -sSL https://get.livekit.io | bash"; exit 1; }
    start livekit livekit-server --dev ;;
esac
start agent uv run agent.py dev
start web uv run web/server.py
echo
echo "open http://127.0.0.1:${web_port:-8080}, paste a prompt and press Call. Ctrl-C stops everything."
while sleep 2; do  # one stopped: stop all
  for p in $pids; do kill -0 "$p" 2>/dev/null || { echo "a process stopped: see logs/"; exit 1; }; done
done
