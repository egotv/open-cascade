#!/bin/bash
# One command: the model server (if MODEL_WEIGHTS is set and MODEL_BASE_URL is blank or a local default), the room server
# (if LIVEKIT_URL is local), the agent and the page. Logs in logs/. Ctrl-C stops everything this script started, and nothing else.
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
# (the shell environment wins over .env); the four values this script needs come back shell-quoted.
eval "$(uv run python -c 'import os, shlex; from dotenv import load_dotenv; load_dotenv(); from kit.helpers import config
config(os.environ)
for k in ("MODEL_WEIGHTS", "MODEL_BASE_URL", "LIVEKIT_URL", "WEB_PORT"): print(k.lower() + "=" + shlex.quote(os.environ.get(k, "").strip()))')"

weights=$model_weights
case "$model_base_url" in "" | http://127.0.0.1:8000/v1 | http://127.0.0.1:8201/v1) local_model=1 ;; *) local_model= ;; esac
if [ -n "$weights" ] && [ -n "$local_model" ]; then
  if [ "$(uname -s)-$(uname -m)" = Darwin-arm64 ]; then
    start model sh serve/mlx/start.sh "$weights" 8201
    export MODEL_BASE_URL=http://127.0.0.1:8201/v1 MODEL_NAME=default_model
  elif command -v nvidia-smi >/dev/null; then
    start model sh serve/vllm.sh "$weights" 8000
    export MODEL_BASE_URL=http://127.0.0.1:8000/v1 MODEL_NAME=call
  else
    echo "MODEL_WEIGHTS is set, but this is neither an Apple Silicon Mac nor a machine with nvidia-smi."
    echo "Serve the model elsewhere and set MODEL_BASE_URL in .env."
    exit 1
  fi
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

case "$livekit_url" in
  "" | ws://127.0.0.1* | ws://localhost*)
    command -v livekit-server >/dev/null || { echo "livekit-server not found: brew install livekit"; exit 1; }
    start livekit livekit-server --dev ;;
esac
start agent uv run agent.py dev
start web uv run web/server.py
echo
echo "open http://127.0.0.1:${web_port:-8080}, paste a prompt and press Call. Ctrl-C stops everything."
while sleep 2; do  # one stopped: stop all
  for p in $pids; do kill -0 "$p" 2>/dev/null || { echo "a process stopped: see logs/"; exit 1; }; done
done
