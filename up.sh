#!/bin/bash
# One command, from a fresh clone: ./up.sh. It makes .env from .env.example, shows the licence notice once, installs uv and
# livekit-server if missing (NO_INSTALL=1: print the command and stop instead), picks the model build for this computer
# when MODEL_WEIGHTS is blank, checks disk before any download, then starts the model server (if MODEL_BASE_URL is blank or a
# local default), the local speech server (if STT_PROVIDER or TTS_PROVIDER is local), the room server (if LIVEKIT_URL is
# local), the agent and the page. Running it again skips what is done. Logs in logs/. Ctrl-C stops everything this script
# started, and nothing else. For scripts and AI agents: ACCEPT_LICENCES=1 ./up.sh, only after the user has read the notice.
set -eu
cd "$(dirname "$0")"
# where the uv and LiveKit installers put their programs, so a second run finds what the first installed
export PATH="${UV_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}:$HOME/.local/bin:$PATH"
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*)
  echo "On Windows, run this in WSL2 (https://learn.microsoft.com/windows/wsl/install): in an Ubuntu terminal, clone the"
  echo "repo there and run ./up.sh. With an NVIDIA card and its Windows driver, the GPU works inside WSL2."; exit 1 ;;
esac
[ -f .env ] || { cp .env.example .env; echo "made .env from .env.example"; }
setenv() {  # setenv KEY VALUE: set one line in .env (replace it, or add it)
  awk -v k="$1" -v v="$2" 'BEGIN {done = 0} $0 ~ "^[[:space:]]*(export[[:space:]]+)?" k "[[:space:]]*=" {print k "=" v; done = 1; next} {print} END {if (!done) print k "=" v}' \
    .env > .env.tmp && mv .env.tmp .env
}
need() {  # need NAME "COMMAND": install NAME with its maker's installer, or with NO_INSTALL=1 print the command and stop
  echo "$1 not found. Installing it with: $2"
  [ -z "${NO_INSTALL:-}" ] || { echo "NO_INSTALL is set: run that command yourself, then ./up.sh again."; exit 1; }
  bash -c "$2"
}

# licence notice, before anything downloads (the .venv brings the turn detector): only the parts this setup downloads or
# runs, and only those not accepted before. Accepted parts are kept in .env (ACCEPT_LICENCES=breeze,model,...; 1 there =
# every part). ACCEPT_LICENCES=1 ./up.sh answers yes for scripts. Settings: the shell environment wins over .env, as for the agent.
trim() { printf '%s' "$1" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }
dotenv_get() {  # dotenv_get KEY: its value from .env, normalized like python-dotenv + kit.helpers.config
  awk -v k="$1" '
    { sub(/\r$/, "") }
    {
      line = $0
      sub(/^[[:space:]]*/, "", line)
      if (line ~ /^export[[:space:]]+/) sub(/^export[[:space:]]+/, "", line)
      if (index(line, k) != 1) next
      rest = substr(line, length(k) + 1)
      if (rest !~ /^[[:space:]]*=/) next
      sub(/^[[:space:]]*=[[:space:]]*/, "", rest)
      val = rest; found = 1
    }
    END {
      if (!found) exit
      if (substr(val, 1, 1) == "\"" && match(val, /^"([^"\\]|\\.)*"([[:space:]]*(#.*)?)?$/)) {
        match(val, /^"([^"\\]|\\.)*"/)
        val = substr(val, 2, RLENGTH - 2)
      } else if (substr(val, 1, 1) == "\047" && match(val, /^\047[^\047]*\047([[:space:]]*(#.*)?)?$/)) {
        match(val, /^\047[^\047]*\047/)
        val = substr(val, 2, RLENGTH - 2)
      } else {
        sub(/[[:space:]]+#.*$/, "", val)
      }
      sub(/^[[:space:]]+/, "", val); sub(/[[:space:]]+$/, "", val)
      print val
    }
  ' .env
}
get() {  # get KEY: its value from the environment (if set), else from .env
  local is_set v
  eval "is_set=\${$1+set} v=\${$1:-}"
  if [ -n "$is_set" ]; then
    trim "$v"; printf '\n'
    return
  fi
  dotenv_get "$1"
}
has_licence() {  # has_licence PART ACCEPTED: 0 when PART (or 1) is in comma-separated ACCEPTED
  local acc
  acc=$(printf '%s' "$2" | tr -d '[:space:]')
  case ",$acc," in (*,1,* | *,"$1",*) return 0 ;; esac
  return 1
}
system=$(uname -s) machine=$(uname -m)
mem=$(sysctl -n hw.memsize 2>/dev/null || /usr/sbin/sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo 2>/dev/null || echo 0)
[ -n "$mem" ] || mem=0
gpu=0 gpu_count=0
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
  gpu_count=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | grep -c '[0-9]' || true)
fi
[ -n "$gpu" ] || gpu=0
[ -n "$gpu_count" ] || gpu_count=0
eff_gpu_count=$gpu_count
if [ "${CUDA_VISIBLE_DEVICES+set}" = set ]; then
  cvd=$(trim "${CUDA_VISIBLE_DEVICES:-}")
  case "$cvd" in
    "" | -1 | none | NoDevFiles) eff_gpu_count=0; gpu=0 ;;
    *) vis_count=$(printf '%s' "$cvd" | tr ',' '\n' | grep -c '[^[:space:]]' || true)
       [ "$vis_count" -lt "$eff_gpu_count" ] && eff_gpu_count=$vis_count ;;
  esac
fi
auto_drama3_hw() {
  if [ "$system" = Darwin ] && [ "$machine" = arm64 ]; then
    awk -v m="$mem" 'BEGIN { exit !(m / 1073741824 >= 96) }'
    return $?
  fi
  if [ "$gpu" -gt 0 ] && [ "$eff_gpu_count" -gt 0 ]; then
    local tp_val
    tp_val=$(get TP | tr -dc 0-9)
    [ -n "$tp_val" ] && [ "$tp_val" -ge 1 ] || tp_val=1
    awk -v g="$gpu" -v n="$eff_gpu_count" -v tp="$tp_val" 'BEGIN { gb = g / 1024; exit !(gb >= 135 || (n >= 2 && tp < n && gb >= 70)) }'
    return $?
  fi
  return 1
}
parts() {  # the parts with terms this setup uses
  echo turn-detector
  case "$(get STT_PROVIDER)" in
    "" | local)
      case "$(get STT_MODEL | tr A-Z a-z)" in parakeet | nemo-parakeet*) echo parakeet ;; esac ;;
    *) echo hosted ;;
  esac
  case "$(get TTS_PROVIDER)" in
    "" | local)
      voice=$(get TTS_VOICE | tr A-Z a-z)
      voice=${voice:-mika}
      tmodel=$(get TTS_MODEL | tr A-Z a-z)
      use_drama3=0
      case "$tmodel" in
        drama3 | drama-3 | fish-audio-drama-3 | drama3-4bit | drama3-8bit | drama3-bf16 | drama3-int4 | *drama-3* | *drama3*) use_drama3=1 ;;
        "") [ -f "serve/voices/$voice.wav" ] && auto_drama3_hw && use_drama3=1 ;;
      esac
      if [ "$use_drama3" = 1 ]; then
        echo drama3
        # mika.wav is BreezeBlue non-commercial output; supplying your own consented clip clears BreezeBlue's notice
        [ "$voice" = mika ] && [ -f "serve/voices/mika.wav" ] && echo breeze
      elif [ -f "serve/voices/$voice.wav" ]; then
        echo breeze
      else
        case "$tmodel" in *breeze*) echo breeze ;; esac
      fi ;;
    *) echo hosted ;;
  esac
  case "$(get MODEL_BASE_URL)" in "" | http://127.0.0.1[:/]* | http://localhost[:/]*) echo model ;; *) echo hosted ;; esac  # a server on this computer (llama-server too) runs the call model
  case "$(get LIVEKIT_URL)" in "" | ws://127.0.0.1* | ws://localhost*) ;; *) echo hosted ;; esac
}
line() {  # the notice line of one part, word for word as approved
  case $1 in
    breeze) cat <<'L' ;;
- The default voice: Breeze TTS 2 weights and the Mika clip made with them (serve/voices/mika.wav). BreezeBlue Research
  and Non-Commercial License 1.1: research and non-commercial use only, the audio it makes included; commercial use
  needs a separate written licence from BreezeBlue (https://breezeblue.ai). Its notice: "Breeze TTS 2 is licensed under
  the BreezeBlue Research and Non-Commercial License Agreement. Copyright (c) 2026 RESONIA, INC. All Rights Reserved."
L
    drama3) cat <<'L' ;;
- Fish Audio Drama 3 (Fish Audio Community License Agreement, Version 1.0 / FACL v1.0): royalty-free commercial use
  applies only while trailing 12-month aggregate gross revenue (Licensee and Affiliates) is under USD 500,000. Hosted
  TTS or voice-cloning API/SDK/SaaS offerings are prohibited regardless of revenue (except generating speech for your
  own product's characters or AI companion replies). Requires prominent "Built with Fish Audio" attribution, prior
  consent before cloning or imitating any identifiable real person, and prohibits distilling or training competing
  speech/audio models on Drama 3 or its outputs.
L
    turn-detector) cat <<'L' ;;
- The turn detector (LiveKit Model License): "you may use these LiveKit models freely but can only use them together
  with the LiveKit Agents framework. You cannot use the LiveKit models on a standalone basis or with any other
  frameworks." Nor may its outputs be used to improve other models.
L
    parakeet) echo "- Speech to text, NVIDIA Parakeet TDT 0.6B v3: CC-BY-4.0. Give credit to NVIDIA when you share it." ;;
    model) echo "- The call model (a Gemma 4 31B fine-tune), LiveKit, MLX or vLLM and the rest: Apache-2.0, MIT or BSD." ;;
    hosted) echo "- A hosted service you turn on in .env: that provider's terms." ;;
  esac
}
accepted=$(dotenv_get ACCEPT_LICENCES)  # from .env; 1 = every part
new=$(parts | sort -u | while read -r p; do has_licence "$p" "$accepted" || echo "$p"; done)
if [ -n "$new" ]; then
  echo
  echo "Licences. This repo's code is Apache-2.0. It downloads and runs parts that have their own licences (all of them in"
  echo "THIRD-PARTY.md). You accept a part's terms when you use that part:"
  echo
  for p in breeze drama3 turn-detector parakeet model hosted; do echo "$new" | grep -qx "$p" && line "$p"; done
  voice_terms=$(echo "$new" | grep -Ex 'breeze|drama3' || true)
  echo
  echo "  y  I accept these terms; go on"
  [ -n "$voice_terms" ] && echo "  a  use the local voice aiden instead (Qwen3-TTS, Apache-2.0); go on"
  echo "  q  quit"
  if [ "$(trim "${ACCEPT_LICENCES:-}")" = 1 ]; then answer=y
  elif [ -t 0 ]; then printf "> "; read -r answer
  else
    echo
    echo "No terminal to answer in. Once you have read these terms and accept them: ACCEPT_LICENCES=1 ./up.sh"
    [ -n "$voice_terms" ] && echo "(with the voice aiden instead: TTS_VOICE=aiden ACCEPT_LICENCES=1 ./up.sh). An AI agent asks its user first."
    [ -n "$voice_terms" ] || echo "An AI agent asks its user first."
    exit 2
  fi
  case "$answer" in
    y | Y | yes) ;;
    a | A) [ -n "$voice_terms" ] || { echo "Stopped. Nothing was downloaded."; exit 1; }
      setenv TTS_VOICE aiden; echo "TTS_VOICE=aiden set in .env"; export TTS_VOICE=aiden
      case "$(get TTS_MODEL | tr A-Z a-z)" in *breeze* | *drama-3* | *drama3*) setenv TTS_MODEL ""; export TTS_MODEL="" ;; esac ;;
    *) echo "Stopped. Nothing was downloaded."; exit 1 ;;
  esac
  # keep every part accepted so far; a part added later (say, back to the Breeze or Drama 3 voice) is asked for on its own
  kept=$( { echo "$accepted" | tr -d '[:space:]' | tr , '\n'; parts; } | grep . | sort -u | paste -sd , -)
  setenv ACCEPT_LICENCES "$kept"; echo "answer kept in .env (ACCEPT_LICENCES=$kept): asked again only for a part added later"
fi

command -v uv >/dev/null || need uv "curl -LsSf https://astral.sh/uv/install.sh | sh"

mkdir -p logs
pids=""
stop() { trap - EXIT INT TERM HUP; for p in $pids; do kill -TERM -- "-$p" 2>/dev/null || true; done; wait 2>/dev/null; }
trap stop EXIT
trap exit INT TERM HUP
# each process started gets its own process group (set -m around the &), so stop() takes its children too
start() {
  name=$1; shift; echo "starting $name (logs/$name.log)"
  set -m; "$@" </dev/null >"logs/$name.log" 2>&1 & pids="$pids $!"; set +m
}

# what runs here (kit/helpers.py, plan): settings, keys, the build for this machine, the disk for the downloads. Fail now,
# not after a long download. .env is read by python-dotenv, as the agent reads it (the shell environment wins over .env).
plan=$(MEM="$mem" GPU="$gpu" GPU_COUNT="$gpu_count" SYSTEM="$system" MACHINE="$machine" uv run python -c 'import os, shlex, shutil, sys
from pathlib import Path
from dotenv import load_dotenv; load_dotenv(".env")  # this folder only, never a parent folder
from kit.helpers import _effective_gpu_count, _parse_tp, config, is_breeze_model, is_drama3_model, is_local_bm_url, is_parakeet_stt, plan, platform, resolve_tts
e = os.environ
engine = platform(e["SYSTEM"], e["MACHINE"], e["GPU"] != "0") or ""
mem_gb, gpu_gb, gpu_count = int(e["MEM"]) / 2**30, int(e["GPU"]) / 1024, max(0, int(e["GPU_COUNT"] or "0"))
eff_gpus = _effective_gpu_count(e, gpu_count) if engine == "cuda" else 0
tp = _parse_tp(e) if engine == "cuda" else 1
hub = Path(e.get("HF_HUB_CACHE") or Path(e.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
cached = lambda repo: any((hub / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*/*"))
disk = next(p for p in (hub, *hub.parents) if p.exists())
try:
    weights, lines, exports, stop = plan(e, engine, mem_gb, gpu_gb, shutil.disk_usage(disk).free / 1e9, cached, gpu_count=gpu_count)
except ValueError as err:
    weights, lines, exports, stop = None, [], {}, str(err)
for line in lines: print("echo " + shlex.quote(line))
if stop: print("echo; echo " + shlex.quote(stop) + "; exit 1"); sys.exit()
cfg = config(e)
print("model_weights=" + shlex.quote(weights or "") + " engine=" + engine + " eff_gpus=" + str(eff_gpus))
for k in ("MODEL_BASE_URL", "LIVEKIT_URL", "WEB_PORT"): print(k.lower() + "=" + shlex.quote(e.get(k, "").strip()))
for k in ("STT_PROVIDER", "STT_MODEL", "TTS_PROVIDER", "TTS_VOICE"): print(k.lower() + "=" + shlex.quote(cfg[k]))
print("stt_is_parakeet=" + ("1" if cfg["STT_PROVIDER"] == "local" and is_parakeet_stt(cfg["STT_MODEL"]) else "0"))
tts_voice_l = (cfg["TTS_VOICE"] or "mika").lower()
tts_model_eff = cfg["TTS_MODEL"]
tts_is_drama3 = False
tts_is_breeze = False
if cfg["TTS_PROVIDER"] == "local":
    tts_kind, tts_repo, _ = resolve_tts(engine, cfg["TTS_MODEL"], tts_voice_l, mem_gb, gpu_gb, eff_gpus, tp=tp)
    tts_is_drama3 = tts_kind == "drama3"
    if tts_is_drama3:
        tts_model_eff = exports.get("TTS_MODEL", tts_repo)
        tts_is_breeze = tts_voice_l == "mika" and (Path("serve/voices") / "mika.wav").exists()
    else:
        tts_is_breeze = tts_kind == "breeze" or is_breeze_model(cfg["TTS_MODEL"])
print("tts_model=" + shlex.quote(tts_model_eff))
print("tts_is_drama3=" + ("1" if tts_is_drama3 else "0"))
print("tts_is_breeze=" + ("1" if tts_is_breeze else "0"))
print("bm_enabled=" + ("1" if cfg["BM_ENABLED"] else "0"))
print("bm_local=" + ("1" if (cfg["BM_ENABLED"] and is_local_bm_url(cfg["BM_URL"])) else "0"))
print("bm_sensor=" + shlex.quote(exports.get("BM_SENSOR", cfg["BM_SENSOR"])))
print("bm_port=" + shlex.quote(str(cfg["BM_PORT"])))
print("bm_url=" + shlex.quote(cfg["BM_URL"]))
for k, v in exports.items(): print("echo " + shlex.quote(f"{k}={v}") + "; export " + k + "=" + shlex.quote(v))
for k in ("TP", "GPU_MEM", "MAX_LEN", "ADAPTER", "HOST", "DRAMA3_URL", "DRAMA3_PORT", "DRAMA3_VENV", "DRAMA3_MEM_FRACTION", "DRAMA3_EXTRA_ARGS", "BM_VENV", "BM_LLM_URL", "BM_LLM_MODEL", "BM_API_KEY", "SMAUG_DIR", "SMAUG_DEVICE"):
    if e.get(k): print("export " + k + "=" + shlex.quote(e[k]))')
eval "$plan"

# Hard guard on the Python-resolved runtime config: even if .env used syntax python-dotenv expands differently from shell
# (e.g. variable interpolation), never download or launch a licensed part that was not accepted in ACCEPT_LICENCES.
runtime_parts() {
  echo turn-detector
  case "$stt_provider" in
    local) [ "${stt_is_parakeet:-0}" = 1 ] && echo parakeet ;;
    *) echo hosted ;;
  esac
  case "$tts_provider" in
    local)
      [ "${tts_is_drama3:-0}" = 1 ] && echo drama3
      [ "${tts_is_breeze:-0}" = 1 ] && echo breeze ;;
    *) echo hosted ;;
  esac
  case "$model_base_url" in "" | http://127.0.0.1[:/]* | http://localhost[:/]*) echo model ;; *) echo hosted ;; esac
  case "$livekit_url" in "" | ws://127.0.0.1* | ws://localhost*) ;; *) echo hosted ;; esac
}
env_accepted=$(trim "${ACCEPT_LICENCES:-}")
file_accepted=$(dotenv_get ACCEPT_LICENCES)
missing_licences=$(runtime_parts | sort -u | while read -r p; do
  has_licence "$p" "$env_accepted" || has_licence "$p" "$file_accepted" || echo "$p"
done | paste -sd , -)
if [ -n "$missing_licences" ]; then
  echo
  echo "Licence acceptance required for: $missing_licences (resolved from .env / environment)."
  echo "Read THIRD-PARTY.md, then accept the terms in ./up.sh or run: ACCEPT_LICENCES=1 ./up.sh"
  exit 2
fi

case "$livekit_url" in "" | ws://127.0.0.1* | ws://localhost*)  # before any model download: never fail an hour in
  if ! command -v livekit-server >/dev/null; then
    if [ "$system" = Darwin ]; then
      command -v brew >/dev/null || { echo "livekit-server not found. Install Homebrew (https://brew.sh), then ./up.sh again."; exit 1; }
      need livekit-server "brew install livekit"
    else
      mkdir -p "$HOME/.local/bin"
      need livekit-server "curl -sSL https://get.livekit.io | INSTALL_PATH=\"\$HOME/.local/bin\" bash"
    fi
  fi ;;
esac

weights=$model_weights
case "$model_base_url" in "" | http://127.0.0.1:8000/v1 | http://127.0.0.1:8201/v1) local_model=1 ;; *) local_model= ;; esac
if [ -n "$weights" ] && [ -n "$local_model" ]; then
  case "$engine" in
    mlx) start model sh serve/mlx/start.sh "$weights" 8201
      export MODEL_BASE_URL=http://127.0.0.1:8201/v1 MODEL_NAME=default_model ;;
    cuda) start model sh serve/vllm.sh "$weights" 8000
      export MODEL_BASE_URL=http://127.0.0.1:8000/v1 MODEL_NAME=call ;;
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
if [ "$tts_provider" = local ] && [ "${tts_is_drama3:-0}" = 1 ]; then
  export TTS_MODEL="$tts_model"
  if [ "$engine" = cuda ]; then
    if [ -n "${DRAMA3_URL:-}" ]; then
      echo "using configured DRAMA3_URL=$DRAMA3_URL"
    else
      drama3_port="${DRAMA3_PORT:-8302}"
      if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${eff_gpus:-0}" -ge 2 ] && [ "${TP:-1}" = 1 ] && [ -n "${local_model:-}" ]; then
        CUDA_VISIBLE_DEVICES=1 start drama3 sh serve/drama3.sh "$tts_model" "$drama3_port"
      else
        start drama3 sh serve/drama3.sh "$tts_model" "$drama3_port"
      fi
      export DRAMA3_URL="http://127.0.0.1:$drama3_port"
      echo "waiting for Fish Audio Drama 3: first start downloads weights and compiles CUDA graphs"
      t0=$SECONDS
      until curl -sf -m 5 "$DRAMA3_URL/health" >/dev/null; do
        kill -0 "${pids##* }" 2>/dev/null || { echo "the Drama 3 server stopped: see logs/drama3.log"; exit 1; }
        echo "  $((SECONDS - t0)) s: $(tail -c 300 logs/drama3.log | tr '\r' '\n' | grep . | tail -1 | cut -c1-120)"
        sleep 10
      done
      echo "Drama 3 ready after $((SECONDS - t0)) s"
    fi
  fi
fi
set --
[ "$stt_provider" = local ] && set -- --stt "$stt_model"
[ "$tts_provider" = local ] && set -- "$@" --tts "$tts_model" --voice "$tts_voice"
if [ $# -gt 0 ]; then
  start speech sh serve/speech.sh "${engine:-cpu}" "$@"
  echo "waiting for local speech: the first start downloads the local speech models"
  t0=$SECONDS
  until curl -sf -m 5 http://127.0.0.1:8301/health >/dev/null; do
    kill -0 "${pids##* }" 2>/dev/null || { echo "the speech server stopped: see logs/speech.log"; exit 1; }
    echo "  $((SECONDS - t0)) s: $(tail -c 300 logs/speech.log | tr '\r' '\n' | grep . | tail -1 | cut -c1-120)"
    sleep 10
  done
  echo "speech ready after $((SECONDS - t0)) s"
fi

if [ "${bm_enabled:-0}" = 1 ] && [ "${bm_local:-0}" = 1 ]; then
  export BM_PORT="${bm_port:-8303}"
  export BM_SENSOR="${bm_sensor:-off}"
  export BM_URL="http://127.0.0.1:${BM_PORT}/v0/pre_steer"
  start bm sh serve/bm.sh
  echo "waiting for Behaviour Model v3.5.1 (BM_SENSOR=$BM_SENSOR, port $BM_PORT)"
  t0=$SECONDS
  until curl -sf -m 5 "http://127.0.0.1:${BM_PORT}/health" >/dev/null; do
    kill -0 "${pids##* }" 2>/dev/null || { echo "the BM server stopped: see logs/bm.log"; exit 1; }
    echo "  $((SECONDS - t0)) s: $(tail -c 300 logs/bm.log | tr '\r' '\n' | grep . | tail -1 | cut -c1-120)"
    sleep 5
  done
  echo "BM ready after $((SECONDS - t0)) s"
fi

case "$livekit_url" in
  "" | ws://127.0.0.1* | ws://localhost*)
    start livekit livekit-server --dev ;;
esac
start agent uv run agent.py dev
start web uv run web/server.py
echo
echo "open http://127.0.0.1:${web_port:-8080}, paste a prompt and press Call. Ctrl-C stops everything."
while sleep 2; do  # one stopped: stop all
  for p in $pids; do kill -0 "$p" 2>/dev/null || { echo "a process stopped: see logs/"; exit 1; }; done
done
