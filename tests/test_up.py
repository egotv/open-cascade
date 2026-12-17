"""./up.sh's choices (kit.helpers.plan, pick_weights) and its first steps before anything downloads."""
import os, shutil, subprocess
from pathlib import Path

import pytest
from kit.helpers import HOSTED, pick_weights, plan

REPO = Path(__file__).parent.parent
HOSTED_ONLY = {"STT_PROVIDER": "deepgram", "TTS_PROVIDER": "cartesia", "DEEPGRAM_API_KEY": "k", "CARTESIA_API_KEY": "k"}


@pytest.mark.parametrize("engine, mem, gpu, speech, want", [
    ("mlx", 256, 0, True, "mlx-6bit"), ("mlx", 64, 0, True, "mlx-6bit"), ("mlx", 48, 0, True, "mlx-4bit"),
    ("mlx", 36, 0, False, "mlx-4bit"), ("mlx", 36, 0, True, None), ("mlx", 24, 0, False, None),
    ("cuda", 0, 80, True, "merged"), ("cuda", 0, 45, True, "merged"), ("cuda", 0, 24, False, "W4A16"),
    ("cuda", 0, 24, True, None), ("cuda", 0, 16, False, None), (None, 16, 0, False, None),
])
def test_pick_weights(engine, mem, gpu, speech, want):
    key, why, _ = pick_weights(engine, mem, gpu, speech)
    assert key == want and why


def test_pick_sets_card_limits():
    assert pick_weights("cuda", 0, 45, True)[2] == {"MAX_LEN": "2000"}
    assert pick_weights("cuda", 0, 24, False)[2] == {"GPU_MEM": "0.95"}


def test_set_weights_win_and_the_disk_is_checked(tmp_path):
    weights, lines, _, stop = plan({"MODEL_WEIGHTS": str(tmp_path)}, "mlx", 16, 0, 10, lambda r: True)
    assert weights == str(tmp_path) and stop is None  # a local folder, all speech cached: nothing to download
    _, lines, _, stop = plan({"MODEL_WEIGHTS": "org/m"}, "mlx", 256, 0, 3, lambda r: False)
    assert "Not enough disk" in stop and "org/m (size not known here)" in lines[-1]


def test_blank_weights_pick_a_build():
    weights, lines, _, stop = plan({}, "mlx", 64, 0, 500, lambda r: False)
    assert weights == "ego-ai/Gemma-4-31B-Persona-Voice-mlx-6bit" and stop is None and "24.9 GB" in lines[-1]
    _, _, exports, _ = plan({"MAX_LEN": "4000"}, "cuda", 0, 45, 500, lambda r: False)
    assert exports == {}  # a setting already made is kept


def test_no_local_route_says_what_to_do():
    assert plan({}, None, 16, 0, 500, lambda r: False)[3].endswith(HOSTED)
    remote = {**HOSTED_ONLY, "MODEL_BASE_URL": "https://api.example.com/v1"}
    assert plan(remote, None, 8, 0, 1, lambda r: False) == ("", [], {}, None)  # everything hosted: runs anywhere
    assert "TTS_PROVIDER=cartesia" in plan({}, "mlx", 36, 0, 500, lambda r: False)[3]


def test_preset_voice_downloads_qwen():
    _, lines, _, _ = plan({"MODEL_BASE_URL": "http://x/v1", "TTS_VOICE": "aiden"}, "mlx", 16, 0, 500, lambda r: False)
    assert "Qwen3-TTS" in lines[0] and "Qwen3-ASR-0.6B-8bit" in lines[0] and "Breeze" not in lines[0]


def test_plan_stt_model_variants_and_cpu_parakeet_fallback():
    _, lines_mlx, _, stop = plan({"MODEL_BASE_URL": "http://x/v1", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"},
                                 "mlx", 16, 0, 500, lambda r: False)
    assert stop is None and "mlx-community/Qwen3-ASR-0.6B-8bit (1.01 GB)" in lines_mlx[0]
    _, lines_17, _, stop = plan({"MODEL_BASE_URL": "http://x/v1", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k",
                                 "STT_MODEL": "1.7b"}, "cuda", 0, 48, 500, lambda r: False)
    assert stop is None and "Qwen/Qwen3-ASR-1.7B (4.7 GB)" in lines_17[0]
    # CPU-only host with hosted LLM + hosted TTS can opt into Parakeet CPU fallback
    _, lines_cpu, _, stop = plan({"MODEL_BASE_URL": "https://api.example.com/v1", "TTS_PROVIDER": "cartesia",
                                  "CARTESIA_API_KEY": "k", "STT_MODEL": "parakeet"}, None, 16, 0, 500, lambda r: False)
    assert stop is None and "istupakov/parakeet-tdt-0.6b-v3-onnx (0.67 GB)" in lines_cpu[0]


def up(tmp_path, env, stdin=subprocess.DEVNULL):
    """./up.sh in a copy of the repo, with a PATH that has no uv"""
    for f in ("up.sh", ".env.example"):
        shutil.copy(REPO / f, tmp_path)
    shutil.copytree(REPO / "serve" / "voices", tmp_path / "serve" / "voices", dirs_exist_ok=True)
    return subprocess.run(["bash", "up.sh"], cwd=tmp_path, stdin=stdin, capture_output=True, text=True, timeout=30,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **env})


def accepted(tmp_path):
    return [l for l in (tmp_path / ".env").read_text().splitlines() if l.startswith("ACCEPT_LICENCES=")][-1].split("=")[1]


NO_UV = pytest.mark.skipif(bool(shutil.which("uv", path="/usr/bin:/bin")), reason="uv in /usr/bin")
BREEZE, TURN, PARAKEET, MODEL, HOSTED_LINE = ("Breeze TTS 2 weights", "The turn detector", "NVIDIA Parakeet", "The call model",
                                              "A hosted service")


@NO_UV
def test_up_asks_once_and_installs_nothing_unasked(tmp_path):
    r = up(tmp_path, {})
    assert r.returncode == 2 and "ACCEPT_LICENCES=1 ./up.sh" in r.stdout and BREEZE in r.stdout
    assert accepted(tmp_path) == ""  # nothing accepted for them
    r = up(tmp_path, {"ACCEPT_LICENCES": "1", "NO_INSTALL": "1"})
    assert r.returncode == 1 and "curl -LsSf https://astral.sh/uv/install.sh | sh" in r.stdout
    assert accepted(tmp_path) == "breeze,model,turn-detector"
    r = up(tmp_path, {"NO_INSTALL": "1"})
    assert "Licences." not in r.stdout and "uv not found" in r.stdout  # asked once


@NO_UV
@pytest.mark.parametrize("env, shown, hidden", [
    ({}, (BREEZE, TURN, MODEL), (PARAKEET, HOSTED_LINE)),
    ({"STT_MODEL": "parakeet"}, (BREEZE, TURN, PARAKEET, MODEL), (HOSTED_LINE,)),
    ({"TTS_VOICE": "aiden"}, (TURN, MODEL), (BREEZE, PARAKEET, HOSTED_LINE)),
    ({"STT_PROVIDER": "deepgram", "TTS_PROVIDER": "cartesia"}, (TURN, MODEL, HOSTED_LINE), (BREEZE, PARAKEET)),
    ({"MODEL_BASE_URL": "https://api.example.com/v1"}, (BREEZE, TURN, HOSTED_LINE), (MODEL, PARAKEET)),
    ({"MODEL_BASE_URL": "http://127.0.0.1:8090/v1"}, (BREEZE, TURN, MODEL), (HOSTED_LINE, PARAKEET)),  # llama-server here
])
def test_notice_lists_only_what_this_setup_uses(tmp_path, env, shown, hidden):
    out = up(tmp_path, env).stdout
    assert all(t in out for t in shown) and not any(t in out for t in hidden), out
    assert ("use the local voice aiden" in out) == (BREEZE in out)  # the aiden choice only when Breeze is asked about


@NO_UV
def test_a_part_added_later_is_asked_for_alone(tmp_path):
    up(tmp_path, {"TTS_VOICE": "aiden", "ACCEPT_LICENCES": "1", "NO_INSTALL": "1"})
    assert accepted(tmp_path) == "model,turn-detector"
    r = up(tmp_path, {"NO_INSTALL": "1"})  # back to the default voice, Breeze TTS 2
    assert r.returncode == 2 and BREEZE in r.stdout and not any(t in r.stdout for t in (TURN, PARAKEET, MODEL))
    r2 = up(tmp_path, {"TTS_VOICE": "aiden", "STT_MODEL": "parakeet", "NO_INSTALL": "1"})  # opt into Parakeet CPU fallback
    assert r2.returncode == 2 and PARAKEET in r2.stdout and not any(t in r2.stdout for t in (BREEZE, TURN, MODEL))


@NO_UV
@pytest.mark.parametrize("answer, voice", [("q", None), ("a", "aiden"), ("y", None)])
def test_up_answers_in_a_terminal(tmp_path, answer, voice):
    master, slave = os.openpty()  # the notice is asked only in a terminal
    os.write(master, (answer + "\n").encode())
    r = up(tmp_path, {"NO_INSTALL": "1"}, stdin=slave)
    os.close(master), os.close(slave)
    env = (tmp_path / ".env").read_text()
    assert r.returncode == 1 and accepted(tmp_path) == {"q": "", "a": "model,turn-detector",
                                                         "y": "breeze,model,turn-detector"}[answer]
    assert ("\nTTS_VOICE=aiden\n" in env) == (voice == "aiden")
    assert ("Nothing was downloaded" in r.stdout) == (answer == "q")


def test_the_plan_step_is_valid_python_and_reads_only_this_folders_env():
    """up.sh's `uv run python -c '...'` block: a stray ' in it ends the shell quote early (10 Dec: a comment broke it)"""
    import re
    code = re.search(r"plan=\$\(.*?python -c '(.*?)'\)\n", (REPO / "up.sh").read_text(), re.S)[1]
    assert "'" not in code  # inside a single-quoted shell string a ' ends it: the rest would run as shell
    compile(code, "up.sh plan", "exec")
    assert 'load_dotenv(".env")' in code
