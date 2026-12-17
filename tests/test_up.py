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
    _, _, exports, stop = plan({"MAX_LEN": "4000", "STT_MODEL": "parakeet"}, "cuda", 0, 45, 500, lambda r: False)
    assert stop is None and exports == {}  # a setting already made is kept
    assert "STT_MODEL=parakeet" in plan({"MAX_LEN": "4000"}, "cuda", 0, 45, 500, lambda r: False)[3]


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


@NO_UV
@pytest.mark.parametrize("env_line", [
    "STT_MODEL = parakeet",
    "STT_MODEL=parakeet  ",
    'STT_MODEL="parakeet"',
    'STT_MODEL="parakeet"  # comment with "quotes"',
    "export STT_MODEL = 'parakeet' # comment",
    "  export   STT_MODEL =  NEMO-PARAKEET-TDT-0.6B-V3  ",
])
def test_up_dotenv_parakeet_variants_never_skip_licence_notice(tmp_path, env_line):
    """Whitespace, quotes, export prefixes, and inline comments in .env must still trigger the Parakeet licence notice."""
    (tmp_path / ".env").write_text(f"ACCEPT_LICENCES=breeze,model,turn-detector\n{env_line}\n")
    r = up(tmp_path, {"NO_INSTALL": "1"})
    assert r.returncode == 2 and PARAKEET in r.stdout, r.stdout + r.stderr


@NO_UV
def test_up_env_override_parakeet_shows_licence_notice(tmp_path):
    """Shell env STT_MODEL=parakeet overrides .env and triggers the Parakeet notice even with surrounding spaces."""
    (tmp_path / ".env").write_text("ACCEPT_LICENCES=breeze,model,turn-detector\nSTT_MODEL=0.6b\n")
    for val in ("parakeet", "  parakeet  "):
        r = up(tmp_path, {"STT_MODEL": val, "NO_INSTALL": "1"})
        assert r.returncode == 2 and PARAKEET in r.stdout, r.stdout + r.stderr


@NO_UV
def test_up_breeze_tts_model_override_with_preset_voice_requires_breeze_licence(tmp_path):
    """TTS_VOICE=aiden + TTS_MODEL=*Breeze* still requires Breeze licence acceptance (cannot bypass via preset voice)."""
    (tmp_path / ".env").write_text(
        "ACCEPT_LICENCES=model,turn-detector\n"
        "TTS_VOICE=aiden\n"
        "TTS_MODEL=mlx-community/Breeze-TTS-2-mlx-8bit\n"
    )
    r = up(tmp_path, {"NO_INSTALL": "1"})
    assert r.returncode == 2 and BREEZE in r.stdout, r.stdout + r.stderr


def test_up_runtime_licence_guard_blocks_dotenv_interpolation_bypass(tmp_path):
    """Hard guard after eval "$plan" catches even python-dotenv interpolation that shell parsing cannot see."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        pytest.skip("uv not installed")
    for f in ("up.sh", ".env.example", "pyproject.toml", "uv.lock"):
        if (REPO / f).exists():
            shutil.copy(REPO / f, tmp_path)
    shutil.copytree(REPO / "kit", tmp_path / "kit")
    shutil.copytree(REPO / "serve" / "voices", tmp_path / "serve" / "voices", dirs_exist_ok=True)
    # Reuse the repo's venv so uv run python needs zero network
    os.symlink(REPO / ".venv", tmp_path / ".venv")
    # Shell sees literal ${PARA}, while python-dotenv resolves STT_MODEL=parakeet
    (tmp_path / ".env").write_text(
        "ACCEPT_LICENCES=hosted,turn-detector\n"
        "MODEL_BASE_URL=https://api.example.com/v1\n"
        "TTS_PROVIDER=cartesia\n"
        "CARTESIA_API_KEY=k\n"
        "PARA=parakeet\n"
        "STT_MODEL=${PARA}\n"
    )
    r = subprocess.run(
        ["bash", "up.sh"], cwd=tmp_path, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
        env={"PATH": f"{Path(uv_bin).parent}:/usr/sbin:/usr/bin:/bin", "HOME": str(tmp_path), "NO_INSTALL": "1",
             "UV_OFFLINE": "1", "UV_NO_SYNC": "1"},
    )
    assert r.returncode == 2 and "Licence acceptance required for: parakeet" in r.stdout, r.stdout + r.stderr


def test_docker_compose_speech_command_respects_providers(tmp_path):
    """docker-compose.yml speech service only passes --stt when STT_PROVIDER=local and --tts/--voice when TTS_PROVIDER=local."""
    import yaml
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    cmd = compose["services"]["speech"]["command"]
    assert cmd[:2] == ["sh", "-c"]
    shell_cmd = cmd[2].replace("$$", "$")
    (tmp_path / "serve").mkdir()
    (tmp_path / "serve" / "speech.sh").write_text('#!/bin/sh\nprintf "<%s>\\n" "$@"\n')

    def run_cmd(env):
        r = subprocess.run(["sh", "-c", shell_cmd], cwd=tmp_path, capture_output=True, text=True, check=True, env=env)
        return r.stdout.splitlines()

    # Hosted Deepgram STT (nova-3) + local TTS: must NOT pass --stt or nova-3
    out_dg = run_cmd({"STT_PROVIDER": "deepgram", "STT_MODEL": "nova-3", "TTS_PROVIDER": "local", "TTS_MODEL": "", "TTS_VOICE": "mika"})
    assert out_dg == ["<cuda>", "<--tts>", "<>", "<--voice>", "<mika>"]

    # Local STT (1.7b) + hosted Cartesia TTS: must NOT pass --tts or --voice
    out_local_stt = run_cmd({"STT_PROVIDER": "local", "STT_MODEL": "1.7b", "TTS_PROVIDER": "cartesia", "TTS_MODEL": "sonic-3", "TTS_VOICE": "v1"})
    assert out_local_stt == ["<cuda>", "<--stt>", "<1.7b>"]

    # Both local (default)
    out_both = run_cmd({"STT_PROVIDER": "local", "STT_MODEL": "", "TTS_PROVIDER": "local", "TTS_MODEL": "", "TTS_VOICE": ""})
    assert out_both == ["<cuda>", "<--stt>", "<>", "<--tts>", "<>", "<--voice>", "<>"]

    # Both hosted: exits cleanly without launching speech.sh
    out_none = run_cmd({"STT_PROVIDER": "deepgram", "STT_MODEL": "nova-3", "TTS_PROVIDER": "cartesia", "TTS_MODEL": "sonic-3", "TTS_VOICE": "v1"})
    assert all(not line.startswith("<cuda>") for line in out_none)
