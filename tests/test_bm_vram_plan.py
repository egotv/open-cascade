"""Offline unit tests for BM v3.5 hardware VRAM planner guards, disk checks, serve/bm.sh,
up.sh plan block, and docker-compose.yml bm service."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from kit.helpers import SMAUG_REPO, VOICE_REPO, config, plan

REPO = Path(__file__).parent.parent


def test_bm_disabled_default_leaves_plan_unchanged():
    _, lines_h200, exp_h200, stop_h200 = plan({}, "cuda", 0, 141, 500, lambda r: False, gpu_count=1)
    assert stop_h200 is None
    assert "BM_SENSOR" not in exp_h200
    assert exp_h200["TTS_MODEL"] == VOICE_REPO[("cuda", "drama3")][0]
    assert exp_h200["DRAMA3_MEM_FRACTION"] == "0.40"
    assert not any("Smaug-Decisions" in l for l in lines_h200)


def test_single_h200_vram_guard_prevents_drama3_fp8_plus_smaug_oom():
    # 1. Auto Drama 3 + BM_ENABLED=1 (BM_SENSOR=auto) -> keeps verified fishaudio/drama-3 and auto-sets BM_SENSOR=off
    #    (avoids 146.7 GiB OOM and avoids fishaudio/drama-3-int4 CUDA graph capture stall on sglang-omni 0.3.0)
    w, lines, exp, stop = plan({"BM_ENABLED": "1"}, "cuda", 0, 141, 500, lambda r: False, gpu_count=1)
    assert stop is None and w == "ego-ai/Gemma-4-31B-Persona-Voice"
    assert exp["TTS_MODEL"] == "fishaudio/drama-3"
    assert exp["GPU_MEM"] == "0.42"
    assert exp["DRAMA3_MEM_FRACTION"] == "0.40"
    assert exp["BM_SENSOR"] == "off"
    assert not any(SMAUG_REPO[0] in l for l in lines)

    # 2. Explicit full Drama 3 + BM_SENSOR=auto -> cleanly drops BM_SENSOR=off (0 GiB extra VRAM, safe 130.6 GiB)
    w2, lines2, exp2, stop2 = plan(
        {"BM_ENABLED": "1", "TTS_MODEL": "drama3"}, "cuda", 0, 141, 500, lambda r: False, gpu_count=1
    )
    assert stop2 is None and w2 is not None
    assert exp2["BM_SENSOR"] == "off"
    assert exp2["DRAMA3_MEM_FRACTION"] == "0.40"
    assert not any(SMAUG_REPO[0] in l for l in lines2)

    # 3. Full Drama 3 (auto or explicit) + explicit BM_SENSOR=smaug -> BLOCKED upfront before downloading (prevents 146.7 GiB OOM!)
    for env in (
        {"BM_ENABLED": "1", "BM_SENSOR": "smaug"},
        {"BM_ENABLED": "1", "TTS_MODEL": "drama3", "BM_SENSOR": "smaug"},
    ):
        w3, _, _, stop3 = plan(env, "cuda", 0, 141, 500, lambda r: False, gpu_count=1)
        assert w3 is None and stop3 is not None
        assert "TTS_MODEL=breeze" in stop3 and "BM_SENSOR=off" in stop3

    # 4. Explicit drama3-int4 + BM_SENSOR=smaug -> opt-in still allowed with tuned memory fractions
    w4, _, exp4, stop4 = plan(
        {"BM_ENABLED": "1", "TTS_MODEL": "drama3-int4", "BM_SENSOR": "smaug"},
        "cuda", 0, 141, 500, lambda r: False, gpu_count=1,
    )
    assert stop4 is None and w4 is not None
    assert exp4["BM_SENSOR"] == "smaug" and exp4["DRAMA3_MEM_FRACTION"] == "0.28" and exp4["GPU_MEM"] == "0.42"

    # 5. Hosted TTS or Breeze TTS 2 on 1x H200 -> Smaug fits comfortably with GPU_MEM=0.60
    for env in (
        {"BM_ENABLED": "1", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"},
        {"BM_ENABLED": "1", "TTS_MODEL": "breeze"},
    ):
        _, _, exp_ok, stop_ok = plan(env, "cuda", 0, 141, 500, lambda r: False, gpu_count=1)
        assert stop_ok is None and exp_ok["BM_SENSOR"] == "smaug" and exp_ok["GPU_MEM"] == "0.60"


def test_nvidia_dual_gpu_80gb_and_48gb_bm_vram_guards():
    # 2x 80 GB (TP=1): Drama 3 FP8 on GPU 1, vLLM + Smaug on GPU 0
    _, _, exp_2x80, stop_2x80 = plan({"BM_ENABLED": "1"}, "cuda", 0, 80, 500, lambda r: False, gpu_count=2)
    assert stop_2x80 is None and exp_2x80["BM_SENSOR"] == "smaug"
    assert exp_2x80["TTS_MODEL"] == VOICE_REPO[("cuda", "drama3")][0]

    # Single 80 GB: auto selects BM_SENSOR=off; explicit smaug works with CPU parakeet or hosted speech, blocks GPU STT + Breeze
    _, _, exp_80, stop_80 = plan({"BM_ENABLED": "1"}, "cuda", 0, 80, 500, lambda r: False, gpu_count=1)
    assert stop_80 is None and exp_80["BM_SENSOR"] == "off"
    _, _, exp_80_p, stop_80_p = plan(
        {"BM_ENABLED": "1", "BM_SENSOR": "smaug", "STT_MODEL": "parakeet"},
        "cuda", 0, 80, 500, lambda r: False, gpu_count=1,
    )
    assert stop_80_p is None and exp_80_p["BM_SENSOR"] == "smaug" and exp_80_p["GPU_MEM"] == "0.65"
    assert plan(
        {"BM_ENABLED": "1", "BM_SENSOR": "smaug"}, "cuda", 0, 80, 500, lambda r: False, gpu_count=1
    )[3] is not None

    # Single 48 GB: auto selects BM_SENSOR=off; explicit smaug blocked
    _, _, exp_48, stop_48 = plan(
        {"BM_ENABLED": "1", "STT_MODEL": "parakeet"}, "cuda", 0, 45, 500, lambda r: False, gpu_count=1
    )
    assert stop_48 is None and exp_48["BM_SENSOR"] == "off"
    assert plan(
        {"BM_ENABLED": "1", "BM_SENSOR": "smaug", "STT_MODEL": "parakeet"},
        "cuda", 0, 45, 500, lambda r: False, gpu_count=1,
    )[3] is not None


def test_apple_silicon_mac_bm_vram_guards():
    # 48 GB Mac: auto sets BM_SENSOR=off; explicit BM_SENSOR=smaug blocked
    w48, lines48, exp48, stop48 = plan({"BM_ENABLED": "1"}, "mlx", 48, 0, 500, lambda r: False)
    assert stop48 is None and w48 == "ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit"
    assert exp48["BM_SENSOR"] == "off"
    assert not any(SMAUG_REPO[0] in l for l in lines48)
    assert plan({"BM_ENABLED": "1", "BM_SENSOR": "smaug"}, "mlx", 48, 0, 500, lambda r: False)[3] is not None

    # 64 GB Mac: auto sets BM_SENSOR=off; explicit smaug auto-switches to mlx-4bit for Breeze/hosted speech
    _, _, exp64, stop64 = plan({"BM_ENABLED": "1"}, "mlx", 64, 0, 500, lambda r: False)
    assert stop64 is None and exp64["BM_SENSOR"] == "off"
    w64_s, _, exp64_s, stop64_s = plan({"BM_ENABLED": "1", "BM_SENSOR": "smaug"}, "mlx", 64, 0, 500, lambda r: False)
    assert stop64_s is None and w64_s == "ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit" and exp64_s["BM_SENSOR"] == "smaug"

    # 96 GB Mac Studio: auto enables Smaug and keeps total under ~72 GB GPU cap via mlx-4bit + Drama 3 4-bit
    w96, _, exp96, stop96 = plan({"BM_ENABLED": "1"}, "mlx", 96, 0, 500, lambda r: False)
    assert stop96 is None and w96 == "ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit" and exp96["BM_SENSOR"] == "smaug"

    # 128-256 GB Mac Studio: mlx-6bit + Drama 3 4-bit + Smaug all fit
    w256, lines256, exp256, stop256 = plan({"BM_ENABLED": "1"}, "mlx", 256, 0, 500, lambda r: False)
    assert stop256 is None and w256 == "ego-ai/Gemma-4-31B-Persona-Voice-mlx-6bit" and exp256["BM_SENSOR"] == "smaug"
    assert any(SMAUG_REPO[0] in l for l in lines256)


def test_bm_disk_check_and_remote_bm_url():
    # Insufficient disk for Smaug (17 GB + 4 GB venv) fails fast before download
    _, _, _, stop_disk = plan(
        {"BM_ENABLED": "1", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k", "STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k"},
        "mlx", 256, 0, 30, lambda r: r != SMAUG_REPO[0],
    )
    assert stop_disk is None  # 17 + 1 + 4 = 22 GB <= 30 GB
    _, _, _, stop_disk2 = plan(
        {"BM_ENABLED": "1", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k", "STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k"},
        "mlx", 256, 0, 15, lambda r: r != SMAUG_REPO[0],
    )
    assert stop_disk2 is not None and "Not enough disk" in stop_disk2

    # Remote BM_URL adds 0 local downloads & 0 VRAM constraints even on 48 GB Mac
    _, lines_rem, exp_rem, stop_rem = plan(
        {"BM_ENABLED": "1", "BM_URL": "https://bm.example.com/v0/pre_steer", "BM_API_KEY": "k"},
        "mlx", 48, 0, 500, lambda r: True,
    )
    assert stop_rem is None and "BM_SENSOR" not in exp_rem and any("remote endpoint" in l for l in lines_rem)


def test_bm_config_validation():
    assert config({})["BM_ENABLED"] is False
    assert config({})["BM_SENSOR"] == "auto"
    assert config({})["BM_PORT"] == 8303
    with pytest.raises(ValueError, match="BM_SENSOR"):
        config({"BM_SENSOR": "invalid"})
    with pytest.raises(ValueError, match="BM_PORT"):
        config({"BM_PORT": "99999"})
    with pytest.raises(ValueError, match="BM_TIMEOUT_S"):
        config({"BM_TIMEOUT_S": "0.01"})


def test_bm_sh_and_docker_compose_bm_service(tmp_path):
    # Shell syntax check on serve/bm.sh and up.sh
    subprocess.run(["sh", "-n", str(REPO / "serve" / "bm.sh")], check=True)
    subprocess.run(["bash", "-n", str(REPO / "up.sh")], check=True)

    # docker-compose.yml bm service exits 0 cleanly when BM_ENABLED=0 and execs serve/bm.sh when BM_ENABLED=1
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    bm_cmd = compose["services"]["bm"]["command"]
    assert bm_cmd[:2] == ["sh", "-c"]
    shell_cmd = bm_cmd[2].replace("$$", "$")
    (tmp_path / "serve").mkdir()
    (tmp_path / "serve" / "bm.sh").write_text('#!/bin/sh\necho "BM_STARTED"\n')

    r_off = subprocess.run(["sh", "-c", shell_cmd], cwd=tmp_path, capture_output=True, text=True, check=True, env={"BM_ENABLED": "0"})
    assert "BM_STARTED" not in r_off.stdout and "not needed" in r_off.stdout
    r_on = subprocess.run(["sh", "-c", shell_cmd], cwd=tmp_path, capture_output=True, text=True, check=True, env={"BM_ENABLED": "1"})
    assert "BM_STARTED" in r_on.stdout
