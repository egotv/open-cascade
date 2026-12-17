import logging
import re
import pytest
from kit.helpers import (BANDS, CHECK_IN, DEFAULTS, GIVE_UP, GOODBYE, HELLO, LOCAL_URL, DEFAULT_PROMPT, NEXT_WORD, SPOKEN, config,
                         is_parakeet_stt, nudge, pick_weights, plan, platform, size_note, stt_repo, system_prompt, turn_note)

KEYS = {"STT_PROVIDER": "deepgram", "TTS_PROVIDER": "cartesia", "DEEPGRAM_API_KEY": "k", "CARTESIA_API_KEY": "k"}
CFG = config(KEYS)


def test_size_note_is_a_band_and_seeded():
    note = size_note("I finally fixed the bike today", "room-1")
    assert note in BANDS.values()
    assert all(size_note("I finally fixed the bike today", "room-1") == note for _ in range(5))
    assert len({size_note("so what do you think?", f"s{i}") for i in range(50)}) > 1


@pytest.mark.parametrize("line", ["okay bye", "I'm gonna hang up", "shut up", "remind me at six", "what's the weather"])
def test_no_size_note_when_the_moment_has_a_job(line):
    assert size_note(line, "x") is None


def test_turn_notes():
    assert turn_note("gotta go, bye", "x", CFG) == GOODBYE
    assert turn_note("gotta go, bye", "x", {**CFG, "GOODBYE_NOTE": False}) is None
    assert turn_note("I lost my job", "x", {**CFG, "SIZE_NOTE": False}) is None
    assert turn_note("I lost my job", "x", CFG) in BANDS.values()


def test_prompt_order(tmp_path):
    f = tmp_path / "p.md"
    f.write_text("You are a tour guide.\n")
    with_file = {**CFG, "PROMPT_FILE": str(f)}
    assert system_prompt("You are a chef.", with_file) == "You are a chef.\n\n" + SPOKEN  # the caller's prompt first
    assert system_prompt("  ", with_file) == "You are a tour guide.\n\n" + SPOKEN  # else PROMPT_FILE
    assert system_prompt("", CFG) == DEFAULT_PROMPT + "\n\n" + SPOKEN  # else the default persona


def test_speech_section_switch():
    assert "## how you sound" not in system_prompt("x", CFG)  # off by default
    assert "## how you sound" in system_prompt("x", {**CFG, "SPEECH_SECTION": True})


class Handle:
    def __init__(self, interrupted=False):
        self.interrupted, self.callbacks = interrupted, []

    def add_done_callback(self, cb):
        self.callbacks.append(cb)


class Session:
    def __init__(self, closing=False, error=None, interrupted=False):
        self.closing, self.error, self.prompts, self.resets = closing, error, [], 0
        self.handle = Handle(interrupted)

    def _is_closing(self):
        return self.closing

    def generate_reply(self, instructions):
        if self.error:
            raise self.error
        self.prompts.append(instructions)
        return self.handle

    def reset_away_timer(self):
        self.resets += 1


def test_quiet_sequence_then_hang_up():
    s, said, hung = Session(), {"n": 0}, []
    assert [nudge(s, said, logging, lambda: hung.append(1)) for _ in range(4)] == [NEXT_WORD, CHECK_IN, GIVE_UP, None]
    assert s.resets == 2 and not hung
    s.handle.callbacks[0](s.handle)  # GIVE_UP finished playing
    assert hung == [1]
    said["n"] = 0  # the caller spoke: starts over
    assert nudge(s, said, logging, lambda: None) == NEXT_WORD


def test_no_hang_up_when_they_speak_over_the_goodbye():
    s, hung = Session(interrupted=True), []
    nudge(s, {"n": 2}, logging, lambda: hung.append(1))
    s.handle.callbacks[0](s.handle)
    assert not hung


def test_no_prompt_while_closing():
    s = Session(closing=True)
    assert nudge(s, {"n": 0}, logging, lambda: None) is None and not s.prompts


def test_closing_refusal_is_info(caplog):
    s = Session(error=RuntimeError("AgentSession is closing, cannot use generate_reply()"))
    with caplog.at_level(logging.INFO):
        assert nudge(s, {"n": 0}, logging.getLogger("t"), lambda: None) is None
    assert caplog.records[-1].levelno == logging.INFO
    with pytest.raises(RuntimeError):
        nudge(Session(error=RuntimeError("other")), {"n": 0}, logging, lambda: None)


def test_config():
    assert CFG["STT_PROVIDER"] == "deepgram" and CFG["TTS_PROVIDER"] == "cartesia" and CFG["MODEL_TEMPERATURE"] == 0.9
    assert CFG["MODEL_EXTRA_BODY"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert CFG["SIZE_NOTE"] and not CFG["SPEECH_SECTION"] and CFG["PROMPT_FILE"] == ""
    assert config({**KEYS, "TTS_PROVIDER": "elevenlabs", "ELEVEN_API_KEY": "k"})["TTS_PROVIDER"] == "elevenlabs"
    with pytest.raises(ValueError, match="TTS_PROVIDER='acme'"):
        config({**KEYS, "TTS_PROVIDER": "acme"})
    with pytest.raises(ValueError, match="needs STT_BASE_URL"):
        config({**KEYS, "STT_PROVIDER": "openai-compatible"})
    assert config({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k", "STT_PROVIDER": "openai-compatible",
                   "STT_BASE_URL": "http://x/v1"})


def test_defaults_need_no_keys():
    cfg = config({})
    assert cfg["STT_PROVIDER"] == cfg["TTS_PROVIDER"] == "local"
    assert cfg["STT_BASE_URL"] == LOCAL_URL["STT"] and cfg["TTS_BASE_URL"] == LOCAL_URL["TTS"]
    assert config({"TTS_BASE_URL": "http://box:9"})["TTS_BASE_URL"] == "http://box:9"  # a local server elsewhere


def test_env_file_is_read(tmp_path):
    from dotenv import dotenv_values  # the parser load_dotenv uses, without touching os.environ
    (tmp_path / ".env").write_text('STT_PROVIDER=local\nexport TTS_PROVIDER="openai-compatible"\nTTS_BASE_URL=http://x\r\n')
    cfg = config(dotenv_values(tmp_path / ".env"))
    assert (cfg["STT_PROVIDER"], cfg["TTS_PROVIDER"], cfg["TTS_BASE_URL"]) == ("local", "openai-compatible", "http://x")


@pytest.mark.parametrize("system, machine, nvidia, want", [
    ("Darwin", "arm64", False, "mlx"), ("Darwin", "arm64", True, "mlx"), ("Darwin", "x86_64", False, None),
    ("Linux", "x86_64", True, "cuda"), ("Linux", "aarch64", True, "cuda"), ("Linux", "x86_64", False, None),
])
def test_platform(system, machine, nvidia, want):
    assert platform(system, machine, nvidia) == want


@pytest.mark.parametrize("env, missing", [
    ({"STT_PROVIDER": "deepgram"}, "DEEPGRAM_API_KEY"),
    ({**KEYS, "CARTESIA_API_KEY": " "}, "CARTESIA_API_KEY"),
    ({**KEYS, "TTS_PROVIDER": "elevenlabs"}, "ELEVEN_API_KEY"),
    ({**KEYS, "STT_PROVIDER": "openai"}, "OPENAI_API_KEY"),
])
def test_missing_key_fails_at_start(env, missing):
    with pytest.raises(ValueError, match=f"needs {missing}"):
        config(env)


def test_bad_extra_body_names_the_setting():
    with pytest.raises(ValueError, match="MODEL_EXTRA_BODY is not valid JSON"):
        config({**KEYS, "MODEL_EXTRA_BODY": "{chat_template_kwargs: 1}"})


def test_env_example_lists_every_setting():
    from pathlib import Path
    text = (Path(__file__).parent.parent / ".env.example").read_text()
    assert all(f"\n{k}=" in text for k in DEFAULTS)


def test_default_notes_carry_no_persona():
    for text in (*BANDS.values(), HELLO, GOODBYE, SPOKEN, NEXT_WORD, CHECK_IN, GIVE_UP):
        assert not re.search(r"\bfriend|your own (?:take|reaction)", text), text


def test_stt_language_config_and_stt_repo(tmp_path):
    assert config({})["STT_LANGUAGE"] == ""
    assert config({"STT_LANGUAGE": " es "})["STT_LANGUAGE"] == "es"
    assert stt_repo("mlx") == ("mlx-community/Qwen3-ASR-0.6B-8bit", 1.01)
    assert stt_repo("cuda") == ("Qwen/Qwen3-ASR-0.6B", 1.88)
    assert stt_repo("mlx", "1.7b") == ("mlx-community/Qwen3-ASR-1.7B-8bit", 2.47)
    assert stt_repo("cuda", "qwen3-asr-1.7b") == ("Qwen/Qwen3-ASR-1.7B", 4.70)
    assert stt_repo("mlx", "parakeet") == ("istupakov/parakeet-tdt-0.6b-v3-onnx", 0.67)
    assert stt_repo(None, "parakeet") == ("istupakov/parakeet-tdt-0.6b-v3-onnx", 0.67)
    assert stt_repo("mlx", str(tmp_path)) is None
    assert is_parakeet_stt("parakeet") and is_parakeet_stt("nemo-parakeet-tdt-0.6b-v3")
    assert not is_parakeet_stt("") and not is_parakeet_stt("1.7b")


def test_agent_make_stt_language_wiring(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "local")
    monkeypatch.setenv("TTS_PROVIDER", "local")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-deepgram-key")
    import agent

    # local Qwen3-ASR: blank and auto both enable detect_language=True; explicit sets language
    local_auto = agent.make_stt(config({}))
    assert local_auto._opts.detect_language is True and local_auto._opts.languages == []
    local_auto2 = agent.make_stt(config({"STT_LANGUAGE": "auto"}))
    assert local_auto2._opts.detect_language is True and local_auto2._opts.languages == []
    local_es = agent.make_stt(config({"STT_LANGUAGE": "es"}))
    assert local_es._opts.detect_language is False and local_es._opts.languages == ["es"]

    # Cantonese hints normalize to 'yue' so LiveKit openai.STT does not strip zh-HK -> zh
    from livekit.plugins.openai import stt as lk_openai_stt
    for cantonese in ("zh-HK", "zh_HK", "zh-yue", "zh_yue", "cantonese", "yue"):
        local_yue = agent.make_stt(config({"STT_LANGUAGE": cantonese}))
        assert local_yue._opts.languages == ["yue"]
        assert lk_openai_stt._transcription(local_yue._opts).language == "yue"

    # openai hosted
    oa_auto = agent.make_stt(config({"STT_PROVIDER": "openai", "OPENAI_API_KEY": "k", "STT_LANGUAGE": "auto"}))
    assert oa_auto._opts.detect_language is True
    oa_fr = agent.make_stt(config({"STT_PROVIDER": "openai", "OPENAI_API_KEY": "k", "STT_LANGUAGE": "fr"}))
    assert oa_fr._opts.languages == ["fr"]
    oa_yue = agent.make_stt(config({"STT_PROVIDER": "openai", "OPENAI_API_KEY": "k", "STT_LANGUAGE": "zh-HK"}))
    assert oa_yue._opts.languages == ["yue"]

    # deepgram hosted (keeps regional tags like zh-HK untouched)
    dg_auto = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k", "STT_LANGUAGE": "auto"}))
    assert dg_auto._opts.language == "multi"
    dg_de = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k", "STT_LANGUAGE": "de"}))
    assert dg_de._opts.language == "de"
    dg_hk = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k", "STT_LANGUAGE": "zh-HK"}))
    assert dg_hk._opts.language == "zh-HK"

    # openai-compatible
    compat_auto = agent.make_stt(config({"STT_PROVIDER": "openai-compatible", "STT_BASE_URL": "http://x/v1", "STT_LANGUAGE": "auto"}))
    assert compat_auto._opts.detect_language is True
    compat_tr = agent.make_stt(config({"STT_PROVIDER": "openai-compatible", "STT_BASE_URL": "http://x/v1", "STT_LANGUAGE": "tr"}))
    assert compat_tr._opts.languages == ["tr"]


def test_nvidia_48gb_and_24gb_vram_budget():
    """48 GB rejects local FP8 + local TTS + GPU Qwen3-ASR (0.6b & 1.7b) before downloading; parakeet or hosted speech passes."""
    for env in ({}, {"STT_MODEL": "0.6b"}, {"STT_MODEL": "1.7b"}):
        weights, _, _, stop = plan(env, "cuda", 0, 45, 500, lambda r: False)
        assert weights is None and stop is not None
        assert "STT_MODEL=parakeet" in stop and "STT_PROVIDER=deepgram" in stop

    # 48 GB passes with CPU Parakeet fallback, hosted STT, hosted TTS, or full hosted speech
    for env in (
        {"STT_MODEL": "parakeet"},
        {"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k"},
        {"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"},
        KEYS,
    ):
        weights, _, exports, stop = plan(env, "cuda", 0, 45, 500, lambda r: False)
        assert weights == "ego-ai/Gemma-4-31B-Persona-Voice" and exports == {"MAX_LEN": "2000"} and stop is None

    # 80 GB fits local FP8 + local TTS + Qwen3-ASR (0.6b default and 1.7b)
    for env in ({}, {"STT_MODEL": "1.7b"}):
        weights, _, _, stop = plan(env, "cuda", 0, 80, 500, lambda r: False)
        assert weights == "ego-ai/Gemma-4-31B-Persona-Voice" and stop is None

    # 24 GB rejects GPU Qwen3-ASR even with hosted TTS, but allows CPU Parakeet + hosted TTS
    assert plan({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"}, "cuda", 0, 24, 500, lambda r: False)[0] is None
    w24, _, exp24, stop24 = plan(
        {"STT_MODEL": "parakeet", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"}, "cuda", 0, 24, 500, lambda r: False
    )
    assert w24 == "ego-ai/Gemma-4-31B-Persona-Voice-W4A16" and exp24 == {"GPU_MEM": "0.95"} and stop24 is None

    # Backward-compatible direct pick_weights calls
    assert pick_weights("cuda", 0, 45, True)[0] == "merged"
    assert pick_weights("cuda", 0, 45, True, gpu_stt=True)[0] is None

    # Explicit known published builds MUST NOT bypass hardware VRAM guards
    for stt_mod in ("", "0.6b", "1.7b"):
        w, _, _, stop = plan({"MODEL_WEIGHTS": "ego-ai/Gemma-4-31B-Persona-Voice", "STT_MODEL": stt_mod},
                             "cuda", 0, 45, 500, lambda r: False)
        assert w is None and stop is not None and "STT_MODEL=parakeet" in stop
    # Explicit merged FP8 on 48 GB passes when STT is Parakeet CPU fallback or hosted
    w_ok, _, _, stop_ok = plan({"MODEL_WEIGHTS": "ego-ai/Gemma-4-31B-Persona-Voice", "STT_MODEL": "parakeet"},
                               "cuda", 0, 45, 500, lambda r: False)
    assert w_ok == "ego-ai/Gemma-4-31B-Persona-Voice" and stop_ok is None
    # Explicit W4A16 on 24 GB still blocks local GPU speech / local TTS
    for bad24 in (
        {"MODEL_WEIGHTS": "ego-ai/Gemma-4-31B-Persona-Voice-W4A16"},
        {"MODEL_WEIGHTS": "ego-ai/Gemma-4-31B-Persona-Voice-W4A16", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"},
        {"MODEL_WEIGHTS": "ego-ai/Gemma-4-31B-Persona-Voice-W4A16", "STT_MODEL": "parakeet"},
    ):
        assert plan(bad24, "cuda", 0, 24, 500, lambda r: False)[0] is None
    assert plan({"MODEL_WEIGHTS": "ego-ai/Gemma-4-31B-Persona-Voice-W4A16", "STT_MODEL": "parakeet",
                 "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"}, "cuda", 0, 24, 500, lambda r: False)[3] is None
    # Explicit Breeze weights with a Qwen3-TTS preset voice are rejected before download
    w_b, _, _, stop_b = plan({"MODEL_BASE_URL": "https://api.example.com/v1", "TTS_VOICE": "aiden",
                              "TTS_MODEL": "mlx-community/Breeze-TTS-2-mlx-8bit"}, "mlx", 48, 0, 500, lambda r: False)
    assert w_b is None and stop_b is not None and "Breeze TTS 2" in stop_b
