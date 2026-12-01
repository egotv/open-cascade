import logging
import pytest
import random
from kit.helpers import (BANDS, CHECK_IN, DEFAULTS, GIVE_UP, GOODBYE, NEXT_WORD, NO_SWEARING, OPENING_MOVES, config,
                         hello, nudge, size_note, system_prompt, turn_note)

KEYS = {"DEEPGRAM_API_KEY": "k", "CARTESIA_API_KEY": "k"}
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
    assert turn_note("I lost my job", "x", CFG).endswith("be on their side first.")  # on by default
    assert not turn_note("I lost my job", "x", {**CFG, "BAD_NEWS_NOTE": False}).endswith("be on their side first.")


@pytest.mark.parametrize("hour, part", [(8, "morning"), (13, "afternoon"), (20, "evening"), (2, None), (23, None), (None, None)])
def test_hello(hour, part):
    texts = [hello(hour, random.Random(i)) for i in range(40)]
    assert all(sum(m in t for m in OPENING_MOVES) == 1 and NO_SWEARING in t for t in texts)
    assert len({m for m in OPENING_MOVES for t in texts if m in t}) > 1  # the move is drawn
    hinted = [t for t in texts if "for them; greet with" in t]
    if part:
        assert hinted and len(hinted) < len(texts) and all(f"It's {part} for them" in t for t in hinted)
    else:
        assert not hinted


def test_system_prompt_speech_switch():
    assert "## how you sound" in system_prompt(CFG)
    assert "## how you sound" not in system_prompt({**CFG, "SPEECH_SECTION": False})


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
    assert CFG["SIZE_NOTE"] and CFG["BAD_NEWS_NOTE"]
    assert config({**KEYS, "TTS_PROVIDER": "elevenlabs", "ELEVEN_API_KEY": "k"})["TTS_PROVIDER"] == "elevenlabs"
    with pytest.raises(ValueError, match="TTS_PROVIDER='acme'"):
        config({**KEYS, "TTS_PROVIDER": "acme"})
    with pytest.raises(ValueError, match="needs STT_BASE_URL"):
        config({**KEYS, "STT_PROVIDER": "openai-compatible"})
    assert config({"CARTESIA_API_KEY": "k", "STT_PROVIDER": "openai-compatible", "STT_BASE_URL": "http://x/v1"})


@pytest.mark.parametrize("env, missing", [
    ({}, "DEEPGRAM_API_KEY"),
    ({"DEEPGRAM_API_KEY": "k", "CARTESIA_API_KEY": " "}, "CARTESIA_API_KEY"),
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
