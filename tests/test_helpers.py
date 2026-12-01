import logging
import pytest
from kit.helpers import BANDS, DEFAULTS, GOODBYE, HELLO, config, nudge, size_note, system_prompt, turn_note

CFG = config({})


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
    assert turn_note("I lost my job", "x", {**CFG, "BAD_NEWS_NOTE": True}).endswith("be on their side first.")
    assert HELLO.startswith("Open the call")


def test_system_prompt_speech_switch():
    assert "## how you sound" in system_prompt(CFG)
    assert "## how you sound" not in system_prompt({**CFG, "SPEECH_SECTION": False})


class Session:
    def __init__(self, closing=False, error=None):
        self.closing, self.error, self.replies, self.resets = closing, error, 0, 0

    def _is_closing(self):
        return self.closing

    def generate_reply(self, instructions):
        if self.error:
            raise self.error
        self.replies += 1

    def reset_away_timer(self):
        self.resets += 1


def test_nudge_at_most_max_times():
    s, said = Session(), {"n": 0}
    assert [nudge(s, said, CFG, logging) for _ in range(3)] == [True, True, False]
    assert (s.replies, s.resets) == (2, 2)


def test_no_nudge_while_closing():
    s = Session(closing=True)
    assert not nudge(s, {"n": 0}, CFG, logging) and s.replies == 0


def test_closing_refusal_is_info(caplog):
    s = Session(error=RuntimeError("AgentSession is closing, cannot use generate_reply()"))
    with caplog.at_level(logging.INFO):
        assert not nudge(s, {"n": 0}, CFG, logging.getLogger("t"))
    assert caplog.records[-1].levelno == logging.INFO
    with pytest.raises(RuntimeError):
        nudge(Session(error=RuntimeError("other")), {"n": 0}, CFG, logging)


def test_config():
    assert CFG["STT_PROVIDER"] == "deepgram" and CFG["TTS_PROVIDER"] == "cartesia" and CFG["MODEL_TEMPERATURE"] == 0.9
    assert CFG["MODEL_EXTRA_BODY"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert CFG["SIZE_NOTE"] and not CFG["BAD_NEWS_NOTE"]
    assert config({"TTS_PROVIDER": "elevenlabs", "SIZE_NOTE": "0"})["TTS_PROVIDER"] == "elevenlabs"
    with pytest.raises(ValueError, match="TTS_PROVIDER='acme'"):
        config({"TTS_PROVIDER": "acme"})
    with pytest.raises(ValueError, match="needs STT_BASE_URL"):
        config({"STT_PROVIDER": "openai-compatible"})


def test_env_example_lists_every_setting():
    from pathlib import Path
    text = (Path(__file__).parent.parent / ".env.example").read_text()
    assert all(f"\n{k}=" in text for k in DEFAULTS)
