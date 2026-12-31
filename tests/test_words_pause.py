"""Offline unit tests for kit/words_pause.py (streaming-STT backchannel/filler barge-in filter)."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from livekit.agents import stt

from kit.words_pause import BACKCHANNEL_ONLY, STOP_WORD, WordsPause, install_words_pause, meaningful


@pytest.mark.parametrize("text", [
    "",
    "...",
    "mm hmm",
    "Mm-hmm.",
    "uh huh",
    "Uh-huh!",
    "hmm",
    "yeah",
    "yep",
    "right",
    "okay",
    "ok",
    # Lone conjunction/filler tokens blocked when ignore_lone_conjunctions=True
    "so",
    "So.",
    "and",
    "but",
    "oh",
    "um",
    "uh",
])
def test_non_meaningful_backchannels_and_lone_fillers(text):
    assert meaningful(text, BACKCHANNEL_ONLY, ignore_lone_conjunctions=True) is False


@pytest.mark.parametrize("text", [
    "wait",
    "hold on",
    "actually I wanted to ask",
    "so what happened next",
    "but I already tried that",
    "tell me about your bakery",
    "no way",
])
def test_meaningful_speech_passes(text):
    assert meaningful(text, BACKCHANNEL_ONLY, ignore_lone_conjunctions=True) is True


def test_stop_word_regex():
    assert STOP_WORD.match("Wait, hold on")
    assert STOP_WORD.match("Stop.")
    assert STOP_WORD.match("hang on a second")
    assert not STOP_WORD.match("I waited for an hour")


def _make_activity(*, agent_speaking: bool = True, allow_interruptions: bool = True):
    calls = {"interrupt": 0, "start": 0, "reconcile": 0, "false_timer": []}
    speech = SimpleNamespace(interrupted=False, allow_interruptions=allow_interruptions)
    rec = SimpleNamespace(
        _agent_speaking=agent_speaking,
        _agent_speech_started_at=time.time() - 1.0,
        _input_started_at=time.time() - 2.0,
        _speaking=False,
    )
    session = SimpleNamespace(
        _aec_warmup_remaining=0.0,
        _aec_warmup_timer=None,
        output=SimpleNamespace(audio=SimpleNamespace(_pending_playback_count=1)),
        options=SimpleNamespace(interruption={"false_interruption_timeout": 1.5}),
    )

    class _Activity:
        def __init__(self):
            self._current_speech = speech
            self._audio_recognition = rec
            self._paused_speech = None
            self._interruption_by_audio_activity_enabled = True
            self._session = session

        def _interrupt_by_audio_activity(self):
            calls["interrupt"] += 1
            self._paused_speech = SimpleNamespace(handle=speech, agent_state="speaking")

        def on_start_of_speech(self, ev, speech_start_time):
            calls["start"] += 1

        def _reconcile_playout_pause(self, handle):
            calls["reconcile"] += 1

        def _start_false_interruption_timer(self, timeout):
            calls["false_timer"].append(timeout)

    return _Activity(), calls


def _speech_event(text: str, *, final: bool = False):
    alt = SimpleNamespace(text=text, end_time=1.0, words=[])
    ev_type = stt.SpeechEventType.FINAL_TRANSCRIPT if final else stt.SpeechEventType.INTERIM_TRANSCRIPT
    return SimpleNamespace(type=ev_type, alternatives=[alt])


def test_words_pause_holds_wordless_noise_and_fires_on_real_word():
    activity, calls = _make_activity(agent_speaking=True)
    rule = install_words_pause(activity, enabled=True, streaming_stt=True)
    assert isinstance(rule, WordsPause)

    # 1. Sound starts with no words -> VAD interrupt is held (0 interrupts!)
    activity.on_start_of_speech(SimpleNamespace(), speech_start_time=time.time())
    activity._interrupt_by_audio_activity()
    assert calls["interrupt"] == 0
    assert rule.held is not None

    # 2. Backchannel "mm hmm" and lone filler "so" are dropped during audible playback
    assert rule.heard(_speech_event("mm hmm", final=False)) is False
    assert rule.heard(_speech_event("so", final=False)) is False
    assert calls["interrupt"] == 0

    # 3. Real spoken words arrive -> deferred interrupt fires immediately and arms false-interruption timer
    assert rule.heard(_speech_event("actually wait", final=False)) is True
    assert calls["interrupt"] == 1
    assert calls["false_timer"] == [1.5]


def test_words_pause_is_noop_on_batch_stt_or_when_disabled():
    activity, _ = _make_activity()
    assert install_words_pause(activity, enabled=True, streaming_stt=False) is None
    assert install_words_pause(activity, enabled=False, streaming_stt=True) is None
    assert install_words_pause(None, enabled=True, streaming_stt=True) is None


def test_words_pause_fails_open_if_sdk_internals_change():
    bad_activity = SimpleNamespace()  # missing _interrupt_by_audio_activity
    assert install_words_pause(bad_activity, enabled=True, streaming_stt=True) is None

    activity, calls = _make_activity()
    rule = install_words_pause(activity, enabled=True, streaming_stt=True)
    assert rule is not None
    # Simulate SDK attribute disappearing mid-call -> remove() restores SDK cleanly without raising
    del activity._audio_recognition
    activity._interrupt_by_audio_activity()
    assert rule.off is True
    assert calls["interrupt"] == 1
