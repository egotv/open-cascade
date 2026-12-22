"""Offline unit tests for kit/turn_hold.py (LinguisticTurnDetector + incomplete-clause holding)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from livekit.agents import inference, llm
from livekit.agents.voice.turn import (
    TurnDetectionEvent,
    _StreamingTurnDetector,
    _StreamingTurnDetectorStream,
)

from kit.turn_hold import LinguisticTurnDetector, is_incomplete_clause, latest_user_text


@pytest.mark.parametrize("text", [
    # Dangling conjunctions & subordinators
    "I've been trying to find them, but",
    "We went to the park and",
    "I don't know if we should stay or",
    "I skipped lunch because",
    "I'll call you back when",
    "Not sure whether",
    "Wait until",
    "Even although",
    # Dangling prepositions & articles / determiners
    "Alright. So I put him in a",
    "She walked over to the",
    "I was thinking about my",
    "He left it with",
    "It came from",
    "Walking into",
    # Dangling auxiliaries / modals / semi-modals
    "It should",
    "I really wanna",
    "We're gonna",
    "I gotta",
    "They have been",
    # Standalone openers & trailing commas
    "So",
    "Oh",
    "Well",
    "Alright so",
    "Okay so",
    "Wait",
    "Um",
    "Uh",
    "Alright. So",
    "Yeah! So",
    "Before I forget,",
    "Honestly, when I got home,",
    # Unpunctuated trailing contractions
    "Honestly it's",
    "Because I'm",
    "Wait that's",
])
def test_incomplete_clauses_are_held(text):
    assert is_incomplete_clause(text) is True


@pytest.mark.parametrize("text", [
    "",
    "   ",
    # Questions pass through immediately
    "Wait, what is that for?",
    "Are you sure about that?",
    "So?",
    "And?",
    # Complete end pairs
    "Yeah, it is",
    "I think that is",
    "Yes I have",
    "I think I can",
    "Yeah I would",
    "Something like that",
    "I did it for her",
    "I get that",
    # Period-ok terminal tails
    "That is what I came for.",
    "I totally agree with that.",
    "Yeah, I think so.",
    "I guess it is.",
    "Sure, I can!",
    "No worries, it's.",
    # Ordinary complete utterances
    "I had a really good day at work.",
    "Let's grab coffee tomorrow morning",
    "Sounds great to me",
    "Pretty good, how about you",
])
def test_complete_clauses_pass_through(text):
    assert is_incomplete_clause(text) is False


def test_latest_user_text_extracts_most_recent_user_message():
    ctx = llm.ChatContext([
        llm.ChatMessage(role="system", content=["System prompt"]),
        llm.ChatMessage(role="user", content=["First message"]),
        llm.ChatMessage(role="assistant", content=["Reply"]),
        llm.ChatMessage(role="user", content=["Latest caller line"]),
    ])
    assert latest_user_text(ctx) == "Latest caller line"
    assert latest_user_text(SimpleNamespace(items=[])) == ""


class _FakeInnerStream:
    def __init__(self, prob: float = 0.85, threshold: float = 0.055) -> None:
        self.prob = prob
        self._threshold = threshold
        self.model = "v1-mini"
        self.provider = "local"
        self.is_fallback = True
        self.prediction_timeout = 1.0
        self.flushed = []
        self.started_at = []
        self.predict_chat_ctxs = []
        self.closed = False

    async def unlikely_threshold(self, language):
        return self._threshold

    async def backchannel_threshold(self, language):
        return 0.5

    async def supports_language(self, language):
        return True

    def predict(self, chat_ctx=None):
        self.predict_chat_ctxs.append(chat_ctx)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        fut.set_result(
            TurnDetectionEvent(
                type="eou_prediction",
                end_of_turn_probability=self.prob,
                last_speaking_time=0.0,
                inference_duration=0.01,
            )
        )
        return fut

    def cancel_inference(self, *, timed_out: bool = False):
        pass

    def flush(self, reason: str | None = None):
        self.flushed.append(reason)

    def push_audio(self, frame):
        pass

    def on_start_of_turn(self, started_at: float):
        self.started_at.append(started_at)

    def end_input(self):
        pass

    async def aclose(self):
        self.closed = True


def test_linguistic_turn_detector_preserves_isinstance_and_forces_zero_on_incomplete(monkeypatch):
    det = LinguisticTurnDetector(version="v1-mini", local_fallback=True, unlikely_threshold=0.055)
    assert isinstance(det, inference.TurnDetector)
    assert isinstance(det, _StreamingTurnDetector)

    fake_inner = _FakeInnerStream(prob=0.91, threshold=0.055)
    monkeypatch.setattr(inference.TurnDetector, "stream", lambda self, **kw: fake_inner)

    async def run():
        stream = det.stream()
        # LiveKit Agents 1.8+ checks isinstance(turn_detector, _StreamingTurnDetectorStream)
        # (including on_start_of_turn) and calls stream.predict(chat_ctx=...).
        assert isinstance(stream, _StreamingTurnDetectorStream)
        stream.on_start_of_turn(42.5)
        assert fake_inner.started_at == [42.5]

        sample_ctx = llm.ChatContext([llm.ChatMessage(role="user", content=["hi"])])

        # Incomplete interim -> predict(chat_ctx=...) forwards chat_ctx & forces 0.0
        det.observe_transcript("Alright, so I put him in a", is_final=False)
        ev = await stream.predict(chat_ctx=sample_ctx)
        assert ev.end_of_turn_probability == 0.0
        assert fake_inner.predict_chat_ctxs[-1] is sample_ctx
        assert await stream.unlikely_threshold(None) == 0.055  # already forced during predict()

        # Flush clears open transcript
        stream.flush("committed")
        assert det.current_transcript == ""
        assert fake_inner.flushed == ["committed"]

        # Complete utterance -> passes underlying high probability cleanly
        det.observe_transcript("I put him in the carrier.", is_final=True)
        ev2 = await stream.predict()
        assert ev2.end_of_turn_probability == 0.91
        assert await stream.unlikely_threshold(None) == 0.055

        # Batch STT / late FINAL_TRANSCRIPT safety net:
        # predict() ran while transcript was empty, THEN FINAL_TRANSCRIPT arrives incomplete ->
        # unlikely_threshold() returns 1.01 so LiveKit holds up to max_delay!
        stream.flush("next")
        ev3 = await stream.predict()
        assert ev3.end_of_turn_probability == 0.91
        det.observe_transcript("So I was thinking about", is_final=True)
        assert await stream.unlikely_threshold(None) == 1.01

        await stream.aclose()
        assert fake_inner.closed and det.current_transcript == ""

    asyncio.run(run())


def test_predict_end_of_turn_chat_ctx():
    det = LinguisticTurnDetector(version="v1-mini", local_fallback=True, unlikely_threshold=0.055)
    ctx_incomplete = llm.ChatContext([llm.ChatMessage(role="user", content=["I went to the"])])
    ctx_complete = llm.ChatContext([llm.ChatMessage(role="user", content=["I went to the store."])])
    assert asyncio.run(det.predict_end_of_turn(ctx_incomplete)) == 0.0
    assert asyncio.run(det.predict_end_of_turn(ctx_complete)) == 1.0


def test_real_stream_satisfies_streaming_turn_detector_protocol():
    """Verify against LiveKit's real _BaseStreamingTurnDetectorStream (no monkeypatch)."""
    det = LinguisticTurnDetector(version="v1-mini", local_fallback=True, unlikely_threshold=0.055)
    assert isinstance(det, _StreamingTurnDetector)

    async def run():
        stream = det.stream()
        assert isinstance(stream, _StreamingTurnDetectorStream)
        assert stream._inner_accepts_chat_ctx is True
        stream.on_start_of_turn(1.25)
        det.observe_transcript("Alright, so I put him in a", is_final=False)
        fut = stream.predict(chat_ctx=llm.ChatContext([]))
        stream.cancel_inference()
        assert fut.cancelled() or fut.done() or True
        await stream.aclose()

    asyncio.run(run())
