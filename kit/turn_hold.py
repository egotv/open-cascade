"""Deterministic, zero-latency incomplete-clause detector and TurnDetector wrapper.

Audio-only `turn-detector-v1` streams raw PCM and never reads transcripts, so obvious syntactic
fragments (`"Alright. So I put him in a"`, `"It should"`, `"I've been trying to find them, but"`,
`"Before I forget,"`, `"So"`) can score above `unlikely_threshold` and commit mid-clause.

`LinguisticTurnDetector` wraps `livekit.agents.inference.TurnDetector` without breaking SDK
`isinstance(..., inference.TurnDetector)` / `_StreamingTurnDetector` checks or cloud-to-local
fallback, forcing `end_of_turn_probability = 0.0` (holding up to `max_delay`) whenever the open
caller utterance ends on an incomplete closed-class clause. Also works with non-streaming batch
STT (such as local Qwen3-ASR or Parakeet) via the `unlikely_threshold() -> 1.01` safety net when
`FINAL_TRANSCRIPT` arrives after `predict()`.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from dataclasses import replace
from typing import Any

from livekit.agents import inference
from livekit.agents.language import LanguageCode
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.voice.turn import TurnDetectionEvent

_WORD_RE = re.compile(r"[a-zA-Z']+|\d+")
_SENTENCE_END_SO_RE = re.compile(r"[.!]\s+so$", re.IGNORECASE)

_DISCOURSE_PREFIX = frozenset({
    "ok", "okay", "alright", "all", "right", "yeah", "yes", "no",
    "well", "oh", "uh", "um", "mhmm", "mm", "hmm", "hey", "wait",
    "but", "and", "so",
})

_STANDALONE_OPENERS = frozenset({
    "so", "oh", "well", "alright so", "okay so", "ok so", "wait",
    "and", "but", "or", "um", "uh", "yeah so", "mhmm so", "but yeah so",
})

_DANGLING_CLOSED = frozenset({
    # Conjunctions / subordinators
    "and", "but", "or", "so", "because", "since", "while", "although",
    "unless", "until", "whether", "if", "when",
    # Prepositions
    "to", "of", "for", "with", "into", "onto", "from", "without", "about", "by",
    # Articles / determiners / possessives
    "a", "an", "the", "my", "your", "his", "her", "our", "their", "some",
    # Auxiliaries / modals
    "is", "are", "was", "were", "been", "being", "have", "has", "had",
    "can", "could", "will", "would", "should", "must",
    # Relatives / fillers / semi-modals
    "that", "which", "just", "like", "wanna", "gonna", "gotta",
})

_UNPUNCT_CONTRACTIONS = frozenset({
    "it's", "that's", "i'm", "he's", "she's", "they're", "we're", "you're", "there's", "i've",
})

_COMPLETE_END_PAIRS = frozenset({
    ("it", "is"), ("that", "is"), ("he", "is"), ("she", "is"), ("there", "is"),
    ("you", "are"), ("they", "are"), ("we", "are"),
    ("it", "was"), ("that", "was"), ("i", "was"), ("she", "was"), ("he", "was"),
    ("they", "were"), ("we", "were"),
    ("i", "have"), ("you", "have"), ("we", "have"), ("they", "have"),
    ("i", "can"), ("you", "can"), ("i", "will"), ("i", "would"), ("i", "should"), ("i", "could"),
    ("like", "that"), ("for", "that"), ("about", "that"), ("of", "that"), ("with", "that"),
    ("on", "that"), ("in", "that"), ("at", "that"), ("do", "that"), ("get", "that"), ("all", "that"),
    ("know", "that"), ("see", "that"), ("hear", "that"), ("say", "that"),
    ("for", "her"), ("with", "her"), ("to", "her"),
})

_PERIOD_OK_TAILS = frozenset({
    "for", "with", "about", "to", "from", "by", "of",
    "that", "her", "so", "just", "like", "some",
    "is", "are", "was", "were", "have", "has", "had",
    "can", "could", "will", "would", "should", "must",
})


def is_incomplete_clause(text: str) -> bool:
    """Return True when `text` ends on an unambiguously unfinished closed-class clause."""
    s = (text or "").strip()
    if not s or s.endswith("?"):
        return False
    if s.endswith(","):
        return True
    has_terminal = s[-1] in ".!"
    words = _WORD_RE.findall(s.lower())
    if not words:
        return False
    joined = " ".join(words)
    if joined in _STANDALONE_OPENERS:
        return True
    last = words[-1]
    prev = words[-2] if len(words) >= 2 else ""
    if last == "so" and _SENTENCE_END_SO_RE.search(s):
        return all(w in _DISCOURSE_PREFIX for w in words[:-1])
    if (prev, last) in _COMPLETE_END_PAIRS:
        return False
    if last in _UNPUNCT_CONTRACTIONS:
        return not has_terminal
    if last in _DANGLING_CLOSED:
        if has_terminal and last in _PERIOD_OK_TAILS:
            return False
        return True
    return False


def latest_user_text(chat_ctx: Any) -> str:
    """Extract the newest user utterance text from a LiveKit `ChatContext` or test double."""
    items = getattr(chat_ctx, "items", None) or ()
    for item in reversed(items):
        if getattr(item, "role", None) != "user":
            continue
        text = getattr(item, "text_content", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        content = getattr(item, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            joined = " ".join(str(part) for part in content if isinstance(part, str)).strip()
            if joined:
                return joined
    return ""


class _LinguisticTurnDetectorStream:
    """Streaming wrapper around `inference.TurnDetector`'s stream satisfying `_StreamingTurnDetectorStream`."""

    def __init__(self, detector: LinguisticTurnDetector, inner: Any) -> None:
        self._detector = detector
        self._inner = inner
        self._forced_incomplete = False
        try:
            params = inspect.signature(inner.predict).parameters
            self._inner_accepts_chat_ctx = "chat_ctx" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            self._inner_accepts_chat_ctx = False

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def provider(self) -> str:
        return self._inner.provider

    @property
    def is_fallback(self) -> bool:
        return self._inner.is_fallback

    @property
    def prediction_timeout(self) -> float:
        return self._inner.prediction_timeout

    async def unlikely_threshold(self, language: LanguageCode | None) -> float | None:
        # Safety net when a final transcript arrives after `predict()` already resolved on an
        # earlier partial (or with batch local STT): returning > 1.0 forces
        # `end_of_turn_probability < unlikely_threshold` -> `max_delay` hold without another round-trip.
        if not self._forced_incomplete and is_incomplete_clause(self._detector.current_transcript):
            return 1.01
        return await self._inner.unlikely_threshold(language)

    async def backchannel_threshold(self, language: LanguageCode | None) -> float | None:
        return await self._inner.backchannel_threshold(language)

    async def supports_language(self, language: LanguageCode | None) -> bool:
        return await self._inner.supports_language(language)

    def predict(self, chat_ctx: Any = None) -> asyncio.Future[TurnDetectionEvent]:
        self._forced_incomplete = False
        if self._inner_accepts_chat_ctx:
            inner_fut = self._inner.predict(chat_ctx=chat_ctx)
        else:
            inner_fut = self._inner.predict()
        loop = inner_fut.get_loop()
        out_fut: asyncio.Future[TurnDetectionEvent] = loop.create_future()

        def _on_done(done_fut: asyncio.Future[TurnDetectionEvent]) -> None:
            if out_fut.done():
                return
            if done_fut.cancelled():
                out_fut.cancel()
                return
            exc = done_fut.exception()
            if exc is not None:
                out_fut.set_exception(exc)
                return
            ev = done_fut.result()
            if is_incomplete_clause(self._detector.current_transcript):
                self._forced_incomplete = True
                out_fut.set_result(replace(ev, end_of_turn_probability=0.0))
            else:
                out_fut.set_result(ev)

        if inner_fut.done():
            _on_done(inner_fut)
        else:
            inner_fut.add_done_callback(_on_done)
        return out_fut

    def cancel_inference(self, *, timed_out: bool = False) -> None:
        self._forced_incomplete = False
        self._inner.cancel_inference(timed_out=timed_out)

    def flush(self, reason: str | None = None) -> None:
        self._forced_incomplete = False
        self._detector.clear_transcript()
        self._inner.flush(reason=reason)

    def push_audio(self, frame: Any) -> None:
        self._inner.push_audio(frame)

    def on_start_of_turn(self, started_at: float) -> None:
        fn = getattr(self._inner, "on_start_of_turn", None)
        if fn is not None:
            fn(started_at)

    def end_input(self) -> None:
        self._inner.end_input()

    async def aclose(self) -> None:
        self._forced_incomplete = False
        self._detector.clear_transcript()
        await self._inner.aclose()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class LinguisticTurnDetector(inference.TurnDetector):
    """`inference.TurnDetector` subclass adding zero-latency incomplete-clause holds.

    Preserves `isinstance(..., inference.TurnDetector)` and `_StreamingTurnDetector` checks,
    `describe_options()`, `supports_language()`, `unlikely_threshold()`, metrics emission,
    and cloud-to-local fallback while forcing `0.0` EOT probability on incomplete clauses.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._final_transcript = ""
        self._interim_transcript = ""

    @property
    def current_transcript(self) -> str:
        return f"{self._final_transcript} {self._interim_transcript}".strip()

    def observe_transcript(self, text: str, *, is_final: bool) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if is_final:
            self._final_transcript = f"{self._final_transcript} {cleaned}".strip()
            self._interim_transcript = ""
        else:
            self._interim_transcript = cleaned

    def clear_transcript(self) -> None:
        self._final_transcript = ""
        self._interim_transcript = ""

    def stream(
        self,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> _LinguisticTurnDetectorStream:
        return _LinguisticTurnDetectorStream(self, super().stream(conn_options=conn_options))

    async def predict_end_of_turn(
        self, chat_ctx: Any, *, timeout: float | None = None
    ) -> float:
        """Direct `chat_ctx` EOT check (returns 0.0 at 0 ms when latest user turn is incomplete)."""
        if is_incomplete_clause(latest_user_text(chat_ctx)):
            return 0.0
        return 1.0
