"""Streaming-STT interruption guard: prevents wordless noises, backchannels, and lone
conjunction fillers from pausing or cancelling the agent mid-sentence.

Active on streaming STT (such as Deepgram) when `WORDS_PAUSE=1`; automatically a no-op on
non-streaming batch STT (such as local Qwen3-ASR or Parakeet), where audio is only transcribed
after VAD detects end of speech.

If a future `livekit-agents` update moves the internal activity hooks, `WordsPause` cleanly
restores the SDK methods and fails open without interrupting the STT pump.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from typing import Any

from livekit.agents import stt

log = logging.getLogger("open-cascade")

# Linear-time backchannel matcher (one word boundary per token avoids catastrophic backtracking).
BACKCHANNEL_ONLY = re.compile(
    r"^\W*(?:(?:m+(?:-?h+m+)?|uh-?huh|yeah|yep|right|okay|ok)\b\W*)+$",
    re.IGNORECASE,
)
STOP_WORD = re.compile(r"^\W*(?:wait|stop|hold on|hang on)\b", re.IGNORECASE)

_WORD = re.compile(r"\w")
_NOISE_TOKEN = re.compile(
    r"m+(?:h+m+)?|h+m+|u+h+(?:h+u+h+)?|h+u+h+|u+m+|e+r+|a+h+|yeah|yep|right|okay|ok",
    re.IGNORECASE,
)
_LONE_CONJUNCTION_FILLER = re.compile(r"so|and|but|oh|u+m+|u+h+", re.IGNORECASE)

CLOCK_SLACK_SECONDS = 0.3
KEEP_SECONDS = 15.0


def _speech_shape(text: str) -> str:
    """Log-safe transcript summary (word/char count only, never raw caller text)."""
    words = re.findall(r"\w+", text or "")
    return f"{len(words)}w/{len((text or '').strip())}c"


def _noise(text: str) -> bool:
    tokens = re.findall(r"\w+", text)
    return bool(tokens) and all(_NOISE_TOKEN.fullmatch(t) for t in tokens)


def _lone_conjunction_filler(text: str) -> bool:
    tokens = re.findall(r"\w+", text)
    return len(tokens) == 1 and bool(_LONE_CONJUNCTION_FILLER.fullmatch(tokens[0]))


def meaningful(
    text: str,
    backchannel: re.Pattern[str] = BACKCHANNEL_ONLY,
    *,
    ignore_lone_conjunctions: bool = True,
) -> bool:
    """True when `text` contains real speech beyond noise, backchannels, or lone fillers."""
    if not _WORD.search(text) or backchannel.match(text) or _noise(text):
        return False
    if ignore_lone_conjunctions and _lone_conjunction_filler(text):
        return False
    return True


def _key(word: str) -> str:
    return re.sub(r"\W", "", word).lower()


class WordsPause:
    """Delays mid-sentence VAD barge-in pauses until a meaningful spoken word arrives."""

    def __init__(
        self,
        activity: Any,
        backchannel: re.Pattern[str] = BACKCHANNEL_ONLY,
        *,
        enforce: bool = True,
        ignore_lone_conjunctions: bool = True,
    ) -> None:
        self.activity = activity
        self.backchannel = backchannel
        self.enforce = bool(enforce)
        self.ignore_lone_conjunctions = bool(ignore_lone_conjunctions)
        self.off = False
        self.sound_at = 0.0
        self.spoken: list[tuple[float, str]] = []
        self.turn: list[str] = []
        self.lag: float | None = None
        self.heard_handle: Any = None
        self.timed: bool | None = None
        self.passed = False
        self.held: tuple[str, Any] | None = None
        self._interrupt = activity._interrupt_by_audio_activity
        self._start = activity.on_start_of_speech
        self._reconcile = activity._reconcile_playout_pause
        activity._interrupt_by_audio_activity = self.interrupt_by_audio_activity
        activity.on_start_of_speech = self.on_start_of_speech
        activity._reconcile_playout_pause = self.reconcile_playout_pause

    def remove(self, exc: BaseException) -> None:
        self.off = True
        for name in ("_interrupt_by_audio_activity", "on_start_of_speech", "_reconcile_playout_pause"):
            self.activity.__dict__.pop(name, None)
        log.warning("words pause off for this call, livekit-agents internals changed: %r", exc)

    def _audible(self) -> Any:
        speech = self.activity._current_speech
        recognition = self.activity._audio_recognition
        if speech is None or speech.interrupted or not speech.allow_interruptions or recognition is None:
            return None
        if recognition._agent_speaking:
            self.heard_handle = speech
            return speech
        if speech is not self.heard_handle or self.activity._paused_speech is not None:
            return None
        audio = self.activity._session.output.audio
        return speech if audio is not None and audio._pending_playback_count > 0 else None

    def _words(self) -> str:
        recognition = self.activity._audio_recognition
        began = recognition._agent_speech_started_at if recognition is not None else None
        floor = max(self.sound_at, began or 0.0) - CLOCK_SLACK_SECONDS
        return " ".join(word for at, word in self.spoken if at >= floor)

    def _log_pause(self, before: Any, via: str) -> None:
        paused = getattr(self.activity, "_paused_speech", None)
        if paused is None or paused.handle is before:
            return
        where = "mid-reply" if getattr(paused, "agent_state", None) == "speaking" else "before first audio"
        lag = "n/a" if self.lag is None else f"{self.lag:.2f}s"
        log.info(
            "words pause: paused %s via %s, words %s, lag %s",
            where,
            via,
            _speech_shape(self._words()),
            lag,
        )

    def _paused_handle(self) -> Any:
        if self.off:
            return None
        try:
            return getattr(self.activity._paused_speech, "handle", None)
        except Exception as exc:
            self.remove(exc)
            return None

    def _logged(self, before: Any, via: str) -> None:
        if self.off:
            return
        try:
            self._log_pause(before, via)
        except Exception as exc:
            self.remove(exc)

    def _wordless(self) -> Any:
        session = self.activity._session
        if getattr(session, "_aec_warmup_remaining", 0) > 0 and getattr(session, "_aec_warmup_timer", None) is not None:
            return None
        speech = self._audible()
        if speech is None or meaningful(
            self._words(),
            self.backchannel,
            ignore_lone_conjunctions=self.ignore_lone_conjunctions,
        ):
            return None
        return speech

    def interrupt_by_audio_activity(self, via: str | None = None) -> None:
        via = via or sys._getframe(1).f_code.co_name
        before = speech = None
        if not self.off:
            try:
                before = getattr(self.activity._paused_speech, "handle", None)
                speech = self._wordless() if self.activity._interruption_by_audio_activity_enabled else None
            except Exception as exc:
                self.remove(exc)
        if speech is not None:
            if self.held is None or self.held[1] is not speech:
                log.info(
                    "words pause: %s wordless sound (via %s), lag %s",
                    "ignored" if self.enforce else "log-only paused",
                    via,
                    "n/a" if self.lag is None else f"{self.lag:.2f}s",
                )
                self.held = (via, speech)
            if self.enforce:
                return
        self._interrupt()
        self._logged(before, via)

    def on_start_of_speech(self, ev: Any, speech_start_time: float) -> None:
        before = self._paused_handle()
        if not self.off:
            self.sound_at = speech_start_time
            self.held = None
        self._start(ev, speech_start_time=speech_start_time)
        self._logged(before, "on_start_of_speech")

    def reconcile_playout_pause(self, speech_handle: Any) -> None:
        before = self._paused_handle()
        self._reconcile(speech_handle)
        self._logged(before, "_reconcile_playout_pause")

    def heard(self, ev: Any) -> bool:
        """Inspect each transcript event before the SDK sees it. False = drop non-meaningful noise."""
        if self.off:
            return True
        try:
            alt = ev.alternatives[0]
            now = time.time()
            recognition = self.activity._audio_recognition
            started = recognition._input_started_at if recognition is not None else None
            end = alt.end_time if isinstance(alt.end_time, (int, float)) and alt.end_time > 0 else None
            self.lag = now - (started + end) if started is not None and end is not None else None
            self.timed = any(
                isinstance(w.end_time, (int, float))
                and isinstance(w.start_time_offset, (int, float))
                and w.end_time - w.start_time_offset > 0
                for w in (alt.words or [])
            )
            words = alt.text.split()
            same = 0
            while same < min(len(words), len(self.turn)) and _key(words[same]) == _key(self.turn[same]):
                same += 1
            self.spoken += [(now, w) for w in words[same:]]
            self.spoken = [(at, w) for at, w in self.spoken if at > now - KEEP_SECONDS]
            final = ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
            self.turn = [] if final else words
            text = alt.text
            passed, self.passed = self.passed, not final
            if self.enforce and self._audible() is not None and not (final and passed) and (
                not _WORD.search(text)
                or _noise(text)
                or self.backchannel.match(text)
                or (self.ignore_lone_conjunctions and _lone_conjunction_filler(text))
            ):
                self.passed = passed and not final
                return False
            held, self.held = self.held, None
            if held is None or not self.enforce or self._audible() is not held[1] or self._wordless() is not None:
                self.held = held if held is not None and self._audible() is held[1] else None
                return True
            self.interrupt_by_audio_activity(via=f"words after {held[0]}")
            timeout = self.activity._session.options.interruption["false_interruption_timeout"]
            if self.activity._paused_speech is not None and not recognition._speaking and timeout is not None:
                self.activity._start_false_interruption_timer(timeout)
        except Exception as exc:
            self.remove(exc)
        return True


def install_words_pause(
    activity: Any,
    *,
    enabled: bool = True,
    streaming_stt: bool = True,
    backchannel: re.Pattern[str] = BACKCHANNEL_ONLY,
    ignore_lone_conjunctions: bool = True,
) -> WordsPause | None:
    """Install `WordsPause` once per activity when enabled and using streaming STT."""
    if not enabled or not streaming_stt or activity is None:
        return None
    try:
        rule = getattr(activity, "_words_pause", None)
        if rule is None:
            rule = activity._words_pause = WordsPause(
                activity,
                backchannel,
                enforce=True,
                ignore_lone_conjunctions=ignore_lone_conjunctions,
            )
            log.info("words pause: on (ignore_lone_conjunctions=%s)", ignore_lone_conjunctions)
        elif ignore_lone_conjunctions and not rule.ignore_lone_conjunctions:
            rule.ignore_lone_conjunctions = True
        return None if rule.off else rule
    except Exception as exc:
        log.warning("words pause not installed, livekit-agents internals changed: %r", exc)
        return None
