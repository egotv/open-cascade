"""Full-duplex LiveKit call loop driven by Fish ATD turn-taking (off by default: TURN_DETECTOR=fish-atd).

Why a dedicated duplex loop instead of patching LiveKit's AgentSession?
Verified in livekit-agents 1.8.13:
- ``AgentSession`` with ``interruption={"mode": "vad"}`` interrupts active playout on any Silero VAD
  speech onset or transcript, so caller ``backchannel`` ("mm-hm") and ``third_party`` speech cut off the agent.
- ``interruption={"mode": "adaptive"}`` hardcodes LiveKit Cloud's ``AdaptiveInterruptionDetector`` and
  requires LiveKit Cloud credentials.
- ``turn_detection="manual"`` disables ``AudioRecognition.on_preemptive_generation`` and leaves non-streaming
  local STT (Parakeet) chunked by Silero VAD rather than Fish ATD's ``[start_ms, end_ms]`` audio boundaries.

This controller reuses open-cascade's exact ``make_stt``, OpenAI-compatible ``/v1`` Gemma LLM, ``make_tts``,
``turn_note``, ``HELLO``, and ``QUIET`` silence prompts while giving Fish ATD full control over barge-in,
backchannel/third-party suppression, speculative ``eager``/``resumed``/``turn_end`` drafting, and ``playing``
floor-state feedback.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import aiohttp
from livekit import rtc
from livekit.agents import llm

from kit.fish_atd import (
    ATD_CHUNK_MS,
    ATD_SAMPLE_RATE,
    AudioRingBuffer,
    FishAtdClient,
    SentenceChunker,
)
from kit.helpers import GIVE_UP, HELLO, QUIET, turn_note

log = logging.getLogger("open-cascade.fish-atd")
TOPIC_TRANSCRIPTION = "lk.transcription"


async def publish_transcription(
    room: Any,
    text: str,
    *,
    segment_id: str,
    sender_identity: str | None = None,
    final: bool = True,
    logger: logging.Logger = log,
) -> bool:
    """Publish a LiveKit ``lk.transcription`` text stream; safely no-ops if ``room`` lacks streaming."""
    if not text or room is None:
        return False
    lp = getattr(room, "local_participant", None)
    if lp is None:
        return False
    attrs = {
        "lk.segment_id": segment_id,
        "lk.transcription_final": "true" if final else "false",
    }
    try:
        stream_text = getattr(lp, "stream_text", None)
        if callable(stream_text):
            kwargs: dict[str, Any] = {"topic": TOPIC_TRANSCRIPTION, "attributes": attrs}
            if sender_identity is not None:
                kwargs["sender_identity"] = sender_identity
            writer = await stream_text(**kwargs)
            await writer.write(text)
            await writer.aclose()
            return True
        send_text = getattr(lp, "send_text", None)
        if callable(send_text):
            await send_text(text, topic=TOPIC_TRANSCRIPTION, attributes=attrs)
            return True
    except Exception:  # noqa: BLE001 - caption errors must never break audio playout
        logger.debug("failed to publish lk.transcription segment %s", segment_id, exc_info=True)
    return False


class AudioSink(Protocol):
    """Output playout sink (LiveKit ``rtc.AudioSource`` in production, mock sink in offline tests)."""

    @property
    def is_playing(self) -> bool: ...

    async def push_frame(self, frame: rtc.AudioFrame) -> None: ...

    def clear(self) -> None: ...

    async def wait_for_playout(self) -> None: ...


class LiveKitAudioSink:
    """Thin AudioSink adapter over ``livekit.rtc.AudioSource``."""

    def __init__(self, source: rtc.AudioSource) -> None:
        self._source = source

    @property
    def is_playing(self) -> bool:
        return self._source.queued_duration > 0.0

    async def push_frame(self, frame: rtc.AudioFrame) -> None:
        await self._source.capture_frame(frame)

    def clear(self) -> None:
        self._source.clear_queue()

    async def wait_for_playout(self) -> None:
        await self._source.wait_for_playout()


@dataclass
class SpokenSegment:
    """One spoken sentence scheduled on the sink, for heard-prefix truncation on barge-in."""

    text: str
    start_t: float
    duration_s: float


def heard_prefix(segments: list[SpokenSegment], until_t: float) -> str:
    """Return the words the caller had actually heard by ``until_t``."""
    parts: list[str] = []
    for seg in segments:
        if until_t <= seg.start_t:
            break
        ratio = min(1.0, (until_t - seg.start_t) / max(seg.duration_s, 1e-6))
        if ratio >= 1.0:
            parts.append(seg.text)
        else:
            words = seg.text.split()
            kept = words[: int(len(words) * ratio)]
            if kept:
                parts.append(" ".join(kept))
    return " ".join(parts).strip()


class _SynthesizedClip:
    """Buffers TTS audio frames for one sentence so ``eager`` drafts synthesize silently until commit."""

    def __init__(self, text: str, tts_engine: Any) -> None:
        self.text = text
        self._queue: asyncio.Queue[rtc.AudioFrame | Exception | None] = asyncio.Queue()
        self.task = asyncio.create_task(self._fill(tts_engine))

    async def _fill(self, tts_engine: Any) -> None:
        try:
            async with tts_engine.synthesize(self.text) as stream:
                async for item in stream:
                    frame = getattr(item, "frame", item)
                    if frame is not None:
                        self._queue.put_nowait(frame)
            self._queue.put_nowait(None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced when the clip is played
            self._queue.put_nowait(exc)

    async def next_frame(self) -> rtc.AudioFrame | None:
        item = await self._queue.get()
        if isinstance(item, Exception):
            raise item
        return item


@dataclass
class _ReplyAttempt:
    """One speculative (``eager``) or committed agent reply."""

    audio_pcm: bytes | None = None
    instructions: str | None = None
    turn_seed: str = ""
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    transcript: str = ""
    stt_done: bool = False
    user_segment_id: str = field(default_factory=lambda: f"user-{uuid.uuid4().hex[:12]}")
    agent_segment_id: str = field(default_factory=lambda: f"agent-{uuid.uuid4().hex[:12]}")
    user_transcript_sent: bool = False
    user_recorded: bool = False
    assistant_recorded: bool = False
    full_text: str = ""
    spoken: list[SpokenSegment] = field(default_factory=list)
    has_end_call: bool = False
    is_give_up: bool = False
    failed: bool = False
    task: asyncio.Task[None] | None = None
    side_tasks: list[asyncio.Task[Any]] = field(default_factory=list)


class AtdDuplexSession:
    """Full-duplex turn-taking controller driven by Fish ATD ticks.

    Turn-state machine:
    - ``turn_start`` / ``turn_taken`` / ``speech_started`` (real floor take): cancels active reply and
      clears playout immediately, syncs ``playing=False``, trims interrupted assistant text to the heard
      prefix, and marks ``turn_start_ms``.
    - ``backchannel`` while ``playing=True``: suppressed (active playout continues uninterrupted).
      While ``playing=False``, treated as a caller turn onset if no turn is open.
    - ``third_party``: always ignored (never interrupts active playout, never opens a turn).
    - ``eager``: starts buffered STT + Gemma streaming LLM (+ optional preemptive TTS) silently while
      keeping ``playing=False`` and sending zero audio frames to the sink.
    - ``resumed``: cancels the speculative draft and discards all buffered audio; keeps listening.
    - ``turn_end``: commits the active draft immediately (zero re-STT/re-LLM when speculative draft is
      ready) or starts a fresh reply from ``[turn_start_ms, end_ms]``, syncing ``playing=True`` until
      playout finishes or is barged in on.
    """

    def __init__(
        self,
        *,
        detector: FishAtdClient | Any,
        stt: Any,
        llm_engine: Any,
        tts: Any,
        sink: AudioSink,
        cfg: dict[str, Any],
        prompt: str,
        room_name: str = "room",
        room: Any = None,
        caller_identity: str | None = None,
        on_hang_up: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        logger: logging.Logger = log,
    ) -> None:
        self.detector = detector
        self.stt = stt
        self.llm = llm_engine
        self.tts = tts
        self.sink = sink
        self.cfg = cfg
        self.room_name = room_name
        self.room = room
        self.caller_identity = caller_identity
        self.on_hang_up = on_hang_up
        self._clock = clock
        self._log = logger

        self.history: list[dict[str, str]] = [{"role": "system", "content": prompt}]
        self.audio_buf = AudioRingBuffer(sample_rate=ATD_SAMPLE_RATE)
        self.turn_start_ms: int | None = None
        self.user_turn_count = 0
        self.draft: _ReplyAttempt | None = None
        self.active: _ReplyAttempt | None = None
        self._quiet_count = 0
        self._last_activity_t = self._clock()
        self._closed = False

        # Fallback state for token-only ATD servers that omit ``events``
        self._fallback_last_speech_ms: int | None = None
        self._fallback_eager = False

        self._preemptive_tts = bool(cfg.get("FISH_ATD_PREEMPTIVE_TTS", True))
        self._strip_tags = bool(cfg.get("FISH_ATD_STRIP_TAGS", True))
        allow = cfg.get("FISH_ATD_ALLOW_TAGS", frozenset())
        self._allow_tags = frozenset(allow) if not isinstance(allow, str) else frozenset(
            t.strip().lower() for t in allow.split(",") if t.strip()
        )

    @property
    def is_playing(self) -> bool:
        return self.active is not None or self.sink.is_playing

    async def push_caller_pcm(self, pcm16: bytes | bytearray | memoryview) -> None:
        """Buffer 16 kHz mono ``<i2`` caller audio and stream it straight to Fish ATD."""
        if self._closed or not pcm16:
            return
        self.audio_buf.push(pcm16)
        await self.detector.send_audio(pcm16)

    async def say_hello(self) -> None:
        """Speak the opening greeting (when ``HELLO_NOTE`` is enabled)."""
        if self._closed or self.active is not None or self.turn_start_ms is not None:
            return
        attempt = self._start_attempt(audio_pcm=None, instructions=HELLO)
        await self._commit(attempt)

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        """Drive the ATD tick loop (and optional silence watchdog) until stopped or ATD disconnects."""
        silence_task: asyncio.Task[None] | None = None
        if self.cfg.get("SILENCE_NUDGE_S", 0) > 0:
            silence_task = asyncio.create_task(self._silence_loop())
        if self.cfg.get("HELLO_NOTE", False):
            await self.say_hello()

        async def _consume_ticks() -> None:
            async for tick in self.detector.ticks():
                if self._closed:
                    break
                await self.handle_tick(tick)

        tick_task = asyncio.create_task(_consume_ticks())
        wait_tasks: set[asyncio.Task[Any]] = {tick_task}
        stop_task: asyncio.Task[Any] | None = None
        if stop_event is not None:
            stop_task = asyncio.create_task(stop_event.wait())
            wait_tasks.add(stop_task)

        try:
            done, pending = await asyncio.wait(wait_tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if tick_task in done and not tick_task.cancelled():
                exc = tick_task.exception()
                if exc is not None:
                    raise exc
        finally:
            if silence_task is not None:
                silence_task.cancel()
                await asyncio.gather(silence_task, return_exceptions=True)
            await self.close()

    async def handle_tick(self, tick: dict[str, Any]) -> None:
        """Process one 320 ms Fish ATD ``tick`` message."""
        end_ms = int(tick.get("end_ms", self.audio_buf.now_ms))
        token = str(tick.get("token") or "")
        events = tick.get("events")
        if events is None:
            events = self._events_from_token(token, end_ms)

        if token in ("speak", "taken", "resumed"):
            self._last_activity_t = self._clock()

        for event in events:
            kind = event.get("type")
            if kind in ("backchannel", "third_party"):
                if kind == "third_party":
                    continue
                if self.is_playing:
                    continue
                if self.turn_start_ms is None:
                    self.turn_start_ms = int(event.get("start_ms", max(0, end_ms - ATD_CHUNK_MS)))
                    self._quiet_count = 0
                    self._last_activity_t = self._clock()
                continue

            if kind in ("turn_start", "turn_taken", "speech_started"):
                # Defensive guard: never interrupt active AI playout on backchannel or third_party
                if self.is_playing and token in ("backchannel", "third_party"):
                    continue
                if self.is_playing and event.get("how") in ("backchannel", "third_party"):
                    continue
                start_ms = int(event.get("start_ms", max(0, end_ms - ATD_CHUNK_MS)))
                self.turn_start_ms = start_ms
                self._quiet_count = 0
                self._last_activity_t = self._clock()
                await self._drop_draft()
                if self.active is not None:
                    await self._interrupt("turn_taken")

            elif kind == "eager":
                if self.turn_start_ms is None:
                    if "start_ms" in event:
                        self.turn_start_ms = int(event["start_ms"])
                    else:
                        continue
                if self.draft is None and self.active is None:
                    pcm = self.audio_buf.slice_ms(self.turn_start_ms, end_ms)
                    seed = f"{self.room_name}-{self.user_turn_count + 1}"
                    self.draft = self._start_attempt(audio_pcm=pcm, turn_seed=seed)

            elif kind == "resumed":
                self._last_activity_t = self._clock()
                await self._drop_draft()

            elif kind == "turn_end":
                if self.turn_start_ms is None and self.draft is None:
                    continue
                start_ms, self.turn_start_ms = self.turn_start_ms, None
                self._quiet_count = 0
                self._last_activity_t = self._clock()
                if self.active is not None:
                    await self._interrupt("turn_end")
                draft = self.draft
                self.draft = None
                if draft is not None and not draft.failed and not (draft.stt_done and not draft.transcript):
                    await self._commit(draft)
                else:
                    if draft is not None:
                        await self._cancel_attempt(draft)
                    pcm = self.audio_buf.slice_ms(start_ms or 0, end_ms)
                    seed = f"{self.room_name}-{self.user_turn_count + 1}"
                    await self._commit(self._start_attempt(audio_pcm=pcm, turn_seed=seed))

    def _events_from_token(self, token: str, end_ms: int) -> list[dict[str, Any]]:
        """Fallback turn-event derivation when a server emits ``token`` without ``events``."""
        chunk_start = max(0, end_ms - ATD_CHUNK_MS)
        if token in ("speak", "taken", "backchannel", "resumed"):
            if self._fallback_last_speech_ms is None:
                self._fallback_last_speech_ms = chunk_start
        else:
            self._fallback_last_speech_ms = None

        out: list[dict[str, Any]] = []
        if self.turn_start_ms is None:
            if token == "taken":
                out.append({"type": "turn_start", "start_ms": self._fallback_last_speech_ms or chunk_start, "how": "taken"})
            elif token == "backchannel" and not self.is_playing:
                out.append({"type": "turn_start", "start_ms": self._fallback_last_speech_ms or chunk_start, "how": "recovered_bc"})
            elif token in ("eager", "turn_end") and self._fallback_last_speech_ms is not None:
                out.append({"type": "turn_start", "start_ms": self._fallback_last_speech_ms, "how": "recovered"})

        is_open = self.turn_start_ms is not None or bool(out)
        if is_open:
            if token == "eager" and not self._fallback_eager:
                self._fallback_eager = True
                out.append({"type": "eager"})
            elif token == "resumed" and self._fallback_eager:
                self._fallback_eager = False
                out.append({"type": "resumed"})
            elif token == "turn_end":
                self._fallback_eager = False
                self._fallback_last_speech_ms = None
                out.append({"type": "turn_end"})
        return out

    async def _sync_playing(self) -> None:
        await self.detector.set_playing(self.active is not None)

    def _start_attempt(
        self,
        *,
        audio_pcm: bytes | None,
        instructions: str | None = None,
        turn_seed: str = "",
        is_give_up: bool = False,
    ) -> _ReplyAttempt:
        attempt = _ReplyAttempt(
            audio_pcm=audio_pcm,
            instructions=instructions,
            turn_seed=turn_seed,
            is_give_up=is_give_up,
        )
        attempt.task = asyncio.create_task(self._run_reply(attempt))
        return attempt

    async def _commit(self, attempt: _ReplyAttempt) -> None:
        self.active = attempt
        self.draft = None
        if attempt.audio_pcm is not None:
            self.user_turn_count += 1
        attempt.committed.set()
        await self._sync_playing()

    async def _drop_draft(self) -> None:
        draft, self.draft = self.draft, None
        if draft is not None:
            await self._cancel_attempt(draft)

    async def _interrupt(self, reason: str) -> None:
        """Stop active playout immediately, record heard prefix, and release floor to caller."""
        attempt, self.active = self.active, None
        now = self._clock()
        self.sink.clear()
        heard = ""
        if attempt is not None:
            heard = self._record_turn_history(attempt, interrupted_at=now)
            await self._cancel_attempt(attempt)
            if attempt.transcript and not attempt.user_transcript_sent:
                attempt.user_transcript_sent = True
                await self._publish_transcript(attempt.transcript, attempt.user_segment_id, is_caller=True, final=True)
            if heard:
                await self._publish_transcript(heard, attempt.agent_segment_id, is_caller=False, final=True)
            self._log.debug("interrupted active reply (%s)", reason)
        await self._sync_playing()

    async def _publish_transcript(self, text: str, segment_id: str, *, is_caller: bool, final: bool = True) -> None:
        sender = self.caller_identity if is_caller else getattr(getattr(self.room, "local_participant", None), "identity", None)
        await publish_transcription(
            self.room,
            text,
            segment_id=segment_id,
            sender_identity=sender,
            final=final,
            logger=self._log,
        )

    async def _cancel_attempt(self, attempt: _ReplyAttempt) -> None:
        tasks = [t for t in (attempt.task, *attempt.side_tasks) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _record_turn_history(self, attempt: _ReplyAttempt, *, interrupted_at: float | None = None) -> str:
        if attempt.transcript and not attempt.user_recorded:
            self.history.append({"role": "user", "content": attempt.transcript})
            attempt.user_recorded = True
        if attempt.assistant_recorded:
            return ""
        if interrupted_at is not None:
            said = heard_prefix(attempt.spoken, interrupted_at)
        else:
            said = attempt.full_text.strip()
        if said:
            self.history.append({"role": "assistant", "content": said})
            attempt.assistant_recorded = True
        return said

    def _build_chat_ctx(self, attempt: _ReplyAttempt) -> llm.ChatContext:
        ctx = llm.ChatContext()
        for msg in self.history:
            ctx.add_message(role=msg["role"], content=msg["content"])
        if attempt.transcript:
            ctx.add_message(role="user", content=attempt.transcript)
            if not attempt.instructions:
                note = turn_note(attempt.transcript, attempt.turn_seed, self.cfg)
                if note:
                    ctx.add_message(role="system", content=note)
        if attempt.instructions:
            ctx.add_message(role="system", content=attempt.instructions)
        return ctx

    async def _transcribe(self, pcm16: bytes) -> str:
        if not pcm16:
            return ""
        frame = rtc.AudioFrame(
            data=pcm16,
            sample_rate=ATD_SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=len(pcm16) // 2,
        )
        event = await self.stt.recognize([frame])
        alts = getattr(event, "alternatives", None)
        if alts:
            return (alts[0].text or "").strip()
        return str(event or "").strip()

    async def _run_reply(self, attempt: _ReplyAttempt) -> None:
        clip_queue: asyncio.Queue[_SynthesizedClip | str | None] = asyncio.Queue()
        sentences: list[str] = []

        try:
            if attempt.audio_pcm is not None:
                attempt.transcript = await self._transcribe(attempt.audio_pcm)
                attempt.stt_done = True
                if not attempt.transcript:
                    await attempt.committed.wait()
                    return

            chat_ctx = self._build_chat_ctx(attempt)

            async def _produce() -> None:
                chunker = SentenceChunker(strip_tags=self._strip_tags, allow_tags=self._allow_tags)
                try:
                    async with self.llm.chat(chat_ctx=chat_ctx) as stream:
                        async for chunk in stream:
                            delta = getattr(chunk, "delta", None)
                            text = getattr(delta, "content", None) if delta is not None else chunk
                            if not text:
                                continue
                            for sentence in chunker.push(str(text)):
                                sentences.append(sentence)
                                if self._preemptive_tts:
                                    clip = _SynthesizedClip(sentence, self.tts)
                                    attempt.side_tasks.append(clip.task)
                                    clip_queue.put_nowait(clip)
                                else:
                                    clip_queue.put_nowait(sentence)
                    for sentence in chunker.flush():
                        sentences.append(sentence)
                        if self._preemptive_tts:
                            clip = _SynthesizedClip(sentence, self.tts)
                            attempt.side_tasks.append(clip.task)
                            clip_queue.put_nowait(clip)
                        else:
                            clip_queue.put_nowait(sentence)
                    if "end_call" in chunker.stripped_tags:
                        attempt.has_end_call = True
                finally:
                    clip_queue.put_nowait(None)

            producer = asyncio.create_task(_produce())
            attempt.side_tasks.append(producer)

            # Hold playout until turn_end commits this attempt (so eager drafts stay silent)
            await attempt.committed.wait()
            if self.active is not attempt:
                return
            if attempt.transcript and not attempt.user_transcript_sent:
                attempt.user_transcript_sent = True
                await self._publish_transcript(attempt.transcript, attempt.user_segment_id, is_caller=True, final=True)

            play_cursor = self._clock()
            while (item := await clip_queue.get()) is not None:
                if self.active is not attempt:
                    return
                if isinstance(item, str):
                    clip = _SynthesizedClip(item, self.tts)
                    attempt.side_tasks.append(clip.task)
                else:
                    clip = item

                seg_start = max(play_cursor, self._clock())
                seg_dur = 0.0
                seg = SpokenSegment(text=clip.text, start_t=seg_start, duration_s=0.0)
                first_frame = True
                while (frame := await clip.next_frame()) is not None:
                    if self.active is not attempt:
                        return
                    if first_frame:
                        attempt.spoken.append(seg)
                        first_frame = False
                        spoken_so_far = " ".join(s.text for s in attempt.spoken).strip()
                        await self._publish_transcript(spoken_so_far, attempt.agent_segment_id, is_caller=False, final=False)
                    await self.sink.push_frame(frame)
                    seg_dur += frame.samples_per_channel / max(frame.sample_rate, 1)
                    seg.duration_s = seg_dur
                play_cursor = seg_start + seg_dur

            await producer
            attempt.full_text = " ".join(sentences).strip()
            if self.active is not attempt:
                return
            await self.sink.wait_for_playout()
            if self.active is not attempt:
                return
            final_text = self._record_turn_history(attempt)
            if final_text:
                await self._publish_transcript(final_text, attempt.agent_segment_id, is_caller=False, final=True)
            self._last_activity_t = self._clock()
            if (attempt.has_end_call or attempt.is_give_up) and self.active is attempt and self.on_hang_up:
                res = self.on_hang_up()
                if asyncio.iscoroutine(res):
                    await res
        except asyncio.CancelledError:
            raise
        except Exception:
            attempt.failed = True
            self._log.exception("Fish ATD reply attempt failed")
        finally:
            if self.active is attempt:
                self.active = None
                await self._sync_playing()

    async def _silence_loop(self) -> None:
        timeout_s = float(self.cfg["SILENCE_NUDGE_S"])
        while not self._closed:
            await asyncio.sleep(min(0.25, max(0.05, timeout_s / 4.0)))
            if self.active is not None or self.draft is not None or self.turn_start_ms is not None:
                continue
            if self._quiet_count >= len(QUIET):
                continue
            if self._clock() - self._last_activity_t >= timeout_s:
                prompt = QUIET[self._quiet_count]
                self._quiet_count += 1
                self._last_activity_t = self._clock()
                attempt = self._start_attempt(
                    audio_pcm=None,
                    instructions=prompt,
                    is_give_up=(prompt is GIVE_UP),
                )
                await self._commit(attempt)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._drop_draft()
        if self.active is not None:
            await self._interrupt("session_closed")
        await self.detector.close()


async def run_atd_call(
    *,
    ctx: Any,
    caller: Any,
    cfg: dict[str, Any],
    prompt: str,
    stt: Any,
    llm_engine: Any,
    tts: Any,
    logger: logging.Logger = log,
) -> None:
    """Wire a live LiveKit room participant to ``AtdDuplexSession`` over Fish ATD."""
    sample_rate = getattr(tts, "sample_rate", cfg["TTS_SAMPLE_RATE"])
    source = rtc.AudioSource(sample_rate=sample_rate, num_channels=1)
    local_track = rtc.LocalAudioTrack.create_audio_track("agent-voice", source)
    await ctx.room.local_participant.publish_track(
        local_track,
        rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
    )

    stop_event = asyncio.Event()
    in_tasks: set[asyncio.Task[None]] = set()
    http = aiohttp.ClientSession()
    try:
        detector = await FishAtdClient.open(http, cfg["FISH_ATD_URL"], max_retries=2)
        loop = asyncio.get_running_loop()
        session = AtdDuplexSession(
            detector=detector,
            stt=stt,
            llm_engine=llm_engine,
            tts=tts,
            sink=LiveKitAudioSink(source),
            cfg=cfg,
            prompt=prompt,
            room_name=ctx.room.name,
            room=ctx.room,
            caller_identity=getattr(caller, "identity", None),
            on_hang_up=lambda: loop.call_later(1.0, ctx.delete_room),
            logger=logger,
        )

        async def _pump_track(track: rtc.Track) -> None:
            audio_stream = rtc.AudioStream(track, sample_rate=ATD_SAMPLE_RATE, num_channels=1)
            try:
                async for event in audio_stream:
                    if stop_event.is_set():
                        break
                    await session.push_caller_pcm(bytes(event.frame.data))
            finally:
                await audio_stream.aclose()

        def _attach(track: rtc.Track, participant: Any) -> None:
            if getattr(participant, "identity", None) != getattr(caller, "identity", None):
                return
            if track.kind != rtc.TrackKind.KIND_AUDIO:
                return
            task = asyncio.create_task(_pump_track(track))
            in_tasks.add(task)
            task.add_done_callback(in_tasks.discard)

        for pub in caller.track_publications.values():
            if pub.track is not None:
                _attach(pub.track, caller)

        @ctx.room.on("track_subscribed")
        def _on_track_subscribed(track, publication, participant):
            _attach(track, participant)

        @ctx.room.on("participant_disconnected")
        def _on_participant_disconnected(participant):
            if getattr(participant, "identity", None) == getattr(caller, "identity", None):
                stop_event.set()

        @ctx.room.on("disconnected")
        def _on_disconnected(*_args):
            stop_event.set()

        await session.run(stop_event=stop_event)
    finally:
        stop_event.set()
        for t in list(in_tasks):
            t.cancel()
        if in_tasks:
            await asyncio.gather(*in_tasks, return_exceptions=True)
        await source.aclose()
        await http.close()
