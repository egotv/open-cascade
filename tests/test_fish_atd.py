"""Offline tests ($0, zero network, zero models) for the optional Fish ATD turn-taking bridge."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import types
from pathlib import Path

import aiohttp
from aiohttp import web
import pytest
from livekit import rtc

from kit.atd_loop import AtdDuplexSession, SpokenSegment, heard_prefix
from kit.fish_atd import (
    ATD_CHUNK_SAMPLES,
    ATD_SAMPLE_RATE,
    AudioRingBuffer,
    FishAtdClient,
    FishAtdError,
    SentenceChunker,
    normalize_atd_url,
    sanitize_for_tts,
)
from kit.helpers import config, licence_accepted

REPO = Path(__file__).parent.parent


# ── Local mock Fish ATD WebSocket server ──


class MockAtdServer:
    """In-process aiohttp WebSocket server speaking the Fish ATD wire protocol (``?sr=16000``)."""

    def __init__(self) -> None:
        self.received_sr: list[str] = []
        self.received_audio_bytes: bytearray = bytearray()
        self.playing_events: list[bool] = []
        self.connections: int = 0
        self.connected = asyncio.Event()
        self._outbound: asyncio.Queue[dict | str] = asyncio.Queue()
        self._runner: web.AppRunner | None = None
        self.url: str = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/v1/atd/session", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/v1/atd/session"

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def emit_tick(self, *, k: int, end_ms: int, token: str, events: list[dict] | None = None) -> None:
        msg: dict = {"type": "tick", "k": k, "end_ms": end_ms, "token": token}
        if events is not None:
            msg["events"] = events
        await self._outbound.put(msg)

    async def emit_error(self, code: str, message: str) -> None:
        await self._outbound.put({"type": "error", "code": code, "message": message})

    async def drop_connection(self) -> None:
        await self._outbound.put("__DROP__")

    async def _handler(self, request: web.Request) -> web.StreamResponse:
        self.connections += 1
        self.received_sr.append(request.query.get("sr", ""))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.connected.set()

        async def _sender() -> None:
            while not ws.closed:
                item = await self._outbound.get()
                if item == "__DROP__":
                    await ws.close()
                    return
                await ws.send_str(json.dumps(item))

        send_task = asyncio.create_task(_sender())
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    self.received_audio_bytes.extend(msg.data)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get("type") == "playing":
                        self.playing_events.append(bool(data["value"]))
        finally:
            send_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await send_task
        return ws


# ── Offline stand-ins for STT, Gemma streaming LLM, TTS, and AudioSink ──


class FakeSTT:
    def __init__(self, responses: list[str] | None = None, delay_s: float = 0.0) -> None:
        self.responses = list(responses or ["hello there"])
        self.delay_s = delay_s
        self.calls: list[bytes] = []

    async def recognize(self, frames: list[rtc.AudioFrame]):
        pcm = b"".join(bytes(f.data) for f in frames)
        self.calls.append(pcm)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        text = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        alt = types.SimpleNamespace(text=text)
        return types.SimpleNamespace(alternatives=[alt])


class _FakeLLMStream:
    def __init__(self, deltas: list[str], delay_s: float = 0.0) -> None:
        self._deltas = deltas
        self._delay_s = delay_s

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for piece in self._deltas:
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            yield types.SimpleNamespace(delta=types.SimpleNamespace(content=piece))


class FakeLLM:
    def __init__(self, replies: list[list[str]], delay_s: float = 0.0) -> None:
        self._replies = list(replies)
        self.delay_s = delay_s
        self.calls: list[list[tuple[str, str]]] = []
        self.started = asyncio.Event()

    def chat(self, *, chat_ctx):
        msgs = [(getattr(m, "role", ""), getattr(m, "text_content", "")) for m in chat_ctx.items]
        self.calls.append(msgs)
        self.started.set()
        deltas = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        return _FakeLLMStream(deltas, delay_s=self.delay_s)


class _FakeTTSStream:
    def __init__(self, text: str, frame_ms: int, n_frames: int, delay_s: float) -> None:
        self._text = text
        self._frame_ms = frame_ms
        self._n_frames = n_frames
        self._delay_s = delay_s

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        samples = 24000 * self._frame_ms // 1000
        for _ in range(self._n_frames):
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            frame = rtc.AudioFrame(
                data=b"\x01\x00" * samples,
                sample_rate=24000,
                num_channels=1,
                samples_per_channel=samples,
            )
            yield types.SimpleNamespace(frame=frame)


class FakeTTS:
    sample_rate = 24000

    def __init__(self, *, frame_ms: int = 100, n_frames: int = 2, delay_s: float = 0.0) -> None:
        self.frame_ms = frame_ms
        self.n_frames = n_frames
        self.delay_s = delay_s
        self.synthesized: list[str] = []
        self.first_started = asyncio.Event()

    def synthesize(self, text: str):
        self.synthesized.append(text)
        self.first_started.set()
        return _FakeTTSStream(text, self.frame_ms, self.n_frames, self.delay_s)


class FakeAudioSink:
    """In-memory AudioSink with optional playout hold gate for deterministic barge-in/backchannel tests."""

    def __init__(self, *, hold_playout: bool = False) -> None:
        self.frames: list[rtc.AudioFrame] = []
        self.clears: int = 0
        self._playing = False
        self._hold_playout = hold_playout
        self.release_playout = asyncio.Event()
        if not hold_playout:
            self.release_playout.set()
        self.first_frame_event = asyncio.Event()

    @property
    def is_playing(self) -> bool:
        return self._playing

    async def push_frame(self, frame: rtc.AudioFrame) -> None:
        self._playing = True
        self.frames.append(frame)
        self.first_frame_event.set()

    def clear(self) -> None:
        self.clears += 1
        self._playing = False

    async def wait_for_playout(self) -> None:
        if self._hold_playout:
            await self.release_playout.wait()
        self._playing = False


def _pcm_ms(ms: int, value: bytes = b"\x02\x00") -> bytes:
    samples = ATD_SAMPLE_RATE * ms // 1000
    return value * samples


def _base_atd_cfg(url: str, **overrides) -> dict:
    env = {
        "TURN_DETECTOR": "fish-atd",
        "FISH_ATD_URL": url,
        "ACCEPT_LICENCES": "fish-atd",
        "HELLO_NOTE": "0",
        "SILENCE_NUDGE_S": "0",
        "SIZE_NOTE": "0",
        **overrides,
    }
    return config(env)


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.01)


# ── 1. Unit tests: URL normalization, AudioRingBuffer, SentenceChunker & tag safety ──


def test_normalize_atd_url():
    assert normalize_atd_url("ws://127.0.0.1:9300/v1/atd/session") == "ws://127.0.0.1:9300/v1/atd/session?sr=16000"
    assert normalize_atd_url("wss://atd.example/ws?foo=1&sr=8000") == "wss://atd.example/ws?foo=1&sr=16000"
    with pytest.raises(ValueError, match="ws:// or wss://"):
        normalize_atd_url("http://127.0.0.1:9300/v1/atd/session")


def test_audio_ring_buffer_slices_and_trims():
    buf = AudioRingBuffer(sample_rate=16000, max_seconds=1.0)
    buf.push(_pcm_ms(600, b"\x01\x00"))
    buf.push(_pcm_ms(600, b"\x02\x00"))
    assert buf.now_ms == 1200
    # First 200 ms trimmed because max_seconds=1.0; [200, 600] is 400 ms of 0x0001
    part1 = buf.slice_ms(200, 600)
    assert len(part1) == (400 * 16) * 2 and set(part1[0::2]) == {1}
    # [600, 1000] is 400 ms of 0x0002
    part2 = buf.slice_ms(600, 1000)
    assert len(part2) == (400 * 16) * 2 and set(part2[0::2]) == {2}


def test_sentence_chunker_and_tag_safety():
    # Strips [end_call] even when split across streaming deltas; preserves decimals
    chunker = SentenceChunker(strip_tags=True, allow_tags=frozenset({"laughter"}))
    out = []
    for delta in ["It costs 12.50 ", "today. [laughter] ", "Okay bye now! [end_", "call]"]:
        out.extend(chunker.push(delta))
    out.extend(chunker.flush())
    assert out == ["It costs 12.50 today.", "[laughter] Okay bye now!"]
    assert chunker.stripped_tags == ["end_call"]

    # Tag-only output is never spoken
    only_tag = SentenceChunker(strip_tags=True)
    assert only_tag.push("[end_call]") == []
    assert only_tag.flush() == []
    assert only_tag.stripped_tags == ["end_call"]

    # Configurable strip_tags=False keeps tags verbatim
    clean, stripped = sanitize_for_tts("Bye [end_call]", strip_tags=False)
    assert clean == "Bye [end_call]" and stripped == []


def test_heard_prefix_truncates_by_playout_time():
    segs = [
        SpokenSegment("First whole sentence.", start_t=10.0, duration_s=1.0),
        SpokenSegment("one two three four", start_t=11.0, duration_s=2.0),
    ]
    assert heard_prefix(segs, 10.0) == ""
    assert heard_prefix(segs, 11.0) == "First whole sentence."
    assert heard_prefix(segs, 12.0) == "First whole sentence. one two"
    assert heard_prefix(segs, 14.0) == "First whole sentence. one two three four"


# ── 2. FishAtdClient wire protocol, error surfacing & reconnect ──


def test_fish_atd_client_wire_protocol_and_error_and_reconnect():
    async def run():
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url, max_retries=1, retry_delay=0.02)
                await server.connected.wait()
                assert server.received_sr == ["16000"]

                # Binary PCM16 + deduplicated playing control frames
                pcm = b"\x05\x00" * ATD_CHUNK_SAMPLES
                await client.send_audio(pcm)
                await client.set_playing(True)
                await client.set_playing(True)  # duplicate suppressed
                await server.emit_tick(k=0, end_ms=320, token="silent", events=[])

                got = []
                ticks_it = client.ticks()
                got.append(await anext(ticks_it))
                assert got[0]["k"] == 0 and got[0]["end_ms"] == 320
                await _wait_until(lambda: len(server.received_audio_bytes) == len(pcm))
                assert server.playing_events == [True]

                # Drop connection: client reconnects automatically and re-syncs playing=True
                await server.drop_connection()
                await server.emit_tick(k=1, end_ms=640, token="silent", events=[])
                got.append(await anext(ticks_it))
                assert got[1]["k"] == 1
                assert server.connections == 2
                await _wait_until(lambda: server.playing_events == [True, True])

                # Server error frame surfaces FishAtdError
                await server.emit_error("internal", "engine exploded")
                with pytest.raises(FishAtdError, match="engine exploded"):
                    await anext(ticks_it)
                await client.close()
        finally:
            await server.stop()

    asyncio.run(run())


# ── 3. End-to-end mock ATD server -> AtdDuplexSession turn-taking scenarios ──


def test_backchannel_and_third_party_do_not_interrupt_active_playout():
    async def run():
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url)
                stt = FakeSTT(["tell me a story"])
                llm_engine = FakeLLM([["Sure thing, ", "here is the first part. ", "And here is the ending."]])
                tts = FakeTTS(frame_ms=100, n_frames=2)
                sink = FakeAudioSink(hold_playout=True)
                cfg = _base_atd_cfg(server.url)
                session = AtdDuplexSession(
                    detector=client, stt=stt, llm_engine=llm_engine, tts=tts, sink=sink, cfg=cfg, prompt="You are Mika."
                )
                stop = asyncio.Event()
                loop_task = asyncio.create_task(session.run(stop_event=stop))

                # Caller completes turn 1 -> agent begins playing and holds playout open
                await session.push_caller_pcm(_pcm_ms(640))
                await server.emit_tick(k=0, end_ms=320, token="taken", events=[{"type": "turn_start", "start_ms": 0, "how": "taken"}])
                await server.emit_tick(k=1, end_ms=640, token="turn_end", events=[{"type": "turn_end", "trigger": "model"}])
                await asyncio.wait_for(sink.first_frame_event.wait(), timeout=2.0)
                await _wait_until(lambda: server.playing_events == [True])

                # While AI is playing: caller says "mm-hm" (backchannel) AND TV speaks (third_party)
                await session.push_caller_pcm(_pcm_ms(640))
                await server.emit_tick(k=2, end_ms=960, token="backchannel", events=[])
                await server.emit_tick(k=3, end_ms=1280, token="backchannel", events=[{"type": "backchannel"}])
                await server.emit_tick(k=4, end_ms=1600, token="third_party", events=[])
                await server.emit_tick(k=5, end_ms=1920, token="third_party", events=[{"type": "third_party"}])
                await asyncio.sleep(0.05)

                # Playout was NEVER cleared, active reply is still running, playing is still True
                assert sink.clears == 0
                assert session.active is not None
                assert server.playing_events == [True]

                # Let playout drain naturally -> playing flips to False and full reply lands in history
                sink.release_playout.set()
                await _wait_until(lambda: session.active is None)
                await _wait_until(lambda: server.playing_events == [True, False])
                assert session.history[-1] == {
                    "role": "assistant",
                    "content": "Sure thing, here is the first part. And here is the ending.",
                }
                assert len(stt.calls) == 1

                stop.set()
                await loop_task
        finally:
            await server.stop()

    asyncio.run(run())


def test_turn_taken_barges_in_cancels_playout_and_truncates_history():
    async def run():
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url)
                stt = FakeSTT(["tell me everything", "hold on stop"])
                llm_engine = FakeLLM([
                    ["First sentence heard completely. ", "Second sentence gets cut off right here."],
                    ["Got it, stopping now."],
                ])
                # 5 frames * 200ms = 1.0s per sentence
                tts = FakeTTS(frame_ms=200, n_frames=5)
                sink = FakeAudioSink(hold_playout=True)
                now = [100.0]
                cfg = _base_atd_cfg(server.url)
                session = AtdDuplexSession(
                    detector=client,
                    stt=stt,
                    llm_engine=llm_engine,
                    tts=tts,
                    sink=sink,
                    cfg=cfg,
                    prompt="You are Mika.",
                    clock=lambda: now[0],
                )
                stop = asyncio.Event()
                loop_task = asyncio.create_task(session.run(stop_event=stop))

                await session.push_caller_pcm(_pcm_ms(640))
                await server.emit_tick(k=0, end_ms=320, token="taken", events=[{"type": "turn_start", "start_ms": 0, "how": "taken"}])
                await server.emit_tick(k=1, end_ms=640, token="turn_end", events=[{"type": "turn_end", "trigger": "model"}])
                # Wait until both sentences are queued on sink (10 frames total = 2.0s)
                await _wait_until(lambda: len(sink.frames) == 10)
                await _wait_until(lambda: server.playing_events == [True])

                # Advance clock by 1.0s (first sentence fully heard, second sentence at 0.0s) then barge in!
                now[0] = 101.0
                await session.push_caller_pcm(_pcm_ms(320))
                await server.emit_tick(k=2, end_ms=960, token="taken", events=[{"type": "turn_taken", "start_ms": 640}])

                await _wait_until(lambda: session.active is None and sink.clears == 1)
                await _wait_until(lambda: server.playing_events == [True, False])
                # History keeps ONLY what was heard before barge-in
                assert session.history[-2:] == [
                    {"role": "user", "content": "tell me everything"},
                    {"role": "assistant", "content": "First sentence heard completely."},
                ]

                stop.set()
                await loop_task
        finally:
            await server.stop()

    asyncio.run(run())


def test_eager_resumed_discards_draft_then_turn_end_commits_fresh():
    async def run():
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url)
                stt = FakeSTT(["I want a", "I want a large oat latte please"])
                llm_engine = FakeLLM([
                    ["Draft answer that must never play."],
                    ["One large oat latte coming right up!"],
                ])
                tts = FakeTTS(frame_ms=100, n_frames=2)
                sink = FakeAudioSink(hold_playout=False)
                cfg = _base_atd_cfg(server.url)
                session = AtdDuplexSession(
                    detector=client, stt=stt, llm_engine=llm_engine, tts=tts, sink=sink, cfg=cfg, prompt="You are Mika."
                )
                stop = asyncio.Event()
                loop_task = asyncio.create_task(session.run(stop_event=stop))

                # 1. turn_start + eager -> speculative draft runs silently (0 frames played, playing stays False)
                await session.push_caller_pcm(_pcm_ms(640, b"\x01\x00"))
                await server.emit_tick(k=0, end_ms=320, token="taken", events=[{"type": "turn_start", "start_ms": 0, "how": "taken"}])
                await server.emit_tick(k=1, end_ms=640, token="eager", events=[{"type": "eager"}])
                await asyncio.wait_for(tts.first_started.wait(), timeout=2.0)
                assert len(sink.frames) == 0
                assert server.playing_events == []
                assert session.draft is not None

                # 2. resumed -> draft cancelled & discarded, still 0 frames played, history clean
                await session.push_caller_pcm(_pcm_ms(640, b"\x02\x00"))
                await server.emit_tick(k=2, end_ms=960, token="resumed", events=[{"type": "resumed", "how": "model"}])
                await _wait_until(lambda: session.draft is None)
                assert len(sink.frames) == 0
                assert len(session.history) == 1  # only system prompt
                assert server.playing_events == []

                # 3. turn_end -> fresh full-turn audio [0, 1280] transcribed & committed immediately
                await server.emit_tick(k=3, end_ms=1280, token="turn_end", events=[{"type": "turn_end", "trigger": "model"}])
                await _wait_until(lambda: len(session.history) == 3 and session.active is None)
                await _wait_until(lambda: server.playing_events == [True, False])

                assert len(stt.calls) == 2
                assert len(stt.calls[1]) > len(stt.calls[0])  # second STT got the full resumed utterance
                assert session.history[1] == {"role": "user", "content": "I want a large oat latte please"}
                assert session.history[2] == {"role": "assistant", "content": "One large oat latte coming right up!"}
                assert len(sink.frames) == 2  # only the committed reply reached the sink

                stop.set()
                await loop_task
        finally:
            await server.stop()

    asyncio.run(run())


def test_eager_then_turn_end_commits_buffered_draft_without_recomputing():
    async def run():
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url)
                stt = FakeSTT(["what is your name"])
                llm_engine = FakeLLM([["I'm Mika! ", "Nice to meet you. [end_call]"]])
                tts = FakeTTS(frame_ms=100, n_frames=2)
                sink = FakeAudioSink(hold_playout=False)
                hung_up = []
                cfg = _base_atd_cfg(server.url, SIZE_NOTE="1")
                session = AtdDuplexSession(
                    detector=client,
                    stt=stt,
                    llm_engine=llm_engine,
                    tts=tts,
                    sink=sink,
                    cfg=cfg,
                    prompt="You are Mika.",
                    on_hang_up=lambda: hung_up.append(True),
                )
                stop = asyncio.Event()
                loop_task = asyncio.create_task(session.run(stop_event=stop))

                # 1. eager triggers silent STT + Gemma LLM + preemptive TTS
                await session.push_caller_pcm(_pcm_ms(640))
                await server.emit_tick(k=0, end_ms=320, token="taken", events=[{"type": "turn_start", "start_ms": 0, "how": "taken"}])
                await server.emit_tick(k=1, end_ms=640, token="eager", events=[{"type": "eager"}])
                await _wait_until(lambda: len(tts.synthesized) == 2)

                # Still zero frames played and playing=False while uncommitted
                assert len(sink.frames) == 0
                assert server.playing_events == []
                assert all("[end_call]" not in s for s in tts.synthesized)
                # turn_note was injected transiently into Gemma's prompt
                assert any(role == "system" and "This turn:" in text for role, text in llm_engine.calls[0])

                # 2. turn_end commits the buffered draft immediately without re-running STT or LLM
                await server.emit_tick(k=2, end_ms=960, token="turn_end", events=[{"type": "turn_end", "trigger": "model"}])
                await _wait_until(lambda: len(session.history) == 3 and session.active is None)
                await _wait_until(lambda: server.playing_events == [True, False])

                assert len(stt.calls) == 1
                assert len(llm_engine.calls) == 1
                assert len(sink.frames) == 4  # 2 sentences * 2 frames
                assert hung_up == [True]  # [end_call] triggered hang-up without being read aloud
                # Transient turn_note is NOT persisted in session.history
                assert [m["role"] for m in session.history] == ["system", "user", "assistant"]

                stop.set()
                await loop_task
        finally:
            await server.stop()

    asyncio.run(run())


def test_hello_greeting_syncs_playing_state_and_is_interruptible():
    async def run():
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url)
                stt = FakeSTT(["hey"])
                llm_engine = FakeLLM([["Hey there, Mika here!"]])
                tts = FakeTTS(frame_ms=100, n_frames=2)
                sink = FakeAudioSink(hold_playout=False)
                cfg = _base_atd_cfg(server.url, HELLO_NOTE="1")
                session = AtdDuplexSession(
                    detector=client, stt=stt, llm_engine=llm_engine, tts=tts, sink=sink, cfg=cfg, prompt="You are Mika."
                )
                stop = asyncio.Event()
                loop_task = asyncio.create_task(session.run(stop_event=stop))

                await _wait_until(lambda: len(sink.frames) == 2 and session.active is None)
                await _wait_until(lambda: server.playing_events == [True, False])
                assert session.history[-1] == {"role": "assistant", "content": "Hey there, Mika here!"}

                stop.set()
                await loop_task
        finally:
            await server.stop()

    asyncio.run(run())


# ── 4. Config, default v1-mini preservation & FACL v1.1 licence gate ──


def test_default_turn_detector_is_v1_mini_and_untouched(monkeypatch):
    cfg = config({})
    assert cfg["TURN_DETECTOR"] == "v1-mini"
    assert cfg["FISH_ATD_URL"] == ""
    assert cfg["FISH_ATD_PREEMPTIVE_TTS"] is True
    assert cfg["FISH_ATD_STRIP_TAGS"] is True
    assert cfg["FISH_ATD_ALLOW_TAGS"] == frozenset()
    assert not licence_accepted({}, "fish-atd")

    # Verify agent.prewarm loads Silero VAD for v1-mini and skips it for fish-atd
    import agent

    loaded = []
    monkeypatch.setattr(agent.silero.VAD, "load", lambda: loaded.append("vad") or "FAKE_VAD")
    proc_default = types.SimpleNamespace(userdata={})
    monkeypatch.setitem(agent.CFG, "TURN_DETECTOR", "v1-mini")
    agent.prewarm(proc_default)
    assert proc_default.userdata["vad"] == "FAKE_VAD" and loaded == ["vad"]

    proc_atd = types.SimpleNamespace(userdata={})
    monkeypatch.setitem(agent.CFG, "TURN_DETECTOR", "fish-atd")
    agent.prewarm(proc_atd)
    assert "vad" not in proc_atd.userdata and loaded == ["vad"]


def test_agent_entrypoint_routes_fish_atd_only_when_configured(monkeypatch):
    import agent
    import kit.atd_loop as atd_loop

    called = []

    async def fake_run_atd_call(**kw):
        called.append(kw)

    monkeypatch.setattr(atd_loop, "run_atd_call", fake_run_atd_call)
    monkeypatch.setitem(agent.CFG, "TURN_DETECTOR", "fish-atd")
    monkeypatch.setitem(agent.CFG, "FISH_ATD_URL", "ws://127.0.0.1:9300/v1/atd/session")

    caller = types.SimpleNamespace(attributes={"voice": "mika"}, metadata="You are Mika.", identity="caller-1")
    ctx = types.SimpleNamespace(room=types.SimpleNamespace(name="test-room"))

    async def _wait():
        return caller

    ctx.wait_for_participant = _wait
    asyncio.run(agent.entrypoint(ctx))
    assert len(called) == 1
    assert called[0]["caller"] is caller
    assert called[0]["cfg"]["TURN_DETECTOR"] == "fish-atd"
    assert "You are Mika." in called[0]["prompt"]


def test_fish_atd_config_and_licence_validation():
    with pytest.raises(ValueError, match="TURN_DETECTOR='bogus'"):
        config({"TURN_DETECTOR": "bogus"})

    with pytest.raises(ValueError, match="needs FISH_ATD_URL"):
        config({"TURN_DETECTOR": "fish-atd"})

    with pytest.raises(ValueError, match="ws:// or wss://"):
        config({"TURN_DETECTOR": "fish-atd", "FISH_ATD_URL": "http://127.0.0.1:9300"})

    with pytest.raises(ValueError, match="FACL v1.1"):
        config({"TURN_DETECTOR": "fish-atd", "FISH_ATD_URL": "ws://127.0.0.1:9300/v1/atd/session"})

    ok = config({
        "TURN_DETECTOR": "fish-atd",
        "FISH_ATD_URL": "ws://127.0.0.1:9300/v1/atd/session",
        "ACCEPT_LICENCES": "fish-atd",
        "FISH_ATD_PREEMPTIVE_TTS": "0",
        "FISH_ATD_ALLOW_TAGS": "laughter, sigh ",
    })
    assert ok["TURN_DETECTOR"] == "fish-atd"
    assert ok["FISH_ATD_PREEMPTIVE_TTS"] is False
    assert ok["FISH_ATD_ALLOW_TAGS"] == frozenset({"laughter", "sigh"})

    ok_all = config({
        "TURN_DETECTOR": "fish-atd",
        "FISH_ATD_URL": "wss://atd.example/v1/atd/session",
        "ACCEPT_LICENCES": "1",
    })
    assert ok_all["TURN_DETECTOR"] == "fish-atd"


def _run_up(tmp_path: Path, env: dict[str, str], stdin=subprocess.DEVNULL):
    for f in ("up.sh", ".env.example"):
        shutil.copy(REPO / f, tmp_path)
    shutil.copytree(REPO / "serve" / "voices", tmp_path / "serve" / "voices", dirs_exist_ok=True)
    return subprocess.run(
        ["bash", "up.sh"],
        cwd=tmp_path,
        stdin=stdin,
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **env},
    )


def _accepted(tmp_path: Path) -> str:
    return [line for line in (tmp_path / ".env").read_text().splitlines() if line.startswith("ACCEPT_LICENCES=")][-1].split("=")[1]


def test_up_sh_facl_notice_gate_is_opt_in_only(tmp_path):
    # Default (v1-mini): never mentions Fish ATD or FACL v1.1
    r_default = _run_up(tmp_path, {})
    assert r_default.returncode == 2
    assert "The turn detector (LiveKit Model License)" in r_default.stdout
    assert "Fish Audio" not in r_default.stdout and "FACL v1.1" not in r_default.stdout

    # Opt-in TURN_DETECTOR=fish-atd: shows FACL v1.1 notice and refuses without acceptance
    d2 = tmp_path / "atd"
    d2.mkdir()
    r_atd = _run_up(d2, {"TURN_DETECTOR": "fish-atd"})
    assert r_atd.returncode == 2
    assert "Fish Audio Realtime1-Mini-ATD" in r_atd.stdout
    assert "FACL v1.1" in r_atd.stdout
    assert "The turn detector (LiveKit Model License)" not in r_atd.stdout
    assert _accepted(d2) == ""

    # Accepting records fish-atd in .env (stops at uv check with NO_INSTALL=1, zero downloads)
    r_ok = _run_up(d2, {"TURN_DETECTOR": "fish-atd", "ACCEPT_LICENCES": "1", "NO_INSTALL": "1"})
    assert r_ok.returncode == 1
    assert "fish-atd" in _accepted(d2).split(",")
    assert "turn-detector" not in _accepted(d2).split(",")

    # Switching an already-accepted default setup to TURN_DETECTOR=fish-atd asks ONLY for fish-atd
    d3 = tmp_path / "switch"
    d3.mkdir()
    _run_up(d3, {"ACCEPT_LICENCES": "1", "NO_INSTALL": "1"})
    assert _accepted(d3) == "breeze,model,parakeet,turn-detector"
    r_switch = _run_up(d3, {"TURN_DETECTOR": "fish-atd", "NO_INSTALL": "1"})
    assert r_switch.returncode == 2
    assert "FACL v1.1" in r_switch.stdout
    assert "Breeze TTS 2" not in r_switch.stdout and "NVIDIA Parakeet" not in r_switch.stdout


def test_third_party_md_documents_opt_in_fish_atd_facl():
    text = (REPO / "THIRD-PARTY.md").read_text()
    assert "TURN_DETECTOR=fish-atd" in text
    assert "FACL v1.1" in text
    assert "Fish Audio Community License Agreement, Version 1.1" in text
    assert "Built with Fish Audio" in text


def test_lk_transcription_publishes_caller_and_agent_and_barge_in_truncation():
    """Finalized caller transcripts and agent spoken text (truncated to heard_prefix on barge-in) stream on lk.transcription;
    rooms lacking stream_text no-op safely."""
    from kit.atd_loop import TOPIC_TRANSCRIPTION, publish_transcription

    class FakeWriter:
        def __init__(self, record: dict) -> None:
            self.record = record
            self.closed = False

        async def write(self, text: str) -> None:
            self.record["text"] += text

        async def aclose(self) -> None:
            self.closed = True

    class FakeParticipant:
        identity = "agent-1"

        def __init__(self) -> None:
            self.streams: list[dict] = []

        async def stream_text(self, *, topic="", attributes=None, sender_identity=None):
            rec = {"topic": topic, "attributes": dict(attributes or {}), "sender_identity": sender_identity, "text": ""}
            self.streams.append(rec)
            return FakeWriter(rec)

    async def run():
        # Guard check: room or local_participant without stream_text / send_text safely returns False
        assert not await publish_transcription(None, "hi", segment_id="s1")
        assert not await publish_transcription(types.SimpleNamespace(local_participant=object()), "hi", segment_id="s1")

        lp = FakeParticipant()
        room = types.SimpleNamespace(local_participant=lp)
        server = MockAtdServer()
        await server.start()
        try:
            async with aiohttp.ClientSession() as http:
                client = await FishAtdClient.open(http, server.url)
                stt = FakeSTT(["tell me a story", "stop right there"])
                llm_engine = FakeLLM([
                    ["First sentence completely heard. ", "Second sentence gets interrupted."],
                    ["Sure, all yours."],
                ])
                tts = FakeTTS(frame_ms=200, n_frames=5)  # 1.0 s per sentence
                sink = FakeAudioSink(hold_playout=True)
                now = [50.0]
                cfg = _base_atd_cfg(server.url)
                session = AtdDuplexSession(
                    detector=client,
                    stt=stt,
                    llm_engine=llm_engine,
                    tts=tts,
                    sink=sink,
                    cfg=cfg,
                    prompt="You are Mika.",
                    room=room,
                    caller_identity="caller-123",
                    clock=lambda: now[0],
                )
                stop = asyncio.Event()
                loop_task = asyncio.create_task(session.run(stop_event=stop))

                # Turn 1: caller speaks -> agent starts both sentences -> caller barges in at +1.0 s
                await session.push_caller_pcm(_pcm_ms(640))
                await server.emit_tick(k=0, end_ms=320, token="taken", events=[{"type": "turn_start", "start_ms": 0, "how": "taken"}])
                await server.emit_tick(k=1, end_ms=640, token="turn_end", events=[{"type": "turn_end", "trigger": "model"}])
                await _wait_until(lambda: len(sink.frames) == 10)

                now[0] = 51.0
                await session.push_caller_pcm(_pcm_ms(320))
                await server.emit_tick(k=2, end_ms=960, token="taken", events=[{"type": "turn_taken", "start_ms": 640}])
                await _wait_until(lambda: session.active is None and sink.clears == 1)

                # Turn 2: uninterrupted completion
                sink._hold_playout = False
                sink.release_playout.set()
                await server.emit_tick(k=3, end_ms=1280, token="turn_end", events=[{"type": "turn_end", "trigger": "model"}])
                await _wait_until(lambda: len(session.history) == 5 and session.active is None)

                stop.set()
                await loop_task
                return lp.streams
        finally:
            await server.stop()

    streams = asyncio.run(run())
    assert all(s["topic"] == TOPIC_TRANSCRIPTION for s in streams)

    caller_finals = [s for s in streams if s["sender_identity"] == "caller-123" and s["attributes"]["lk.transcription_final"] == "true"]
    assert [s["text"] for s in caller_finals] == ["tell me a story", "stop right there"]

    agent_finals = [s for s in streams if s["sender_identity"] == "agent-1" and s["attributes"]["lk.transcription_final"] == "true"]
    # Turn 1 final reflects truncated heard_prefix; Turn 2 final reflects full spoken line
    assert [s["text"] for s in agent_finals] == ["First sentence completely heard.", "Sure, all yours."]
    # Turn 1 interim and truncated final share the same lk.segment_id so web/index.html replaces the caption in-place
    turn1_seg = agent_finals[0]["attributes"]["lk.segment_id"]
    turn1_interims = [s for s in streams if s["attributes"]["lk.segment_id"] == turn1_seg and s["attributes"]["lk.transcription_final"] == "false"]
    assert len(turn1_interims) >= 1
