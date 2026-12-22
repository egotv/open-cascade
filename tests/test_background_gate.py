"""Offline unit tests for kit/background_gate.py (6 dB speak / 14 dB listen-tail / active_room_only)."""
from __future__ import annotations

import asyncio
import math
import struct
from types import SimpleNamespace

from kit.background_gate import (
    DEFAULT_LISTEN_MARGIN_DB,
    DEFAULT_MARGIN_DB,
    OPENING_HOLD_SECONDS,
    BackgroundGate,
    LevelGate,
    install_background_gate,
)
from kit.helpers import config


def _db_to_ms(db: float) -> float:
    return 10.0 ** (db / 10.0)


def _train_caller(gate: LevelGate, *, caller_db: float = -20.0, seconds: float = 5.0) -> None:
    ms = _db_to_ms(caller_db)
    steps = int(round(seconds / 0.02))
    for _ in range(steps):
        gate.feed(ms, 0.02, speaking=False)
    assert gate.caller_db is not None
    assert abs(gate.caller_db - caller_db) < 0.5


def test_unlearned_gate_passes_everything():
    gate = LevelGate()
    assert gate.caller_db is None
    assert gate.feed(_db_to_ms(-35.0), 0.02, speaking=True) is True
    assert gate.feed(_db_to_ms(-35.0), 0.02, speaking=False) is True


def test_speaking_6db_gate_blocks_tv_and_passes_caller_barge_in():
    gate = LevelGate(margin_db=DEFAULT_MARGIN_DB, listen_margin_db=DEFAULT_LISTEN_MARGIN_DB)
    _train_caller(gate, caller_db=-20.0)

    # Distant TV 10 dB below caller (-30 dBFS) during speaking -> gated (False)
    tv_results = [gate.feed(_db_to_ms(-30.0), 0.02, speaking=True) for _ in range(30)]
    assert not any(tv_results)
    assert gate.gated_seconds > 0.5

    # Caller speaking near their level (-22 dBFS, 2 dB below caller) -> passes barge-in (True)
    caller_results = [gate.feed(_db_to_ms(-22.0), 0.02, speaking=True) for _ in range(20)]
    assert any(caller_results)
    assert gate.passed_seconds > 0.0


def test_listening_14db_tail_protection_preserves_quiet_sentence_ending():
    gate = LevelGate(
        margin_db=6.0,
        listen_margin_db=14.0,
        listen_hangover_seconds=1.0,
        trail_seconds=2.0,
        trail_requires_active_room=True,
    )
    _train_caller(gate, caller_db=-20.0)

    # Caller speaks at normal level, then drops to -34.0 dBFS (-14.0 dB below peak) at end of sentence
    for _ in range(20):
        assert gate.feed(_db_to_ms(-21.0), 0.02, speaking=False) is True
    tail_pass = [gate.feed(_db_to_ms(-34.0), 0.02, speaking=False) for _ in range(40)]
    assert all(tail_pass)

    # Even a -14.7 dB faded tail right after speaking survives via 1.0s listen_hangover
    faded_tail = [gate.feed(_db_to_ms(-34.7), 0.02, speaking=False) for _ in range(30)]
    assert all(faded_tail)


def test_active_room_only_prevents_old_noise_puff_from_arming_trailing():
    gate = LevelGate(
        margin_db=6.0,
        listen_margin_db=14.0,
        listen_hangover_seconds=1.0,
        trail_seconds=2.0,
        trail_requires_active_room=True,
    )
    _train_caller(gate, caller_db=-20.0)

    # Reply 1: brief background noise (-32 dBFS, within ROOM_DEPTH_DB=20) sets room_talking=True & room_seen=True
    for _ in range(160):  # 3.2 s
        gate.feed(_db_to_ms(-32.0), 0.02, speaking=True)
    gate.feed(_db_to_ms(-60.0), 0.02, speaking=False)
    assert gate.room_talking is True and gate.room_seen is True

    # Reply 2: room is now completely quiet (-65 dBFS) -> clears room_talking back to False (room_seen stays True)
    for _ in range(160):  # 3.2 s
        gate.feed(_db_to_ms(-65.0), 0.02, speaking=True)
    gate.feed(_db_to_ms(-21.0), 0.02, speaking=False)
    assert gate.room_talking is False and gate.room_seen is True

    # Now caller talks for 0.8 s then continues softly at -34.5 dBFS for 3 s -> active_room_only keeps passing!
    for _ in range(40):
        assert gate.feed(_db_to_ms(-21.0), 0.02, speaking=False) is True
    soft_results = [gate.feed(_db_to_ms(-34.5), 0.02, speaking=False) for _ in range(150)]
    assert all(soft_results)


def test_active_room_trails_out_tv_after_caller_finishes():
    gate = LevelGate(
        margin_db=6.0,
        listen_margin_db=14.0,
        listen_hangover_seconds=0.4,
        trail_seconds=1.0,
        trail_requires_active_room=True,
    )
    _train_caller(gate, caller_db=-20.0)

    # Sustained TV (-30 dBFS) during agent reply -> room_talking=True
    for _ in range(160):  # 3.2 s
        gate.feed(_db_to_ms(-30.0), 0.02, speaking=True)
    gate.feed(_db_to_ms(-20.0), 0.02, speaking=False)
    assert gate.room_talking is True

    # Caller speaks at -20 dBFS for 0.8 s
    for _ in range(40):
        assert gate.feed(_db_to_ms(-20.0), 0.02, speaking=False) is True
    # Caller stops; faint/quiet room (-36 dBFS) stays below listen_margin -> gated once hangover ends
    after = [gate.feed(_db_to_ms(-36.0), 0.02, speaking=False) for _ in range(60)]
    assert any(not ok for ok in after)


class _FakeFrame:
    def __init__(self, data: bytes, sample_rate: int = 16000, num_channels: int = 1, samples_per_channel: int = 320, userdata=None):
        self.data = data
        self.sample_rate = sample_rate
        self.num_channels = num_channels
        self.samples_per_channel = samples_per_channel
        self.userdata = userdata


def _tone_frame(db: float, *, sr: int = 16000, samples: int = 320) -> _FakeFrame:
    amp = int(min(32767, round(32768.0 * (10.0 ** (db / 20.0)) * math.sqrt(2.0))))
    pcm = struct.pack(f"<{samples}h", *[int(amp * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(samples)])
    return _FakeFrame(pcm, sample_rate=sr, samples_per_channel=samples)


class _FakeAudioSource:
    def __init__(self, frames):
        self._iter = iter(frames)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


def test_background_gate_opening_hold_and_preroll_replay():
    # 1. Opening hold silences room noise until timeout (OPENING_HOLD_SECONDS)
    frames = [_tone_frame(-20.0) for _ in range(10)]
    bg = BackgroundGate(_FakeAudioSource(frames), speaking=lambda: False)
    bg.hold_for_opening(seconds=0.10)  # 5 frames of 20 ms

    async def collect(stream):
        out = []
        async for f in stream:
            out.append(f)
        return out

    out = asyncio.run(collect(bg))
    assert len(out) == 10
    # First 4 frames (0.08 s < 0.10 s) are silenced; frame 5 reaches 0.10 s and releases hold
    assert all(f.data == bytes(len(f.data)) for f in out[:4])
    assert any(f.data != bytes(len(f.data)) for f in out[5:])

    # 2. Opening hold releases once greeting is audible for OPENING_SPOKEN_SECONDS or ends early
    speaking_flag = {"on": True}
    bg2 = BackgroundGate(_FakeAudioSource([_tone_frame(-20.0) for _ in range(5)]), speaking=lambda: speaking_flag["on"])
    bg2.hold_for_opening(seconds=OPENING_HOLD_SECONDS)
    assert bg2._held(0.5) is True
    speaking_flag["on"] = False
    assert bg2._held(0.02) is False  # greeting ended early -> releases cleanly
    assert bg2._hold is None


def test_background_gate_preroll_restores_onset_without_stretching_stream():
    gate = LevelGate(margin_db=6.0, listen_margin_db=14.0)
    _train_caller(gate, caller_db=-20.0)

    # While speaking: 10 TV frames (-30 dBFS, gated) followed by 15 caller frames (-18 dBFS, opens with preroll),
    # then 20 silent frames (-70 dBFS) to pay back owed preroll time.
    frames = (
        [_tone_frame(-30.0) for _ in range(10)]
        + [_tone_frame(-18.0) for _ in range(15)]
        + [_tone_frame(-70.0) for _ in range(25)]
    )
    bg = BackgroundGate(_FakeAudioSource(frames), speaking=lambda: True, gate=gate)

    async def run():
        out = []
        async for f in bg:
            out.append(f)
        return out

    out = asyncio.run(run())
    # Stream length stays bounded (owed preroll frames paid back out of subsequent silence/gated frames)
    assert len(out) <= len(frames)
    assert bg._owed < 0.05
    assert "caller=" in bg.summary() and "listen_margin=14dB" in bg.summary()


def test_install_background_gate_respects_config_and_registers_shutdown():
    shutdown_cbs = []
    ctx = SimpleNamespace(room=SimpleNamespace(name="r1"), add_shutdown_callback=shutdown_cbs.append)
    source = _FakeAudioSource([])
    session = SimpleNamespace(input=SimpleNamespace(audio=source), agent_state="listening")

    # Disabled when BACKGROUND_GATE=0
    assert install_background_gate(session, config({"BACKGROUND_GATE": "0"}), ctx=ctx) is None
    assert session.input.audio is source and not shutdown_cbs

    # Enabled by default with 6 dB speak / 14 dB listen / opening hold when HELLO_NOTE=1
    installed = install_background_gate(session, config({}), ctx=ctx)
    assert isinstance(installed, BackgroundGate)
    assert session.input.audio is installed
    assert installed.gate.margin_db == 6.0
    assert installed.gate.listen_margin_db == 14.0
    assert installed.gate.trail_requires_active_room is True
    assert installed._hold is not None
    assert len(shutdown_cbs) == 1

    # HELLO_NOTE=0 skips opening hold
    session2 = SimpleNamespace(input=SimpleNamespace(audio=source), agent_state="listening")
    installed2 = install_background_gate(session2, config({"HELLO_NOTE": "0"}))
    assert installed2 is not None and installed2._hold is None
