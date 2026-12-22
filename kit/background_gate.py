"""Room-level audio gate: prevents background voices and TV chatter from interrupting playback
while preserving quiet natural sentence endings when the agent is listening.

How it works:
- Learns the caller's vocal level during listening turns (mean of the loudest 200 ms windows,
  trimming outlier spikes like coughs or mic bumps) once ~2 s of caller speech have been heard.
- While the agent is **speaking**, passes audio only when it arrives within `margin_db` (default
  `6 dB`) of the caller's level, replacing quieter background voices with silence before VAD/STT
  so distant TVs or room chatter cannot barge in.
- While the agent is **listening**, widens headroom to `listen_margin_db` (default `14 dB`) with a
  `1.0 s` hangover so quiet, trailing sentence endings pass intact; only trails out sustained
  background chatter when `room_talking` is actively confirmed (`trail_requires_active_room=True`),
  preventing a single brief puff or noise spike from clipping later quiet speech.
- Optionally holds out room noise for up to `OPENING_HOLD_SECONDS` (`8.0 s`) until an opening
  greeting has started playing so background audio cannot cancel the hello before it is heard.
"""

from __future__ import annotations

import array
import logging
import math
from collections import deque
from collections.abc import Callable
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib fallback kept for dependency-free unit tests
    np = None  # type: ignore[assignment]

from livekit.agents.voice import io

log = logging.getLogger("open-cascade")

DEFAULT_MARGIN_DB = 6.0
DEFAULT_LISTEN_MARGIN_DB = 14.0
DEFAULT_FAINT_DB = 15.0
FAINT_MAX_SECONDS = 10.0

WINDOW_SECONDS = 0.2  # stretch whose loudness is judged; a syllable or two
VOICED_FLOOR_DB = -50.0  # below this a window is room tone and does not teach caller level
HANGOVER_SECONDS = 0.4  # soft syllables following a speaking barge-in
LISTEN_HANGOVER_SECONDS = 1.0  # quiet sentence-tail hangover while listening
MEMORY_WINDOWS = 900  # ~3 minutes of caller talking
TOP_WINDOWS = 20  # caller level = mean of top 20 windows...
OUTLIER_WINDOWS = 3  # ...after dropping the 3 loudest spikes (coughs, bumps)
TRAIL_SAID_SECONDS = 0.6  # caller must have spoken this long before a turn can trail off
TRAIL_SECONDS = 2.0  # nothing at caller level for this long after speaking -> trailing room
TRAIL_MAX_SECONDS = 8.0  # max time trailing room is held out before releasing
ROOM_STRETCH_SECONDS = 3.0  # agent reply length needed to measure whether the room is talking
ROOM_SHARE = 0.3  # fraction with room voice under caller level -> room_talking=True
ROOM_QUIET_SHARE = 0.1  # fraction at or below this -> room_talking=False
ROOM_DEPTH_DB = 20.0  # max depth below caller that still counts as a room voice (not room tone)
ROOM_HOLD_SECONDS = 8.0  # max listening silence hold while room is talking before releasing
PREROLL_SECONDS = 0.3  # silenced audio replayed when the gate opens so word onsets stay intact
MIN_LEARNED = 10  # voiced 200 ms windows (~2 s) needed before gating starts
QUIET_MEAN_SQUARE = 10.0 ** (-55.0 / 10.0)  # under -55 dBFS: silence droppable to pay back preroll
OPENING_HOLD_SECONDS = 8.0  # max hold waiting for opening greeting to begin
OPENING_SPOKEN_SECONDS = 1.5  # hold duration into opening greeting before releasing


def _pcm16_mean_square(raw: Any) -> float | None:
    """Compute normalized mean-square amplitude `[0.0, 1.0]` for PCM16 LE frame bytes."""
    if np is not None:
        samples = np.frombuffer(raw, dtype=np.int16)
        if samples.size == 0:
            return None
        return float(np.mean((samples.astype(np.float32) / 32768.0) ** 2))
    buf = bytes(raw)
    usable = len(buf) - (len(buf) % 2)
    if usable <= 0:
        return None
    samples = array.array("h")
    samples.frombytes(buf[:usable])
    if not samples:
        return None
    scale = 1.0 / (32768.0 * 32768.0)
    return sum(s * s for s in samples) * scale / len(samples)


class LevelGate:
    """Pure audio-clock level gate decision engine (zero LiveKit dependency)."""

    def __init__(
        self,
        *,
        margin_db: float = DEFAULT_MARGIN_DB,
        faint_db: float = DEFAULT_FAINT_DB,
        listen_margin_db: float | None = DEFAULT_LISTEN_MARGIN_DB,
        listen_hangover_seconds: float = LISTEN_HANGOVER_SECONDS,
        trail_seconds: float = TRAIL_SECONDS,
        trail_requires_active_room: bool = True,
    ) -> None:
        self.margin_db = float(margin_db)
        self.faint_db = float(faint_db)
        self.listen_margin_db = None if listen_margin_db is None else float(listen_margin_db)
        self.listen_hangover_seconds = float(listen_hangover_seconds)
        self.trail_seconds = float(trail_seconds)
        self.trail_requires_active_room = bool(trail_requires_active_room)
        self._faint_seconds = 0.0
        self._faint_released = False
        self.faint_gated_seconds = 0.0
        self._recent: deque[tuple[float, float]] = deque()
        self._recent_seconds = 0.0
        self._recent_energy = 0.0
        self._learning_seconds = 0.0
        self._learning_energy = 0.0
        self._levels: deque[float] = deque(maxlen=MEMORY_WINDOWS)
        self._clock = 0.0
        self._open_until = -1.0
        self._was_speaking = False
        self._said = 0.0
        self._since_caller = 0.0
        self._trailing = False
        self._trail_seconds = 0.0
        self.trailed_seconds = 0.0
        self.room_talking = False
        self.room_seen = False
        self._stretch_seconds = 0.0
        self._stretch_room = 0.0
        self._room_quiet = 0.0
        self._room_released = False
        self.caller_db: float | None = None
        self.gated_seconds = 0.0
        self.passed_seconds = 0.0

    @property
    def member_db(self) -> float | None:
        """Alias for `caller_db`."""
        return self.caller_db

    @staticmethod
    def _db(energy: float, seconds: float) -> float:
        if seconds <= 0 or energy <= 0:
            return -120.0
        return 10.0 * math.log10(energy / seconds)

    def feed(self, mean_square: float, seconds: float, *, speaking: bool) -> bool:
        """Process one frame (`mean_square` in `[0, 1]`, duration `seconds`). True = pass frame."""
        if seconds <= 0:
            return True
        self._clock += seconds
        energy = mean_square * seconds
        if speaking and not self._was_speaking:
            # Judge only what arrives after playback starts so the caller's last words do not hold the gate open.
            self._recent.clear()
            self._recent_seconds = self._recent_energy = 0.0
            self._open_until = -1.0
        if speaking:
            self._said = self._since_caller = self._trail_seconds = 0.0
            self._trailing = False
        elif self._was_speaking:
            self._judge_the_room()
        self._was_speaking = speaking
        self._recent.append((seconds, energy))
        self._recent_seconds += seconds
        self._recent_energy += energy
        while self._recent and self._recent_seconds - self._recent[0][0] >= WINDOW_SECONDS:
            old_seconds, old_energy = self._recent.popleft()
            self._recent_seconds -= old_seconds
            self._recent_energy -= old_energy
        if not speaking:
            # Learn caller level only while the agent is listening.
            self._learning_seconds += seconds
            self._learning_energy += energy
            if self._learning_seconds >= WINDOW_SECONDS:
                level = self._db(self._learning_energy, self._learning_seconds)
                self._learning_seconds = self._learning_energy = 0.0
                if level > VOICED_FLOOR_DB:
                    self._levels.append(level)
                    self._relearn()
            return self._listening(seconds, self._db(energy, seconds))
        self._learning_seconds = self._learning_energy = 0.0
        if self.caller_db is None:
            return True
        level = self._db(max(self._recent_energy, 0.0), self._recent_seconds)
        if level >= self.caller_db - self.margin_db:
            self._open_until = self._clock + HANGOVER_SECONDS
        self._stretch_seconds += seconds
        if self._clock <= self._open_until:
            self.passed_seconds += seconds
            return True
        if level >= self.caller_db - ROOM_DEPTH_DB:
            self._stretch_room += seconds
        self.gated_seconds += seconds
        return False

    def _judge_the_room(self) -> None:
        """Assess after an agent reply whether a steady room voice ran underneath it."""
        seconds, room = self._stretch_seconds, self._stretch_room
        self._stretch_seconds = self._stretch_room = 0.0
        self._room_quiet = 0.0
        self._room_released = False
        self._open_until = -1.0
        if seconds < ROOM_STRETCH_SECONDS:
            return
        if room >= ROOM_SHARE * seconds:
            self.room_talking = True
            self.room_seen = True
        elif room <= ROOM_QUIET_SHARE * seconds:
            self.room_talking = False

    def _listening(self, seconds: float, frame_db: float = -120.0) -> bool:
        """Decision while listening: preserve quiet sentence tails while bounding noisy rooms."""
        if self.caller_db is None:
            return True
        level = self._db(max(self._recent_energy, 0.0), self._recent_seconds)
        listen_margin = self.margin_db if self.listen_margin_db is None else self.listen_margin_db
        if level >= self.caller_db - listen_margin:
            self._said += seconds
            self._since_caller = 0.0
            self._trailing = False
            self._room_quiet = 0.0
            self._faint_seconds = 0.0
            self._faint_released = False
            self._open_until = self._clock + self.listen_hangover_seconds
            return True
        if (
            self.faint_db
            and max(level, frame_db) < self.caller_db - self.faint_db
            and self._clock > self._open_until
        ):
            if not self._faint_released:
                if level > VOICED_FLOOR_DB:
                    self._faint_seconds += seconds
                if self._faint_seconds <= FAINT_MAX_SECONDS:
                    self.faint_gated_seconds += seconds
                    return False
                self._faint_released = True
                log.info(
                    "background gate: %.0fs of faint voice with no caller-level audio; releasing floor",
                    FAINT_MAX_SECONDS,
                )
        if self.room_talking and not self._room_released:
            if self._clock <= self._open_until:
                return True
            self._room_quiet += seconds
            if self._room_quiet <= ROOM_HOLD_SECONDS:
                self.trailed_seconds += seconds
                return False
            self._room_released = True
        self._since_caller += seconds
        room_active = self.room_talking if self.trail_requires_active_room else self.room_seen
        if not room_active:
            return True
        if not self._trailing:
            if self._said < TRAIL_SAID_SECONDS or self._since_caller < self.trail_seconds:
                return True
            self._trailing = True
            self._trail_seconds = 0.0
        self._trail_seconds += seconds
        if self._trail_seconds > TRAIL_MAX_SECONDS:
            self._trailing = False
            self._said = 0.0
            return True
        self.trailed_seconds += seconds
        return False

    def _relearn(self) -> None:
        if len(self._levels) < MIN_LEARNED + OUTLIER_WINDOWS:
            return
        loudest = sorted(self._levels, reverse=True)[OUTLIER_WINDOWS : OUTLIER_WINDOWS + TOP_WINDOWS]
        self.caller_db = sum(loudest) / len(loudest)


class BackgroundGate(io.AudioInput):
    """LiveKit `io.AudioInput` wrapper filtering quieter room voices during playback."""

    def __init__(
        self,
        source: io.AudioInput,
        *,
        speaking: Callable[[], bool],
        gate: LevelGate | None = None,
    ) -> None:
        super().__init__(label="BackgroundGate", source=source)
        self._speaking = speaking
        self.gate = gate or LevelGate()
        self._hold: dict[str, Any] | None = None
        self._silenced: deque[tuple[Any, float]] = deque()
        self._silenced_seconds = 0.0
        self._ready: deque[Any] = deque()
        self._owed = 0.0

    def hold_for_opening(
        self,
        *,
        heard: Callable[[], bool] | None = None,
        seconds: float = OPENING_HOLD_SECONDS,
    ) -> None:
        """Feed silence until the opening greeting starts playing (bounded by `seconds`)."""
        self._hold = {
            "heard": heard or (lambda: True),
            "seconds": float(seconds),
            "waited": 0.0,
            "spoken": 0.0,
            "held": 0.0,
        }

    def release_opening(self, why: str = "opening completed") -> None:
        hold, self._hold = self._hold, None
        if hold is not None:
            log.info("opening hold released after %.1fs: %s", hold["held"], why)

    def _held(self, seconds: float) -> bool:
        hold = self._hold
        if hold is None:
            return False
        hold["held"] += seconds
        if self._speaking():
            hold["spoken"] += seconds
            if hold["spoken"] >= OPENING_SPOKEN_SECONDS:
                self.release_opening("greeting is audible")
                return False
            return True
        if hold["spoken"] > 0:
            self.release_opening("greeting ended early")
            return False
        try:
            listening = bool(hold["heard"]())
        except Exception:
            listening = True
        if listening:
            hold["waited"] += seconds
            if hold["waited"] >= hold["seconds"]:
                log.warning("opening hold expired after %.1fs with no greeting", hold["held"])
                self._hold = None
                return False
        return True

    def _silence(self, frame: Any) -> Any:
        nbytes = len(frame.data) if isinstance(frame.data, (bytes, bytearray)) else frame.data.nbytes
        kwargs: dict[str, Any] = {
            "data": bytes(nbytes),
            "sample_rate": frame.sample_rate,
            "num_channels": frame.num_channels,
            "samples_per_channel": frame.samples_per_channel,
        }
        userdata = getattr(frame, "userdata", None)
        if userdata is not None:
            kwargs["userdata"] = userdata
        return type(frame)(**kwargs)

    async def __anext__(self) -> Any:
        while True:
            if self._ready:
                return self._ready.popleft()
            frame = await super().__anext__()
            try:
                mean_square = _pcm16_mean_square(frame.data)
                if mean_square is None:
                    return frame
                seconds = frame.samples_per_channel / frame.sample_rate
                if self._hold is not None and self._held(seconds):
                    return self._silence(frame)
                if self.gate.feed(mean_square, seconds, speaking=bool(self._speaking())):
                    if (
                        self._owed >= seconds - 1e-6
                        and not self._silenced
                        and not self._ready
                        and mean_square < QUIET_MEAN_SQUARE
                    ):
                        self._owed = max(0.0, self._owed - seconds)
                        continue
                    return self._opened(frame)
                if self._closed(frame, seconds):
                    continue
                return self._silence(frame)
            except Exception:
                log.debug("background gate could not read frame; passing through", exc_info=True)
                return frame

    def _opened(self, frame: Any) -> Any:
        """Replay recently silenced preroll frames so word onsets arrive intact without clipping."""
        if not self._silenced:
            return frame
        self._ready.extend(kept for kept, _ in self._silenced)
        self._ready.append(frame)
        self._owed += self._silenced_seconds
        self._silenced.clear()
        self._silenced_seconds = 0.0
        return self._ready.popleft()

    def _closed(self, frame: Any, seconds: float, keep: float = PREROLL_SECONDS) -> bool:
        """Remember silenced frames up to `keep` seconds and pay back owed preroll duration."""
        self._silenced.append((frame, seconds))
        self._silenced_seconds += seconds
        while self._silenced and self._silenced_seconds - self._silenced[0][1] >= keep:
            self._silenced_seconds -= self._silenced.popleft()[1]
        if self._owed >= seconds - 1e-6:
            self._owed = max(0.0, self._owed - seconds)
            return True
        return False

    def summary(self) -> str:
        gate = self.gate
        caller = "unlearned" if gate.caller_db is None else f"{gate.caller_db:.1f}dBFS"
        listen_extra = (
            f" listen_margin={gate.listen_margin_db:.0f}dB"
            if gate.listen_margin_db is not None
            else ""
        )
        return (
            f"caller={caller} margin={gate.margin_db:.0f}dB{listen_extra} "
            f"gated_s={gate.gated_seconds:.1f} passed_s={gate.passed_seconds:.1f} "
            f"trailed_s={gate.trailed_seconds:.1f} faint_s={gate.faint_gated_seconds:.1f} "
            f"room_talking={gate.room_talking}"
        )


def install_background_gate(session: Any, cfg: dict[str, Any], ctx: Any = None) -> BackgroundGate | None:
    """Wrap `session.input.audio` in `BackgroundGate` right after `session.start()`.

    Returns None when disabled (`BACKGROUND_GATE=0`) or when `session.input.audio` is unavailable.
    """
    if not cfg.get("BACKGROUND_GATE", True):
        return None
    try:
        audio_input = getattr(getattr(session, "input", None), "audio", None)
        if audio_input is None:
            return None
        margin_db = float(cfg.get("BACKGROUND_GATE_MARGIN_DB", DEFAULT_MARGIN_DB))
        listen_margin_db = float(cfg.get("BACKGROUND_GATE_LISTEN_MARGIN_DB", DEFAULT_LISTEN_MARGIN_DB))
        level_gate = LevelGate(
            margin_db=margin_db,
            listen_margin_db=listen_margin_db,
            listen_hangover_seconds=LISTEN_HANGOVER_SECONDS,
            trail_seconds=TRAIL_SECONDS,
            trail_requires_active_room=True,
        )
        room_gate = BackgroundGate(
            audio_input,
            speaking=lambda: getattr(session, "agent_state", "") == "speaking",
            gate=level_gate,
        )
        if cfg.get("HELLO_NOTE", False):
            room_gate.hold_for_opening(seconds=OPENING_HOLD_SECONDS)
        session.input.audio = room_gate
        log.info(
            "background gate: margin=%.0fdB listen_margin=%.0fdB listen_hangover=%.1fs "
            "trail=%.1fs active_room_only=True",
            margin_db,
            listen_margin_db,
            LISTEN_HANGOVER_SECONDS,
            TRAIL_SECONDS,
        )
        if ctx is not None and callable(getattr(ctx, "add_shutdown_callback", None)):
            async def _report() -> None:
                log.info("background gate ended on %s %s", getattr(ctx.room, "name", "?"), room_gate.summary())

            ctx.add_shutdown_callback(_report)
        return room_gate
    except Exception:
        log.warning("background gate could not be installed; continuing without it", exc_info=True)
        return None
