"""Optional Behaviour Model v3.5.1 client (`BM_ENABLED=1`, OFF by default).

Pre-steers each reply *before* LLM generation using recent transcript context and an optional
VAD-gated caller audio snapshot:

    Caller mic frames (LiveKit rtc.AudioFrame)
        |
        v  [observe_stt_audio]  (transparent pass-through to STT)
    CallerAudioBuffer (16 kHz mono ring buffer -> <= 2.5 s 8 kHz G.711 mu-law WAV, <= 20.5 KB)
        |  - voiced_ms >= 400 AND rms >= 0.015  --> vad_active=True, trimmed mu-law WAV b64
        |  - silence / < 400 ms                 --> vad_active=False, NO audio sent
        v
    Speculative parallel POST /v0/pre_steer (debounced interim / final transcript)
        |  - Single-flight guard during speculation
        |  - Pre-warmed aiohttp keep-alive pool via non-blocking warmup() (GET /health)
        v
    Call.llm_node() -> CascadeBmClient.resolve_turn_steer()
        |  - Reuses exact or near same-turn speculative task (0 ms wait when finished)
        |  - Inline wait capped at BM_INLINE_WAIT_S (or post_cancel_wait_s=0.25 s on rapid re-entry)
        |  - Drops stale speculative plain_repair on shorter partials (stale_spec_plain_repair_dropped)
        |  - Fails open cleanly on timeout, HTTP error, or NONE -> falls back to SIZE_NOTE
        |  - Valid steer injected ephemerally at users[-1] + 1 (exact prefix-cache slot for vLLM & MLX)
        v
    Structured JSON log line `cascade_bm_turn` (never logs BM_API_KEY or raw audio).
"""

from __future__ import annotations

import array
import asyncio
import base64
import contextlib
import json
import logging
import math
import re
import struct
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, AsyncIterable, Callable, Sequence
from urllib.parse import urlsplit, urlunsplit

import aiohttp

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib fallback kept for safety
    np = None  # type: ignore[assignment]

log = logging.getLogger("open-cascade")

TARGET_SAMPLE_RATE = 16000
EXPORT_SAMPLE_RATE = 8000
WAVE_FORMAT_MULAW = 7
MAX_AUDIO_S = 2.5
RING_BUFFER_S = 10.0
VAD_FRAME_MS = 20
VAD_FRAME_SAMPLES = int(TARGET_SAMPLE_RATE * VAD_FRAME_MS / 1000)  # 320 samples
MIN_VOICED_MS = 400
DEFAULT_VAD_RMS = 0.015  # ~ -36.5 dBFS; rejects silence and quiet mic floor
TRIM_PAD_FRAMES = 5  # 100 ms padding on each side of active speech window

DEFAULT_TIMEOUT_S = 0.90
DEFAULT_INLINE_WAIT_S = 0.45
MLX_SHARED_INLINE_WAIT_S = 1.20
DEFAULT_POST_CANCEL_WAIT_S = 0.25
POST_CANCEL_REENTRY_WINDOW_S = 3.0
DEFAULT_INTERIM_DEBOUNCE_S = 0.15
INTERIM_SAME_TURN_THROTTLE_S = 1.0
SPECULATIVE_TTL_S = 15.0
SPECULATIVE_COOLDOWN_S = 1.5
MIN_SPECULATE_WORDS = 2
MIN_INTERIM_SPECULATE_WORDS = 2
SPECULATIVE_COOLDOWN_MAX_DELTA = 3
NEAR_IN_FLIGHT_MAX_DELTA = 3
NEAR_DONE_MAX_DELTA = 3
CONNECTOR_KEEPALIVE_TIMEOUT_S = 75.0
CONNECTOR_DNS_CACHE_TTL_S = 300
CONNECTOR_LIMIT = 4
HISTORY_LIMIT = 12
MAX_STEER_WORDS = 25

_MULAW_BIAS = 0x84
_MULAW_CLIP = 32635

_EPHEMERAL_MARKER_ATTR = "_cascade_bm_ephemeral_steer"
_PUNCT_SPACE_RE = re.compile(r"[-—–/]+")
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_META_TAG_RE = re.compile(r"<\s*/?\s*[a-zA-Z0-9_-]+[^>]*>|\[[^\]]*\]")
_FORBIDDEN_STEER_RE = re.compile(
    r"\b(?:"
    r"you(?:'re| are)\s+(?:testing|deflecting|guarded|boring)"
    r"|using humor as a shield"
    r"|hiding behind"
    r"|making me work for it"
    r"|giving me nothing"
    r"|that(?:'s| is)\s+(?:so\s+)?valid"
    r"|a lot to process"
    r"|holding space"
    r"|unpack\s+(?:that|this)"
    r"|sounds like you(?:'re| are) feeling"
    r"|tone\s*score|audio\s*sensor|vocal\s*sensor|laughing_prob"
    r")\b",
    re.I,
)


def endpoint_url(raw: str) -> str:
    """Normalize BM_URL: accept either a base URL or an explicit `/v0/pre_steer` URL."""
    parts = urlsplit(raw.strip())
    path = parts.path if parts.path and parts.path != "/" else "/v0/pre_steer"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def health_url(raw: str) -> str:
    """Derive `/health` from a base URL or `/v0/pre_steer` URL."""
    parts = urlsplit(raw.strip())
    return urlunsplit((parts.scheme, parts.netloc, "/health", "", ""))


def is_loopback_url(raw: str) -> bool:
    """True when URL is blank or targets local loopback (127.0.0.1, localhost, ::1)."""
    s = (raw or "").strip()
    if not s:
        return True
    host = (urlsplit(s).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def normalize_utterance(text: str) -> str:
    """Normalize caller utterance for dedupe (case, whitespace, and punctuation insensitive)."""
    if not text:
        return ""
    cleaned = _PUNCT_SPACE_RE.sub(" ", text.lower())
    cleaned = _NON_WORD_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def history_from_ctx(chat_ctx: Any, *, limit: int = HISTORY_LIMIT) -> list[dict[str, str]]:
    """Extract oldest-first `[{"role": "ai"|"caller", "text": ...}]` from a LiveKit `ChatContext`."""
    out: list[dict[str, str]] = []
    for item in getattr(chat_ctx, "items", None) or []:
        if getattr(item, _EPHEMERAL_MARKER_ATTR, False):
            continue
        role = getattr(item, "role", None)
        if role not in ("user", "assistant"):
            continue
        text = getattr(item, "text_content", None)
        if isinstance(text, str) and text.strip():
            out.append({"role": "caller" if role == "user" else "ai", "text": text.strip()})
    return out[-limit:] if limit > 0 else out


def _ai_turn_count_from_ctx(chat_ctx: Any) -> int:
    count = 0
    for item in getattr(chat_ctx, "items", None) or []:
        if getattr(item, _EPHEMERAL_MARKER_ATTR, False):
            continue
        if getattr(item, "role", None) != "assistant":
            continue
        text = getattr(item, "text_content", None)
        if isinstance(text, str) and text.strip():
            count += 1
    return count


def _dedupe_key(ai_count: int, history: list[dict[str, str]]) -> tuple[int, str, str] | None:
    if not history or history[-1]["role"] != "caller":
        return None
    caller_raw = history[-1]["text"].strip()
    if not caller_raw:
        return None
    caller_norm = normalize_utterance(caller_raw) or caller_raw.lower()
    last_ai_norm = ""
    for msg in reversed(history[:-1]):
        if msg["role"] == "ai":
            last_ai_norm = normalize_utterance(msg["text"])
            break
    return (ai_count, last_ai_norm, caller_norm)


def _caller_words(history: list[dict[str, str]]) -> tuple[str, ...]:
    if not history or history[-1]["role"] != "caller":
        return ()
    return tuple(normalize_utterance(history[-1]["text"]).split())


def _word_delta(old_words: Sequence[str], new_words: Sequence[str]) -> int:
    """Word-level delta between two normalized caller utterances."""
    old_t = tuple(old_words)
    new_t = tuple(new_words)
    if old_t == new_t:
        return 0
    if old_t and len(new_t) >= len(old_t) and new_t[: len(old_t)] == old_t:
        return len(new_t) - len(old_t)
    if not old_t:
        return len(new_t)
    if not new_t:
        return len(old_t)
    prev = [0] * (len(new_t) + 1)
    for w_old in old_t:
        curr = [0] * (len(new_t) + 1)
        for j, w_new in enumerate(new_t, 1):
            if w_old == w_new:
                curr[j] = prev[j - 1] + 1
            else:
                left = curr[j - 1]
                up = prev[j]
                curr[j] = left if left >= up else up
        prev = curr
    return len(old_t) + len(new_t) - 2 * prev[-1]


def sanitize_steer(raw: Any, *, max_words: int = MAX_STEER_WORDS) -> tuple[str | None, str | None]:
    """Validate and clean a pre-reply steer into a concise plain 1-line direction.

    Returns `(clean_steer, reject_reason)`. Strips meta tags and quotes, enforces `<= max_words`,
    and rejects clinical/mind-reading/sensor meta leaks.
    """
    if not isinstance(raw, str):
        return None, "empty_steer"
    cleaned = _META_TAG_RE.sub(" ", raw)
    cleaned = cleaned.replace("\n", " ").replace("\r", " ")
    cleaned = cleaned.replace('"', "").replace("\u201c", "").replace("\u201d", "")
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned or cleaned.upper().strip(" .!-") in ("NONE", "NULL"):
        return None, "move_none"
    if _FORBIDDEN_STEER_RE.search(cleaned):
        return None, "steer_leak"
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(",;:") + "."
    return cleaned, None


def format_ephemeral_instruction(steer: str) -> str:
    """Wrap a validated plain steer as a clean, tag-free single-turn system note."""
    return (
        "For this single reply only, follow this direction naturally in your own spoken voice "
        "without mentioning or quoting it — answer any direct question they asked first, and do not "
        f"invent physical-world travel, restaurant, or dining stories from your past: {steer}"
    )


@dataclass(frozen=True)
class AudioSnapshot:
    """VAD-gated summary of the caller's latest turn audio window."""

    vad_active: bool
    voiced_ms: int
    rms: float
    rms_dbfs: float
    duration_s: float
    pre_turn_pause_s: float
    caller_wav_b64: str | None
    wav_bytes: int = 0


def _to_mono_16k_int16(pcm_bytes: bytes, sample_rate: int, num_channels: int) -> bytes:
    """Convert raw PCM16 LE bytes of any channel count / rate into 16 kHz mono PCM16 LE."""
    if not pcm_bytes or sample_rate <= 0 or num_channels <= 0:
        return b""
    usable = len(pcm_bytes) - (len(pcm_bytes) % (2 * num_channels))
    if usable <= 0:
        return b""
    if np is not None:
        arr = np.frombuffer(pcm_bytes[:usable], dtype=np.int16)
        if num_channels > 1:
            arr = arr.reshape(-1, num_channels).mean(axis=1).astype(np.float32)
        else:
            arr = arr.astype(np.float32)
        if sample_rate != TARGET_SAMPLE_RATE and arr.size > 0:
            n_out = max(1, int(round(arr.size * TARGET_SAMPLE_RATE / float(sample_rate))))
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            arr = np.interp(x_new, x_old, arr)
        clipped = np.clip(np.round(arr), -32768, 32767).astype(np.int16)
        return clipped.tobytes()

    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if num_channels > 1:
        mono = [
            int(sum(samples[i + c] for c in range(num_channels)) / num_channels)
            for i in range(0, len(samples), num_channels)
        ]
    else:
        mono = list(samples)
    if sample_rate != TARGET_SAMPLE_RATE and mono:
        n_out = max(1, int(round(len(mono) * TARGET_SAMPLE_RATE / float(sample_rate))))
        scale = len(mono) / float(n_out)
        mono = [mono[min(len(mono) - 1, int(i * scale))] for i in range(n_out)]
    out = array.array("h", (max(-32768, min(32767, v)) for v in mono))
    return out.tobytes()


def _pcm16_rms(pcm_bytes: bytes) -> float:
    """Normalized RMS energy in `[0.0, 1.0]` for PCM16 LE bytes."""
    if len(pcm_bytes) < 2:
        return 0.0
    if np is not None:
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr * arr)))
    samples = array.array("h")
    samples.frombytes(pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)])
    if not samples:
        return 0.0
    mean_sq = sum((s / 32768.0) ** 2 for s in samples) / len(samples)
    return math.sqrt(mean_sq)


def _linear16_to_ulaw_sample(sample: int) -> int:
    """Encode one signed 16-bit PCM sample to an 8-bit ITU-T G.711 mu-law byte."""
    if sample < 0:
        sign = 0x80
        mag = -sample
    else:
        sign = 0x00
        mag = sample
    if mag > _MULAW_CLIP:
        mag = _MULAW_CLIP
    mag += _MULAW_BIAS
    exp = mag.bit_length() - 8
    mantissa = (mag >> (exp + 3)) & 0x0F
    return (~(sign | (exp << 4) | mantissa)) & 0xFF


def _downsample_16k_to_8k_ulaw(pcm16_16k_mono: bytes) -> bytes:
    """Downsample 16 kHz mono PCM16 LE to 8 kHz G.711 mu-law bytes (zero audioop dependency)."""
    usable = len(pcm16_16k_mono) - (len(pcm16_16k_mono) % 2)
    if usable <= 0:
        return b""
    if np is not None:
        arr = np.frombuffer(pcm16_16k_mono[:usable], dtype=np.int16)
        n_pairs = arr.size // 2
        if n_pairs > 0:
            down = np.rint(
                (arr[: n_pairs * 2 : 2].astype(np.int32) + arr[1 : n_pairs * 2 : 2].astype(np.int32)) * 0.5
            ).astype(np.int32)
        else:
            down = arr.astype(np.int32)
        sign = np.where(down < 0, 0x80, 0x00)
        mag = np.minimum(np.abs(down), _MULAW_CLIP) + _MULAW_BIAS
        exp = np.zeros_like(mag)
        exp = np.where(mag >= 0x0100, 1, exp)
        exp = np.where(mag >= 0x0200, 2, exp)
        exp = np.where(mag >= 0x0400, 3, exp)
        exp = np.where(mag >= 0x0800, 4, exp)
        exp = np.where(mag >= 0x1000, 5, exp)
        exp = np.where(mag >= 0x2000, 6, exp)
        exp = np.where(mag >= 0x4000, 7, exp)
        mantissa = (mag >> (exp + 3)) & 0x0F
        ulaw = (~(sign | (exp << 4) | mantissa)) & 0xFF
        return ulaw.astype(np.uint8).tobytes()

    samples = array.array("h")
    samples.frombytes(pcm16_16k_mono[:usable])
    n_pairs = len(samples) // 2
    if n_pairs > 0:
        return bytes(
            _linear16_to_ulaw_sample(int(round((samples[2 * i] + samples[2 * i + 1]) * 0.5)))
            for i in range(n_pairs)
        )
    return bytes(_linear16_to_ulaw_sample(s) for s in samples)


def _encode_mulaw_wav_bytes(pcm16_16k_mono: bytes) -> bytes:
    """Encode 16 kHz mono PCM16 bytes into a compact 8 kHz G.711 mu-law WAV (`wFormatTag = 7`)."""
    ulaw_data = _downsample_16k_to_8k_ulaw(pcm16_16k_mono)
    data_size = len(ulaw_data)
    pad = b"\x00" if (data_size & 1) else b""
    fmt_chunk = struct.pack(
        "<4sIHHIIHHH",
        b"fmt ",
        18,
        WAVE_FORMAT_MULAW,
        1,
        EXPORT_SAMPLE_RATE,
        EXPORT_SAMPLE_RATE,
        1,
        8,
        0,
    )
    fact_chunk = struct.pack("<4sII", b"fact", 4, data_size)
    data_header = struct.pack("<4sI", b"data", data_size)
    riff_size = 4 + len(fmt_chunk) + len(fact_chunk) + len(data_header) + data_size + len(pad)
    riff_header = struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE")
    return riff_header + fmt_chunk + fact_chunk + data_header + ulaw_data + pad


class CallerAudioBuffer:
    """VAD-gated ring buffer capturing the caller's latest active speech (`<= 2.5 s` exported).

    Converts incoming frames to 16 kHz mono PCM16, trims silence, caps exported speech to `<= 2.5 s`,
    encodes to compact 8 kHz G.711 mu-law WAV (`<= 20.5 KB`), and gates out silent/short clips
    (`voiced_ms < 400` or `rms < vad_rms_threshold`) so silence never reaches the audio sensor.
    """

    def __init__(
        self,
        *,
        max_seconds: float = MAX_AUDIO_S,
        min_voiced_ms: int = MIN_VOICED_MS,
        vad_rms_threshold: float = DEFAULT_VAD_RMS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_export_frames = max(1, int(round((max_seconds * 1000.0) / VAD_FRAME_MS)))
        ring_frames = max(self._max_export_frames, int(round((RING_BUFFER_S * 1000.0) / VAD_FRAME_MS)))
        self._min_voiced_ms = int(min_voiced_ms)
        self._vad_rms_threshold = float(vad_rms_threshold)
        self._clock = clock
        self._pending = bytearray()
        self._frames: deque[tuple[bytes, float, bool, float]] = deque(maxlen=ring_frames)
        self._last_ai_end_at: float | None = None
        self._first_voiced_at: float | None = None

    def reset(self) -> None:
        self._frames.clear()
        self._pending.clear()
        self._first_voiced_at = None

    def mark_ai_reply_ended(self, at: float | None = None) -> None:
        self._last_ai_end_at = self._clock() if at is None else float(at)

    def push_pcm16(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        num_channels: int = 1,
        now: float | None = None,
    ) -> None:
        mono16k = _to_mono_16k_int16(pcm_bytes, sample_rate, num_channels)
        if not mono16k:
            return
        ts = self._clock() if now is None else float(now)
        self._pending.extend(mono16k)
        frame_bytes = VAD_FRAME_SAMPLES * 2
        while len(self._pending) >= frame_bytes:
            chunk = bytes(self._pending[:frame_bytes])
            del self._pending[:frame_bytes]
            rms = _pcm16_rms(chunk)
            voiced = rms >= self._vad_rms_threshold
            if voiced and self._first_voiced_at is None:
                self._first_voiced_at = ts
            self._frames.append((chunk, rms, voiced, ts))

    def push_frame(self, frame: Any) -> None:
        data = getattr(frame, "data", None)
        if data is None:
            return
        raw = bytes(data)
        sr = int(getattr(frame, "sample_rate", TARGET_SAMPLE_RATE) or TARGET_SAMPLE_RATE)
        ch = int(getattr(frame, "num_channels", 1) or 1)
        self.push_pcm16(raw, sample_rate=sr, num_channels=ch)

    def snapshot(self, *, reset: bool = True) -> AudioSnapshot:
        frames = list(self._frames)
        first_voiced_ts = self._first_voiced_at
        if reset:
            self.reset()

        pre_turn_pause_s = 0.0
        if self._last_ai_end_at is not None and first_voiced_ts is not None:
            pre_turn_pause_s = round(max(0.0, first_voiced_ts - self._last_ai_end_at), 2)

        voiced_indices = [i for i, (_, _, v, _) in enumerate(frames) if v]
        if not voiced_indices:
            return AudioSnapshot(
                vad_active=False,
                voiced_ms=0,
                rms=0.0,
                rms_dbfs=-96.0,
                duration_s=0.0,
                pre_turn_pause_s=pre_turn_pause_s,
                caller_wav_b64=None,
                wav_bytes=0,
            )

        start = max(0, voiced_indices[0] - TRIM_PAD_FRAMES)
        end = min(len(frames), voiced_indices[-1] + 1 + TRIM_PAD_FRAMES)
        trimmed = frames[start:end]
        if len(trimmed) > self._max_export_frames:
            trimmed = trimmed[-self._max_export_frames:]

        voiced_ms = sum(1 for _, _, v, _ in trimmed if v) * VAD_FRAME_MS
        pcm = b"".join(f[0] for f in trimmed)
        rms = _pcm16_rms(pcm)
        rms_dbfs = round(20.0 * math.log10(max(rms, 1e-5)), 1)
        duration_s = round(len(pcm) / float(TARGET_SAMPLE_RATE * 2), 2)

        vad_active = voiced_ms >= self._min_voiced_ms and rms >= self._vad_rms_threshold
        if vad_active:
            wav_raw = _encode_mulaw_wav_bytes(pcm)
            wav_bytes = len(wav_raw)
            wav_b64: str | None = base64.b64encode(wav_raw).decode("ascii")
        else:
            wav_bytes = 0
            wav_b64 = None

        return AudioSnapshot(
            vad_active=vad_active,
            voiced_ms=voiced_ms,
            rms=round(rms, 5),
            rms_dbfs=rms_dbfs,
            duration_s=duration_s,
            pre_turn_pause_s=pre_turn_pause_s,
            caller_wav_b64=wav_b64,
            wav_bytes=wav_bytes,
        )


@dataclass
class PreSteerOutcome:
    """Parsed `/v0/pre_steer` response (or fail-open fallback)."""

    top_tone: str | None = None
    laughing_prob: float | None = None
    friction_override: bool = False
    move: str = "NONE"
    steer: str | None = None
    sensor_ms: int = 0
    director_ms: int = 0
    pre_steer_ms: int = 0
    fallback_reason: str | None = None


@dataclass
class _SpeculativePreSteer:
    key: tuple[int, str, str]
    ai_count: int
    caller_words: tuple[str, ...]
    turn_num: int
    snap: AudioSnapshot
    payload_bytes: int
    started_at: float
    task: asyncio.Task[PreSteerOutcome]
    started_before_resolve: bool = True
    speculate_dedupes: int = 0
    resolve_uses: int = 0


def _is_stale_spec_plain_repair(spec: _SpeculativePreSteer, delta: int) -> bool:
    """True when a completed speculative request returned a non-friction `plain_repair` on a
    shorter/different partial (`delta > 0`), which must never be reused onto a finished sentence."""
    if delta <= 0 or not spec.task.done() or spec.task.cancelled():
        return False
    try:
        prev = spec.task.result()
    except Exception:
        return False
    return prev.move == "plain_repair" and not prev.friction_override


class CascadeBmClient:
    """Per-call Behaviour Model v3.5 HTTP client, audio buffer, and speculative pre-steer coordinator."""

    def __init__(
        self,
        call_id: str,
        url: str,
        api_key: str = "",
        *,
        http: aiohttp.ClientSession | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        inline_wait_s: float = DEFAULT_INLINE_WAIT_S,
        post_cancel_wait_s: float = DEFAULT_POST_CANCEL_WAIT_S,
        interim_debounce_s: float = DEFAULT_INTERIM_DEBOUNCE_S,
        audio_buffer: CallerAudioBuffer | None = None,
    ) -> None:
        self.call_id = call_id
        self.url = endpoint_url(url)
        self.health_url = health_url(url)
        self._api_key = (api_key or "").strip()
        self._http = http
        self._owns_http = http is None
        self.timeout_s = float(timeout_s)
        self.inline_wait_s = float(inline_wait_s)
        self.post_cancel_wait_s = float(post_cancel_wait_s)
        self.interim_debounce_s = float(interim_debounce_s)
        self.audio_buffer = audio_buffer if audio_buffer is not None else CallerAudioBuffer()
        self._turn = 0
        self._warmup_task: asyncio.Task[bool] | None = None
        self._spec: _SpeculativePreSteer | None = None
        self._interim_handle: asyncio.TimerHandle | None = None
        self._agent_speaking = False
        self._last_cancel_at: float | None = None
        self._skipped_in_flight = 0
        self._turn_final_word_confs: list[float] = []
        self._latest_interim_word_confs: list[float] = []
        self.last_outcome: PreSteerOutcome | None = None

    @classmethod
    def from_config(
        cls,
        call_id: str,
        cfg: dict[str, Any],
        *,
        shares_local_mlx: bool = False,
        inline_wait_explicit: bool = False,
    ) -> CascadeBmClient | None:
        """Construct a client when `BM_ENABLED=1`, else return None (strict no-op when off)."""
        if not cfg.get("BM_ENABLED"):
            return None
        raw_url = (cfg.get("BM_URL") or "").strip()
        if not raw_url:
            raw_url = f"http://127.0.0.1:{cfg['BM_PORT']}/v0/pre_steer"
        inline_wait_s = float(cfg.get("BM_INLINE_WAIT_S", DEFAULT_INLINE_WAIT_S))
        if shares_local_mlx and not inline_wait_explicit:
            inline_wait_s = max(inline_wait_s, MLX_SHARED_INLINE_WAIT_S)
        timeout_s = max(float(cfg.get("BM_TIMEOUT_S", DEFAULT_TIMEOUT_S)), inline_wait_s)
        return cls(
            call_id=call_id,
            url=raw_url,
            api_key=cfg.get("BM_API_KEY", ""),
            timeout_s=timeout_s,
            inline_wait_s=inline_wait_s,
        )

    def _cancel_interim(self) -> None:
        handle = self._interim_handle
        self._interim_handle = None
        if handle is not None:
            handle.cancel()

    def _cancel_speculative(self) -> None:
        spec = self._spec
        self._spec = None
        if spec is not None and not spec.task.done():
            spec.task.cancel()

    async def aclose(self) -> None:
        self._cancel_interim()
        tasks: list[asyncio.Task[Any]] = []
        if self._warmup_task is not None and not self._warmup_task.done():
            self._warmup_task.cancel()
            tasks.append(self._warmup_task)
        self._warmup_task = None
        if self._spec is not None and not self._spec.task.done():
            self._spec.task.cancel()
            tasks.append(self._spec.task)
        self._spec = None
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._owns_http and self._http is not None and not self._http.closed:
            await self._http.close()

    def _client(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            connector = aiohttp.TCPConnector(
                keepalive_timeout=CONNECTOR_KEEPALIVE_TIMEOUT_S,
                ttl_dns_cache=CONNECTOR_DNS_CACHE_TTL_S,
                limit=CONNECTOR_LIMIT,
                limit_per_host=CONNECTOR_LIMIT,
            )
            self._http = aiohttp.ClientSession(connector=connector)
            self._owns_http = True
        return self._http

    async def _do_warmup(self) -> bool:
        warm_timeout_s = min(2.0, max(self.timeout_s, 1.5))
        timeout = aiohttp.ClientTimeout(total=warm_timeout_s)
        try:
            async with asyncio.timeout(warm_timeout_s):
                async with self._client().get(self.health_url, timeout=timeout) as resp:
                    await resp.read()
                    return resp.status == 200
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("cascade_bm warmup failed cleanly on %s", self.call_id, exc_info=True)
            return False

    def warmup(self) -> asyncio.Task[bool] | None:
        """Non-blocking connection pre-warm (`GET /health`); safe without a running loop."""
        if self._warmup_task is not None and not self._warmup_task.cancelled():
            return self._warmup_task
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        self._warmup_task = loop.create_task(self._do_warmup(), name=f"cascade_bm_warmup_{self.call_id}")
        return self._warmup_task

    def set_agent_speaking(self, speaking: bool) -> None:
        """Reset caller audio when agent playback begins; stamp pause clock when playback ends."""
        was_speaking = self._agent_speaking
        self._agent_speaking = bool(speaking)
        if self._agent_speaking:
            self._cancel_interim()
            self.audio_buffer.reset()
            self._reset_stt_confidence()
        elif was_speaking:
            self.audio_buffer.mark_ai_reply_ended()

    def on_agent_state_changed(self, old_state: Any, new_state: Any) -> None:
        if new_state == "speaking":
            self.set_agent_speaking(True)
        else:
            was = self._agent_speaking or old_state == "speaking"
            self._agent_speaking = False
            if was:
                self.audio_buffer.mark_ai_reply_ended()

    def _reset_stt_confidence(self) -> None:
        self._turn_final_word_confs.clear()
        self._latest_interim_word_confs.clear()

    def observe_stt_event(self, ev: Any, *, is_final: bool | None = None) -> None:
        """Extract optional per-word / segment STT confidence from a LiveKit `SpeechEvent`."""
        try:
            alts = getattr(ev, "alternatives", None)
            if not isinstance(alts, (list, tuple)) or not alts:
                return
            alt = alts[0]
            words = getattr(alt, "words", None)
            confs: list[float] = []
            if isinstance(words, (list, tuple)):
                for w in words:
                    c = getattr(w, "confidence", None)
                    if (
                        isinstance(c, (int, float))
                        and not isinstance(c, bool)
                        and math.isfinite(c)
                        and 0.0 <= float(c) <= 1.0
                    ):
                        confs.append(float(c))
            if not confs:
                seg = getattr(alt, "confidence", None)
                if (
                    isinstance(seg, (int, float))
                    and not isinstance(seg, bool)
                    and math.isfinite(seg)
                    and 0.0 < float(seg) <= 1.0
                ):
                    confs.append(float(seg))
            if not confs:
                return
            if is_final is None:
                ev_type = getattr(ev, "type", None)
                ev_val = getattr(ev_type, "value", ev_type)
                is_final = str(ev_val).lower() == "final_transcript"
            if is_final:
                self._turn_final_word_confs.extend(confs)
                self._latest_interim_word_confs = []
            else:
                self._latest_interim_word_confs = confs
        except Exception:
            log.debug("cascade_bm stt confidence observe skipped malformed event", exc_info=True)

    def _stt_confidence_summary(self, *, include_interim: bool) -> tuple[float | None, float | None]:
        confs = (
            [*self._turn_final_word_confs, *self._latest_interim_word_confs]
            if include_interim or not self._turn_final_word_confs
            else list(self._turn_final_word_confs)
        )
        if not confs:
            return None, None
        return round(min(confs), 4), round(sum(confs) / len(confs), 4)

    async def observe_stt_audio(self, frames: AsyncIterable[Any]) -> AsyncIterable[Any]:
        """Tap caller audio frames into `CallerAudioBuffer` while yielding every frame untouched."""
        async for frame in frames:
            try:
                self.audio_buffer.push_frame(frame)
            except Exception:
                log.debug("cascade_bm audio tap skipped malformed frame", exc_info=True)
            yield frame

    async def _post_pre_steer(
        self,
        payload: dict[str, Any],
        *,
        body_bytes: bytes | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        raw_body = body_bytes if body_bytes is not None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        timeout = aiohttp.ClientTimeout(total=self.timeout_s)
        async with asyncio.timeout(self.timeout_s):
            async with self._client().post(self.url, data=raw_body, headers=headers, timeout=timeout) as resp:
                if resp.status != 200:
                    await resp.read()
                    return resp.status, None
                data = await resp.json(content_type=None)
                return 200, data if isinstance(data, dict) else None

    async def _run_pre_steer(self, payload: dict[str, Any], body_bytes: bytes) -> PreSteerOutcome:
        outcome = PreSteerOutcome()
        t0 = time.monotonic()
        try:
            status, body = await self._post_pre_steer(payload, body_bytes=body_bytes)
            outcome.pre_steer_ms = round((time.monotonic() - t0) * 1000)
            if status != 200 or body is None:
                outcome.fallback_reason = f"http_{status}"
                return outcome

            outcome.top_tone = body.get("top_tone")
            outcome.laughing_prob = body.get("laughing_prob")
            outcome.friction_override = bool(body.get("friction_override", False))
            ms_obj = body.get("ms") if isinstance(body.get("ms"), dict) else {}
            outcome.sensor_ms = int(body.get("sensor_ms", body.get("jev_ms", ms_obj.get("sensor", ms_obj.get("jev", 0)))) or 0)
            outcome.director_ms = int(body.get("director_ms", body.get("steer_llm_ms", ms_obj.get("director", ms_obj.get("steer_llm", 0)))) or 0)

            raw_move = str(body.get("move") or "NONE").strip()
            if not raw_move or raw_move.upper() == "NONE":
                outcome.move = "NONE"
                outcome.fallback_reason = "move_none"
            else:
                clean_steer, reject_reason = sanitize_steer(body.get("steer"))
                if clean_steer is None:
                    outcome.move = "NONE"
                    outcome.fallback_reason = reject_reason or "empty_steer"
                else:
                    outcome.move = raw_move
                    outcome.steer = clean_steer
        except (TimeoutError, asyncio.TimeoutError):
            outcome.pre_steer_ms = round((time.monotonic() - t0) * 1000)
            outcome.fallback_reason = "timeout"
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, ValueError, OSError) as exc:
            outcome.pre_steer_ms = round((time.monotonic() - t0) * 1000)
            outcome.fallback_reason = f"error:{type(exc).__name__}"
        except Exception as exc:
            outcome.pre_steer_ms = round((time.monotonic() - t0) * 1000)
            outcome.fallback_reason = f"error:{type(exc).__name__}"
        return outcome

    def _start_or_reuse_speculative(
        self,
        *,
        key: tuple[int, str, str],
        ai_count: int,
        caller_words: tuple[str, ...],
        history: list[dict[str, str]],
        from_speculate: bool,
        allow_supersede: bool = False,
        from_interim: bool = False,
    ) -> tuple[_SpeculativePreSteer, bool, str]:
        now = time.monotonic()
        existing = self._spec
        if existing is not None and not existing.task.cancelled():
            age_s = now - existing.started_at
            in_flight = not existing.task.done()

            if existing.key == key and age_s <= SPECULATIVE_TTL_S:
                if from_speculate:
                    existing.speculate_dedupes += 1
                return existing, True, "exact"

            if from_speculate and not allow_supersede:
                if in_flight:
                    self._skipped_in_flight += 1
                    existing.speculate_dedupes += 1
                    return existing, True, "near_in_flight"

                if (
                    from_interim
                    and existing.ai_count == ai_count
                    and age_s < INTERIM_SAME_TURN_THROTTLE_S
                ):
                    existing.speculate_dedupes += 1
                    return existing, True, "interim_throttled"

                delta = _word_delta(existing.caller_words, caller_words)
                if (
                    existing.ai_count == ai_count
                    and age_s <= SPECULATIVE_COOLDOWN_S
                    and delta <= SPECULATIVE_COOLDOWN_MAX_DELTA
                    and not _is_stale_spec_plain_repair(existing, delta)
                ):
                    existing.speculate_dedupes += 1
                    return existing, True, "near_done"
            else:
                if existing.ai_count == ai_count and age_s <= SPECULATIVE_TTL_S:
                    delta = _word_delta(existing.caller_words, caller_words)
                    if in_flight and delta <= NEAR_IN_FLIGHT_MAX_DELTA:
                        if from_speculate:
                            existing.speculate_dedupes += 1
                        return existing, True, "near_in_flight"
                    if (
                        (not in_flight)
                        and delta <= NEAR_DONE_MAX_DELTA
                        and not _is_stale_spec_plain_repair(existing, delta)
                    ):
                        if from_speculate:
                            existing.speculate_dedupes += 1
                        return existing, True, "near_done"

        self._cancel_speculative()
        self._turn += 1
        turn_num = self._turn
        snap = self.audio_buffer.snapshot(reset=False)
        stt_min_conf, stt_mean_conf = self._stt_confidence_summary(include_interim=from_interim)
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "turn": turn_num,
            "history": history,
            "speculative": bool(from_interim),
            "vad_active": snap.vad_active,
            "voiced_ms": snap.voiced_ms,
            "pre_turn_pause_s": snap.pre_turn_pause_s,
        }
        if stt_min_conf is not None and stt_mean_conf is not None:
            payload["stt_min_word_conf"] = stt_min_conf
            payload["stt_mean_word_conf"] = stt_mean_conf
        if snap.vad_active and snap.caller_wav_b64:
            payload["caller_wav_b64"] = snap.caller_wav_b64
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        task = asyncio.create_task(
            self._run_pre_steer(payload, body_bytes),
            name=f"cascade_bm_pre_steer_{self.call_id}_{turn_num}",
        )
        spec = _SpeculativePreSteer(
            key=key,
            ai_count=ai_count,
            caller_words=caller_words,
            turn_num=turn_num,
            snap=snap,
            payload_bytes=len(body_bytes),
            started_at=now,
            task=task,
            started_before_resolve=from_speculate,
        )
        self._spec = spec
        return spec, False, "fresh"

    def speculate_from_ctx(
        self, chat_ctx: Any, *, allow_supersede: bool = False
    ) -> asyncio.Task[PreSteerOutcome] | None:
        """Start or dedupe speculative `/v0/pre_steer` from a `chat_ctx` ending on a caller turn."""
        self._cancel_interim()
        history = history_from_ctx(chat_ctx)
        ai_count = _ai_turn_count_from_ctx(chat_ctx)
        key = _dedupe_key(ai_count, history)
        if key is None:
            return None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return None
        spec, _, _ = self._start_or_reuse_speculative(
            key=key,
            ai_count=ai_count,
            caller_words=_caller_words(history),
            history=history,
            from_speculate=True,
            allow_supersede=allow_supersede,
        )
        return spec.task

    def speculate_interim(
        self,
        transcript: str,
        *,
        base_ctx: Any = None,
    ) -> bool:
        """Schedule debounced speculative `/v0/pre_steer` once an interim transcript stabilizes."""
        if self.interim_debounce_s <= 0.0 or self._agent_speaking:
            return False
        text = (transcript or "").strip()
        norm = normalize_utterance(text)
        if not text or not norm or len(norm.split()) < MIN_INTERIM_SPECULATE_WORDS:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        self._cancel_interim()

        def _fire() -> None:
            self._interim_handle = None
            if self._agent_speaking:
                return
            self.speculate_transcript(text, base_ctx=base_ctx, from_interim=True)

        self._interim_handle = loop.call_later(self.interim_debounce_s, _fire)
        return True

    def speculate_transcript(
        self,
        transcript: str,
        *,
        base_ctx: Any = None,
        from_interim: bool = False,
    ) -> asyncio.Task[PreSteerOutcome] | None:
        """Start or dedupe speculative `/v0/pre_steer` when a transcript arrives."""
        self._cancel_interim()
        text = (transcript or "").strip()
        norm = normalize_utterance(text)
        if not text or not norm or len(norm.split()) < MIN_SPECULATE_WORDS:
            return None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return None

        base_history = history_from_ctx(base_ctx) if base_ctx is not None else []
        ai_count = _ai_turn_count_from_ctx(base_ctx) if base_ctx is not None else 0
        new_words = tuple(norm.split())
        if base_history and base_history[-1]["role"] == "caller":
            prev_text = base_history[-1]["text"]
            prev_words = tuple(normalize_utterance(prev_text).split())
            if prev_words == new_words or (
                prev_words and len(prev_words) >= len(new_words) and prev_words[-len(new_words):] == new_words
            ):
                history = base_history[-HISTORY_LIMIT:]
            elif prev_words and len(new_words) >= len(prev_words) and new_words[: len(prev_words)] == prev_words:
                history = [*base_history[:-1], {"role": "caller", "text": text}][-HISTORY_LIMIT:]
            else:
                combined = f"{prev_text} {text}".strip()
                history = [*base_history[:-1], {"role": "caller", "text": combined}][-HISTORY_LIMIT:]
        else:
            history = [*base_history, {"role": "caller", "text": text}][-HISTORY_LIMIT:]

        key = _dedupe_key(ai_count, history)
        if key is None:
            return None
        spec, _, _ = self._start_or_reuse_speculative(
            key=key,
            ai_count=ai_count,
            caller_words=_caller_words(history),
            history=history,
            from_speculate=True,
            from_interim=from_interim,
        )
        return spec.task

    async def resolve_turn_steer(
        self,
        chat_ctx: Any,
        *,
        on_outcome: Callable[[PreSteerOutcome], None] | None = None,
    ) -> tuple[PreSteerOutcome, dict[str, Any]]:
        """Await or reuse the speculative pre-steer for the caller turn at the end of `chat_ctx`.

        Returns `(outcome, telemetry_record)`. Fails open cleanly on timeout/HTTP error and vetoes
        stale speculative `plain_repair` results (`stale_spec_plain_repair_dropped`).
        """
        self._cancel_interim()
        history = history_from_ctx(chat_ctx)
        ai_count = _ai_turn_count_from_ctx(chat_ctx)
        key = _dedupe_key(ai_count, history)
        if key is None:
            return PreSteerOutcome(fallback_reason="no_caller_turn"), {}

        caller_words = _caller_words(history)
        spec, reused, reuse_mode = self._start_or_reuse_speculative(
            key=key,
            ai_count=ai_count,
            caller_words=caller_words,
            history=history,
            from_speculate=False,
        )
        prior_uses = spec.resolve_uses
        spec.resolve_uses += 1
        speculative_hit = reused or spec.started_before_resolve
        deduped = (prior_uses > 0) or (spec.speculate_dedupes > 0)
        snap = spec.snap

        t_wait = time.monotonic()
        post_cancel_reentry = (
            self._last_cancel_at is not None
            and (t_wait - self._last_cancel_at) <= POST_CANCEL_REENTRY_WINDOW_S
        )
        self._last_cancel_at = None
        effective_wait_s = (
            min(self.inline_wait_s, self.post_cancel_wait_s)
            if post_cancel_reentry
            else self.inline_wait_s
        )
        if spec.task.done():
            inline_wait_ms = 0
            try:
                outcome = spec.task.result()
            except asyncio.CancelledError:
                outcome = PreSteerOutcome(
                    pre_steer_ms=round((time.monotonic() - spec.started_at) * 1000),
                    fallback_reason="cancelled",
                )
        else:
            try:
                outcome = await asyncio.wait_for(asyncio.shield(spec.task), timeout=effective_wait_s)
                inline_wait_ms = round((time.monotonic() - t_wait) * 1000)
            except (TimeoutError, asyncio.TimeoutError):
                inline_wait_ms = round((time.monotonic() - t_wait) * 1000)
                outcome = PreSteerOutcome(
                    pre_steer_ms=round((time.monotonic() - spec.started_at) * 1000),
                    fallback_reason="inline_wait_timeout",
                )
            except asyncio.CancelledError:
                self._last_cancel_at = time.monotonic()
                raise

        reuse_delta = _word_delta(spec.caller_words, caller_words)
        if (
            reuse_mode in ("near_done", "near_in_flight")
            and reuse_delta > 0
            and outcome.move == "plain_repair"
            and not outcome.friction_override
        ):
            outcome = PreSteerOutcome(
                top_tone=outcome.top_tone,
                laughing_prob=outcome.laughing_prob,
                friction_override=False,
                move="NONE",
                steer=None,
                pre_steer_ms=outcome.pre_steer_ms,
                sensor_ms=outcome.sensor_ms,
                director_ms=outcome.director_ms,
                fallback_reason="stale_spec_plain_repair_dropped",
            )

        skipped_in_flight = self._skipped_in_flight
        self._skipped_in_flight = 0
        self.last_outcome = outcome
        if on_outcome is not None:
            try:
                on_outcome(outcome)
            except Exception:
                log.debug("cascade_bm on_outcome callback failed", exc_info=True)

        rec: dict[str, Any] = {
            "call_id": self.call_id,
            "turn": spec.turn_num,
            "vad_active": snap.vad_active,
            "voiced_ms": snap.voiced_ms,
            "payload_bytes": spec.payload_bytes,
            "speculative_hit": speculative_hit,
            "inline_wait_ms": inline_wait_ms,
            "deduped": deduped,
            "reuse_mode": reuse_mode,
            "skipped_in_flight": skipped_in_flight,
            "top_tone": outcome.top_tone,
            "laughing_prob": outcome.laughing_prob,
            "friction_override": outcome.friction_override,
            "move": outcome.move,
            "steer": outcome.steer,
            "pre_steer_ms": outcome.pre_steer_ms,
            "sensor_ms": outcome.sensor_ms,
            "director_ms": outcome.director_ms,
            "fallback_reason": outcome.fallback_reason,
        }
        return outcome, rec

    def log_turn(self, rec: dict[str, Any]) -> None:
        """Emit one safe JSON telemetry log line (never contains BM_API_KEY or raw audio)."""
        if rec:
            log.info("cascade_bm_turn %s", json.dumps(rec, ensure_ascii=False))
