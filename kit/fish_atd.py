"""Fish Audio Realtime1-Mini-ATD WebSocket protocol client, caller audio buffer, and tag-safe sentence chunker.

Clean Apache-2.0 client glue modeled on the public ATD WebSocket wire protocol:
- connect to ``{url}?sr=16000``
- stream 16 kHz mono signed 16-bit little-endian PCM (``<i2``) as binary frames
- send JSON control frames ``{"type": "playing", "value": true|false}``
- receive JSON ``{"type": "tick", ...}`` (one per 320 ms) or ``{"type": "error", ...}`` frames

No Fish model weights are bundled or downloaded by this module; see THIRD-PARTY.md for FACL v1.1 terms
when running an external Fish ATD server.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import AsyncIterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import aiohttp

ATD_SAMPLE_RATE = 16000
ATD_CHUNK_MS = 320
ATD_CHUNK_SAMPLES = ATD_SAMPLE_RATE * ATD_CHUNK_MS // 1000  # 5120 samples per 320 ms tick
BYTES_PER_SAMPLE = 2  # 16-bit mono PCM (<i2)


class FishAtdError(RuntimeError):
    """Raised when the Fish ATD server returns an error frame or the WebSocket drops unrecoverably."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def normalize_atd_url(url: str, sample_rate: int = ATD_SAMPLE_RATE) -> str:
    """Attach ``sr=<sample_rate>`` to a ``ws://`` or ``wss://`` URL without clobbering existing params."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("ws", "wss") or not parts.netloc:
        raise ValueError(f"FISH_ATD_URL={url!r}: expected a ws:// or wss:// URL")
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "sr"]
    query.append(("sr", str(sample_rate)))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


class FishAtdClient:
    """Async WebSocket client for a Fish ATD turn-detection server."""

    def __init__(
        self,
        http: aiohttp.ClientSession,
        url: str,
        *,
        sample_rate: int = ATD_SAMPLE_RATE,
        heartbeat: float = 20.0,
        max_retries: int = 0,
        retry_delay: float = 0.25,
    ) -> None:
        self._http = http
        self.url = normalize_atd_url(url, sample_rate=sample_rate)
        self.sample_rate = sample_rate
        self._heartbeat = heartbeat
        self._max_retries = max(0, max_retries)
        self._retry_delay = retry_delay
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._playing = False
        self._closed = False

    @property
    def playing(self) -> bool:
        return self._playing

    @classmethod
    async def open(
        cls,
        http: aiohttp.ClientSession,
        url: str,
        *,
        sample_rate: int = ATD_SAMPLE_RATE,
        heartbeat: float = 20.0,
        max_retries: int = 0,
        retry_delay: float = 0.25,
    ) -> FishAtdClient:
        client = cls(
            http,
            url,
            sample_rate=sample_rate,
            heartbeat=heartbeat,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        await client.connect()
        return client

    async def connect(self) -> None:
        if self._closed:
            raise FishAtdError("cannot connect a closed FishAtdClient", code="closed")
        try:
            self._ws = await self._http.ws_connect(
                self.url,
                heartbeat=self._heartbeat,
                max_msg_size=2**24,
            )
        except aiohttp.ClientError as exc:
            raise FishAtdError(f"failed to connect to Fish ATD at {self.url}: {exc}", code="connect") from exc

    async def send_audio(self, pcm16: bytes | bytearray | memoryview) -> None:
        """Send 16 kHz mono ``<i2`` PCM bytes to the ATD server."""
        ws = self._ws
        if ws is None or ws.closed or not pcm16:
            return
        with contextlib.suppress(ConnectionError, aiohttp.ClientError):
            await ws.send_bytes(bytes(pcm16))

    async def set_playing(self, value: bool, *, force: bool = False) -> None:
        """Inform ATD whether agent audio playout holds the floor from this point in the stream."""
        value = bool(value)
        if not force and value == self._playing:
            return
        self._playing = value
        ws = self._ws
        if ws is None or ws.closed:
            return
        with contextlib.suppress(ConnectionError, aiohttp.ClientError):
            await ws.send_str(json.dumps({"type": "playing", "value": value}))

    async def ticks(self) -> AsyncIterator[dict]:
        """Yield JSON ``tick`` messages from the ATD server; reconnect up to ``max_retries`` on drops."""
        attempts = 0
        while not self._closed:
            ws = self._ws
            if ws is None:
                await self.connect()
                ws = self._ws
            assert ws is not None
            try:
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        kind = payload.get("type")
                        if kind == "error":
                            raise FishAtdError(
                                f"Fish ATD error ({payload.get('code', 'unknown')}): {payload.get('message', '')}",
                                code=payload.get("code"),
                            )
                        if kind == "tick":
                            attempts = 0
                            yield payload
                    elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING):
                        break
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        raise FishAtdError(f"Fish ATD WebSocket error: {ws.exception()}", code="ws_error")
            except FishAtdError:
                raise
            except (ConnectionError, aiohttp.ClientError, json.JSONDecodeError) as exc:
                if self._closed:
                    return
                if attempts >= self._max_retries:
                    raise FishAtdError(f"Fish ATD stream failed: {exc}", code="disconnect") from exc
            if self._closed:
                return
            if attempts >= self._max_retries:
                raise FishAtdError("Fish ATD WebSocket closed unexpectedly", code="disconnect")
            attempts += 1
            await asyncio.sleep(self._retry_delay * attempts)
            await self.connect()
            if self._playing:
                await self.set_playing(True, force=True)

    async def close(self) -> None:
        self._closed = True
        ws, self._ws = self._ws, None
        if ws is not None and not ws.closed:
            with contextlib.suppress(ConnectionError, aiohttp.ClientError):
                await ws.close()


class AudioRingBuffer:
    """Retention-bounded 16 kHz mono ``<i2`` PCM buffer addressable by session milliseconds."""

    def __init__(self, sample_rate: int = ATD_SAMPLE_RATE, max_seconds: float = 120.0) -> None:
        self.sample_rate = sample_rate
        self._max_samples = max(sample_rate, int(max_seconds * sample_rate))
        self._buf = bytearray()
        self._base_sample = 0
        self.total_samples = 0

    @property
    def now_s(self) -> float:
        return self.total_samples / self.sample_rate

    @property
    def now_ms(self) -> int:
        return (self.total_samples * 1000) // self.sample_rate

    def push(self, pcm16: bytes | bytearray | memoryview) -> None:
        data = bytes(pcm16)
        if len(data) % BYTES_PER_SAMPLE:
            data = data[: len(data) - 1]
        if not data:
            return
        self._buf.extend(data)
        self.total_samples += len(data) // BYTES_PER_SAMPLE
        excess = (len(self._buf) // BYTES_PER_SAMPLE) - self._max_samples
        if excess > 0:
            del self._buf[: excess * BYTES_PER_SAMPLE]
            self._base_sample += excess

    def slice_ms(self, start_ms: int, end_ms: int | None = None) -> bytes:
        """Return ``<i2`` PCM bytes for ``[start_ms, end_ms]`` clamped to retained audio."""
        s0 = max(self._base_sample, (max(0, start_ms) * self.sample_rate) // 1000)
        s1 = self.total_samples if end_ms is None else min(self.total_samples, (max(0, end_ms) * self.sample_rate) // 1000)
        if s1 <= s0:
            return b""
        b0 = (s0 - self._base_sample) * BYTES_PER_SAMPLE
        b1 = (s1 - self._base_sample) * BYTES_PER_SAMPLE
        return bytes(self._buf[b0:b1])


# --- Tag-safe sentence boundary chunking for TTS ---

_MARK = re.compile(r"[.!?,;:]+[\"')\]]*\s+|[。！？，；：、]+[”’」』）)]*\s*|\n\s*")
_END = re.compile(r"[.!?。！？\n]")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_BRACKET_TAG = re.compile(r"\[([A-Za-z][A-Za-z0-9_ :-]{0,40})\]")
_SPACES = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.!?,;:])")
MIN_WORDS = 2
LONG_WORDS = 30


def word_count(text: str) -> int:
    return sum((len(_CJK.findall(tok)) + 1) // 2 or 1 for tok in text.split())


def speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def sanitize_for_tts(
    text: str,
    *,
    strip_tags: bool = True,
    allow_tags: frozenset[str] = frozenset(),
) -> tuple[str, list[str]]:
    """Strip disallowed bracketed control tags (e.g. ``[end_call]``) before TTS synthesis.

    Returns ``(clean_text, stripped_tag_names)``. When ``strip_tags`` is ``False``, tags pass
    through verbatim and ``stripped_tag_names`` is empty.
    """
    if not strip_tags or "[" not in text:
        return text.strip(), []
    allowed = {t.strip().lower() for t in allow_tags if t.strip()}
    stripped: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1).strip().lower()
        if name in allowed:
            return match.group(0)
        stripped.append(name)
        return " "

    cleaned = _BRACKET_TAG.sub(_replace, text)
    cleaned = _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)
    cleaned = _SPACES.sub(" ", cleaned).strip()
    return cleaned, stripped


class SentenceChunker:
    """Splits streaming LLM deltas into TTS-ready sentences with bracket-tag safety.

    - Never splits numbers like ``12.50`` or ``1,000`` (punctuation requires trailing whitespace).
    - Holds back an unclosed ``[`` until ``]`` arrives so tags split across deltas (e.g.
      ``"[end_"`` + ``"call]"``) are still recognized and stripped before reaching TTS.
    - Collects any stripped control tags in ``self.stripped_tags`` for the caller to inspect.
    """

    def __init__(
        self,
        *,
        strip_tags: bool = True,
        allow_tags: frozenset[str] = frozenset(),
        min_words: int = MIN_WORDS,
        long_words: int = LONG_WORDS,
    ) -> None:
        self.strip_tags = strip_tags
        self.allow_tags = frozenset(t.strip().lower() for t in allow_tags if t.strip())
        self.min_words = min_words
        self.long_words = long_words
        self.buffer = ""
        self.stripped_tags: list[str] = []

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self.buffer += delta
        out: list[str] = []
        while (cut := self._cut()) is not None:
            piece = self.buffer[:cut]
            self.buffer = self.buffer[cut:]
            cleaned = self._clean(piece)
            if cleaned:
                out.append(cleaned)
        return out

    def flush(self) -> list[str]:
        rest, self.buffer = self.buffer, ""
        cleaned = self._clean(rest)
        return [cleaned] if cleaned else []

    def _clean(self, raw: str) -> str:
        text, tags = sanitize_for_tts(raw, strip_tags=self.strip_tags, allow_tags=self.allow_tags)
        if tags:
            self.stripped_tags.extend(tags)
        return text if speakable(text) else ""

    def _cut(self) -> int | None:
        open_idx = self.buffer.rfind("[")
        close_idx = self.buffer.rfind("]")
        safe_limit = open_idx if open_idx > close_idx else len(self.buffer)
        if safe_limit <= 0:
            return None
        prefix = self.buffer[:safe_limit]
        for match in _MARK.finditer(prefix):
            candidate = prefix[: match.end()]
            # Count words after stripping disallowed tags so a tag doesn't artificially trigger a split
            visible, _ = sanitize_for_tts(candidate, strip_tags=self.strip_tags, allow_tags=self.allow_tags)
            n = word_count(visible)
            if n >= self.long_words or (n >= self.min_words and _END.search(match.group())):
                return match.end()
        return None
