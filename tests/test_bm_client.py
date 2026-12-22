"""Offline unit tests for kit/bm_client.py (CallerAudioBuffer, speculative pre-steer,
stale plain_repair veto, SIZE_NOTE deferral, KV prefix-cache slot, MLX queue guard, and log privacy)."""
from __future__ import annotations

import asyncio
import base64
import logging
import math
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from livekit.agents import Agent, llm

import agent
from kit.bm_client import (
    EXPORT_SAMPLE_RATE,
    MLX_SHARED_INLINE_WAIT_S,
    WAVE_FORMAT_MULAW,
    CallerAudioBuffer,
    CascadeBmClient,
    PreSteerOutcome,
    endpoint_url,
    health_url,
    sanitize_steer,
)
from kit.helpers import GOODBYE, GOODBYE_CONFIRM, FarewellGuard, LaughBudget, config, size_note


def _sine_pcm16(seconds: float, *, sr: int = 16000, amp: float = 0.25, freq: float = 440.0, channels: int = 1) -> bytes:
    n = int(round(seconds * sr))
    vals = []
    for i in range(n):
        s = int(max(-32767, min(32767, round(32767.0 * amp * math.sin(2.0 * math.pi * freq * i / sr)))))
        for _ in range(channels):
            vals.append(s)
    return struct.pack(f"<{len(vals)}h", *vals)


def test_caller_audio_buffer_silence_gate_and_mulaw_wav_framing():
    now = {"t": 10.0}
    buf = CallerAudioBuffer(clock=lambda: now["t"])
    buf.mark_ai_reply_ended(at=9.2)

    # 1. Digital silence -> vad_active=False, NO caller_wav_b64
    buf.push_pcm16(bytes(16000 * 2), sample_rate=16000, num_channels=1, now=10.0)
    snap_silent = buf.snapshot(reset=True)
    assert snap_silent.vad_active is False
    assert snap_silent.voiced_ms == 0
    assert snap_silent.caller_wav_b64 is None
    assert snap_silent.wav_bytes == 0

    # 2. Ultra-short blip (200 ms < 400 ms min) -> vad_active=False
    buf.push_pcm16(_sine_pcm16(0.20), sample_rate=16000, num_channels=1, now=10.5)
    snap_short = buf.snapshot(reset=True)
    assert snap_short.vad_active is False
    assert snap_short.caller_wav_b64 is None

    # 3. Active 4.0 s stereo 48 kHz speech -> resampled to 16 kHz mono, capped to <= 2.5 s,
    #    encoded as 8 kHz G.711 mu-law WAV (wFormatTag=7, <= 20.5 KB)
    buf.push_pcm16(_sine_pcm16(4.0, sr=48000, channels=2), sample_rate=48000, num_channels=2, now=10.7)
    snap = buf.snapshot(reset=True)
    assert snap.vad_active is True
    assert snap.voiced_ms >= 2400
    assert snap.duration_s <= 2.5
    assert snap.pre_turn_pause_s == 1.5
    assert snap.caller_wav_b64 is not None
    raw_wav = base64.b64decode(snap.caller_wav_b64)
    assert len(raw_wav) == snap.wav_bytes <= 20500
    assert raw_wav[:4] == b"RIFF" and raw_wav[8:12] == b"WAVE"
    fmt_tag, channels, sr = struct.unpack_from("<HHI", raw_wav, 20)
    assert fmt_tag == WAVE_FORMAT_MULAW
    assert channels == 1
    assert sr == EXPORT_SAMPLE_RATE


def test_sanitize_steer_and_url_helpers():
    assert endpoint_url("http://127.0.0.1:8303") == "http://127.0.0.1:8303/v0/pre_steer"
    assert endpoint_url("http://127.0.0.1:8303/v0/pre_steer") == "http://127.0.0.1:8303/v0/pre_steer"
    assert health_url("http://127.0.0.1:8303/v0/pre_steer") == "http://127.0.0.1:8303/health"

    assert sanitize_steer("NONE") == (None, "move_none")
    assert sanitize_steer("Respond warmly [laughter] <tag>about</tag> their cat.") == ("Respond warmly about their cat.", None)
    assert sanitize_steer("Tell them you're deflecting right now") == (None, "steer_leak")
    assert sanitize_steer("Mention the audio sensor score") == (None, "steer_leak")
    long_steer = " ".join(f"word{i}" for i in range(40))
    clean, reason = sanitize_steer(long_steer)
    assert reason is None and clean is not None and len(clean.split()) == 25


def test_bm_enabled_0_is_strict_noop_and_mlx_queue_guard():
    cfg_off = config({})
    assert cfg_off["BM_ENABLED"] is False
    assert CascadeBmClient.from_config("room-1", cfg_off) is None
    assert agent.bm_shares_local_mlx(cfg_off) is False

    # BM_ENABLED=1 sharing local MLX (:8201): disables preemptive_generation and widens default inline wait to 1.20 s
    cfg_mlx = config({"BM_ENABLED": "1", "MODEL_BASE_URL": "http://127.0.0.1:8201/v1"})
    assert agent.bm_shares_local_mlx(cfg_mlx) is True
    th = agent.make_turn_handling(cfg_mlx)
    assert th["preemptive_generation"] == {"enabled": False, "preemptive_tts": False}

    client_mlx = CascadeBmClient.from_config("room-mlx", cfg_mlx, shares_local_mlx=True, inline_wait_explicit=False)
    assert client_mlx is not None and client_mlx.inline_wait_s == MLX_SHARED_INLINE_WAIT_S
    client_override = CascadeBmClient.from_config("room-mlx", cfg_mlx, shares_local_mlx=True, inline_wait_explicit=True)
    assert client_override is not None and client_override.inline_wait_s == 0.45


class _StubBmServer:
    def __init__(self, handler_fn):
        self.requests = []
        self.health_hits = 0
        parent = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    parent.health_hits += 1
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                import json

                payload = json.loads(raw.decode("utf-8"))
                parent.requests.append({"auth": self.headers.get("Authorization"), "payload": payload})
                code, resp = handler_fn(payload, len(parent.requests))
                body = json.dumps(resp).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v0/pre_steer"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def test_bm_client_speculative_dedupe_stale_plain_repair_veto_and_privacy(caplog):
    import time

    mode = {"behavior": "steer"}

    def handle(payload, idx):
        b = mode["behavior"]
        if b == "steer":
            return 200, {
                "move": "deepen_caller_thread",
                "steer": "Ask what kind of sourdough loaf they baked this morning.",
                "top_tone": "warm",
                "laughing_prob": 0.12,
                "friction_override": False,
                "ms": {"sensor": 40, "director": 110},
            }
        if b == "stale_plain_repair":
            return 200, {
                "move": "plain_repair",
                "steer": "Ask briefly what they meant without blaming audio.",
                "top_tone": "plain",
                "friction_override": False,
            }
        if b == "friction_plain_repair":
            return 200, {
                "move": "plain_repair",
                "steer": "Drop the joke and apologize briefly.",
                "top_tone": "annoyed",
                "friction_override": True,
            }
        if b == "slow":
            time.sleep(0.35)
            return 200, {"move": "deepen_caller_thread", "steer": "Too late."}
        return 503, {"detail": "unavailable"}

    stub = _StubBmServer(handle)
    secret_key = "test-bm-secret-never-log-me"
    try:
        async def run():
            client = CascadeBmClient(
                call_id="call-1",
                url=stub.url,
                api_key=secret_key,
                timeout_s=0.80,
                inline_wait_s=0.15,
            )
            try:
                # 1. Warmup hits /health
                assert await client.warmup() is True
                assert stub.health_hits == 1

                # 2. Speculative hit + single-flight dedupe
                ctx1 = llm.ChatContext([
                    llm.ChatMessage(role="user", content=["I baked sourdough bread this morning"]),
                ])
                t = client.speculate_from_ctx(ctx1)
                assert t is not None
                await t
                outcome, rec = await client.resolve_turn_steer(ctx1)
                assert outcome.move == "deepen_caller_thread"
                assert "sourdough" in (outcome.steer or "")
                assert rec["speculative_hit"] is True and rec["reuse_mode"] == "exact"
                assert len(stub.requests) == 1
                assert stub.requests[0]["auth"] == f"Bearer {secret_key}"

                with caplog.at_level(logging.INFO):
                    client.log_turn(rec)
                assert secret_key not in caplog.text

                # 3. Stale speculative plain_repair veto on expanded utterance (delta > 0)
                mode["behavior"] = "stale_plain_repair"
                ctx_partial = llm.ChatContext([
                    llm.ChatMessage(role="assistant", content=["Nice!"]),
                    llm.ChatMessage(role="user", content=["Wait I went to"]),
                ])
                ctx_full = llm.ChatContext([
                    llm.ChatMessage(role="assistant", content=["Nice!"]),
                    llm.ChatMessage(role="user", content=["Wait I went to the bakery"]),
                ])
                # In-flight speculative partial returning plain_repair -> dropped to NONE on ctx_full
                task_p = client.speculate_from_ctx(ctx_partial)
                assert task_p is not None
                out_veto, rec_veto = await client.resolve_turn_steer(ctx_full)
                assert out_veto.move == "NONE" and out_veto.steer is None
                assert out_veto.fallback_reason == "stale_spec_plain_repair_dropped"

                # 4. Genuine friction_override plain_repair is NOT dropped
                mode["behavior"] = "friction_plain_repair"
                ctx_f1 = llm.ChatContext([
                    llm.ChatMessage(role="assistant", content=["Haha really?"]),
                    llm.ChatMessage(role="assistant", content=["Second turn"]),
                    llm.ChatMessage(role="user", content=["Seriously stop doing"]),
                ])
                ctx_f2 = llm.ChatContext([
                    llm.ChatMessage(role="assistant", content=["Haha really?"]),
                    llm.ChatMessage(role="assistant", content=["Second turn"]),
                    llm.ChatMessage(role="user", content=["Seriously stop doing that"]),
                ])
                t_f = client.speculate_from_ctx(ctx_f1)
                assert t_f is not None
                await t_f
                out_f, _ = await client.resolve_turn_steer(ctx_f2)
                assert out_f.move == "plain_repair" and out_f.friction_override is True

                # 5. Inline wait timeout fails open cleanly
                mode["behavior"] = "slow"
                ctx_slow = llm.ChatContext([
                    llm.ChatMessage(role="assistant", content=["One"]),
                    llm.ChatMessage(role="assistant", content=["Two"]),
                    llm.ChatMessage(role="assistant", content=["Three"]),
                    llm.ChatMessage(role="user", content=["Tell me about your morning at work"]),
                ])
                out_slow, _ = await client.resolve_turn_steer(ctx_slow)
                assert out_slow.move == "NONE" and out_slow.steer is None
                assert out_slow.fallback_reason == "inline_wait_timeout"

                # 6. HTTP 503 fails open cleanly
                mode["behavior"] = "error"
                ctx_err = llm.ChatContext([
                    llm.ChatMessage(role="assistant", content=["One"]),
                    llm.ChatMessage(role="assistant", content=["Two"]),
                    llm.ChatMessage(role="assistant", content=["Three"]),
                    llm.ChatMessage(role="assistant", content=["Four"]),
                    llm.ChatMessage(role="user", content=["What plants do you have?"]),
                ])
                out_err, _ = await client.resolve_turn_steer(ctx_err)
                assert out_err.move == "NONE" and out_err.steer is None
                assert out_err.fallback_reason == "http_503"
            finally:
                await client.aclose()

        asyncio.run(run())
    finally:
        stub.close()


def test_call_llm_node_bm_size_note_deferral_kv_slot_and_goodbye_priority(monkeypatch):
    seen = []

    def fake_default_llm_node(self, chat_ctx, tools, model_settings):
        seen.append([(m.role, m.text_content) for m in chat_ctx.items])
        return "ok"

    monkeypatch.setattr(Agent.default, "llm_node", staticmethod(fake_default_llm_node))

    class _FakeBmClient:
        def __init__(self, outcome: PreSteerOutcome):
            self.outcome = outcome
            self.logged = []

        def speculate_from_ctx(self, chat_ctx, *, allow_supersede=False):
            return None

        async def resolve_turn_steer(self, chat_ctx):
            return self.outcome, {"move": self.outcome.move}

        def log_turn(self, rec):
            self.logged.append(rec)

    cfg = config({"BM_ENABLED": "1"})

    # 1. Active BM steer defers SIZE_NOTE and places steer right after last user message (users[-1] + 1)
    bm_steer = _FakeBmClient(PreSteerOutcome(move="deepen_caller_thread", steer="Ask what happened after the hike.", top_tone="warm"))
    budget = LaughBudget(min_turn_index=0)
    call1 = agent.Call("room-bm", "Persona", bm_client=bm_steer, laugh_budget=budget, cfg=cfg)
    ctx1 = llm.ChatContext([
        llm.ChatMessage(role="system", content=["Persona"]),
        llm.ChatMessage(role="user", content=["We went hiking up the ridge today."]),
    ])
    assert asyncio.run(call1.llm_node(ctx1, [], SimpleNamespace())) == "ok"
    assert len(ctx1.items) == 2  # original chat_ctx never mutated!
    assert len(seen[-1]) == 3
    assert seen[-1][1] == ("user", "We went hiking up the ridge today.")
    assert seen[-1][2][0] == "system" and "Ask what happened after the hike." in seen[-1][2][1]
    assert "This turn:" not in seen[-1][2][1]  # SIZE_NOTE deferred!

    # 2. BM NONE falls back cleanly to SIZE_NOTE in the exact same post-user slot
    bm_none = _FakeBmClient(PreSteerOutcome(move="NONE", steer=None, top_tone="frustrated", fallback_reason="move_none"))
    budget2 = LaughBudget(min_turn_index=0)
    call2 = agent.Call("room-bm", "Persona", bm_client=bm_none, laugh_budget=budget2, cfg=cfg)
    assert asyncio.run(call2.llm_node(ctx1, [], SimpleNamespace())) == "ok"
    want_size = size_note("We went hiking up the ridge today.", "room-bm-1")
    assert seen[-1][2] == ("system", want_size)
    assert budget2._turn_block_reason == "tone:frustrated"

    # 3. GOODBYE / GOODBYE_CONFIRM keeps strict priority over BM
    guard = FarewellGuard(started_at=0.0, clock=lambda: 30.0)
    call3 = agent.Call("room-bm", "Persona", bm_client=bm_steer, farewell_guard=guard, cfg=cfg)
    ctx_early_bye = llm.ChatContext([
        llm.ChatMessage(role="system", content=["Persona"]),
        llm.ChatMessage(role="user", content=["Bye bye."]),
    ])
    assert asyncio.run(call3.llm_node(ctx_early_bye, [], SimpleNamespace())) == "ok"
    assert seen[-1][2] == ("system", GOODBYE_CONFIRM)

    ctx_explicit_bye = llm.ChatContext([
        llm.ChatMessage(role="system", content=["Persona"]),
        llm.ChatMessage(role="user", content=["Okay, I gotta go now, talk to you later."]),
    ])
    assert asyncio.run(call3.llm_node(ctx_explicit_bye, [], SimpleNamespace())) == "ok"
    assert seen[-1][2] == ("system", GOODBYE)
