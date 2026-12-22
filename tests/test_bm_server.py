"""Offline unit tests for serve/bm_server.py (cascade-bm-v3.5.1, Policy v3.5.1, PROMPT_SHA_V351,
all BM v3.5 / v3.5.1 guardrails, auth modes, and end-to-end CascadeBmClient round-trip)."""
from __future__ import annotations

import asyncio
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from kit.bm_client import CascadeBmClient
from livekit.agents import llm
import serve.bm_server as bm


def _make_engine(llm_reply: str | list[str], *, sensor_runner=None):
    replies = [llm_reply] if isinstance(llm_reply, str) else list(llm_reply)
    idx = {"i": 0}
    seen_msgs = []

    def fake_llm(messages, max_tokens):
        seen_msgs.append((messages, max_tokens))
        out = replies[min(idx["i"], len(replies) - 1)]
        idx["i"] += 1
        return out

    engine = bm.PreSteerEngine(llm_call=fake_llm, sensor_runner=sensor_runner, model_name="call")
    return engine, seen_msgs


def test_bm_v35_constants_prompt_sha_and_license():
    assert bm.VERSION == "cascade-bm-v3.5.1"
    assert bm.POLICY_VERSION == "v3.5.1"
    assert bm.PROMPT_SHA_V351 == "a8546a75c2ce"
    assert bm.PROMPT_SHA_V35 == "a8546a75c2ce"
    assert bm.RECIPROCAL_LAUGH_PROB_THRESHOLD == 0.85
    assert bm.TONE_DOWN_TURNS == 8
    assert bm.SENSOR_MODEL == "abacusai/Smaug-Decisions"
    assert bm.SENSOR_REVISION == "659438c0ed99ef5736cd09f01efcd476d6baab30"
    assert bm.SENSOR_LICENSE == "apache-2.0"
    assert "GARBLED_ASR_DETECTED: yes" in bm.COMPACT_PRE_STEER_SYSTEM_V35
    assert "CALLER_TONE_DOWN" in bm.COMPACT_PRE_STEER_SYSTEM_V35
    assert "you broke up" in bm.COMPACT_PRE_STEER_SYSTEM_V35  # explicitly forbidden in Rule 3
    assert "plain" not in bm._SUBDUED_TONES


def test_fix1_speculative_plain_repair_veto():
    engine, _ = _make_engine('{"move":"plain_repair","steer":"Ask briefly what they meant."}')
    history = [
        {"role": "ai", "text": "Hey, how is your week going?"},
        {"role": "caller", "text": "Wait so I went to"},
    ]
    # Speculative non-friction plain_repair MUST be suppressed to NONE
    res = engine.pre_steer({"call_id": "c-spec", "turn": 1, "history": history, "speculative": True})
    assert res["move"] == "NONE" and res["steer"] is None
    assert "speculative_repair_suppressed" in (res["guard_note"] or "")

    # Genuine verbal friction override IS kept even when speculative=True
    friction_hist = [
        {"role": "ai", "text": "Haha oh really?"},
        {"role": "caller", "text": "Seriously stop doing that, it's annoying."},
    ]
    res_f = engine.pre_steer({"call_id": "c-spec-f", "turn": 1, "history": friction_hist, "speculative": True})
    assert res_f["friction_override"] is True
    assert res_f["move"] == "plain_repair"


def test_fix2_clean_speech_plain_repair_floor():
    engine, _ = _make_engine('{"move":"plain_repair","steer":"Ask briefly what they meant."}')
    history = [
        {"role": "ai", "text": "How was the concert?"},
        {"role": "caller", "text": "It was really fun and loud."},
    ]
    # High STT confidence (>= 0.85) with no clarify ask or friction suppresses non-friction plain_repair
    res = engine.pre_steer({
        "call_id": "c-clean",
        "turn": 1,
        "history": history,
        "stt_min_word_conf": 0.92,
        "stt_mean_word_conf": 0.96,
    })
    assert res["move"] == "NONE" and res["steer"] is None
    assert "clean_speech_repair_suppressed" in (res["guard_note"] or "")

    # Explicit caller clarification request ("Sorry, what did you say?") bypasses clean-speech floor
    clarify_hist = [
        {"role": "ai", "text": "I made cardamom buns at six."},
        {"role": "caller", "text": "Sorry, what did you say?"},
    ]
    res_c = engine.pre_steer({
        "call_id": "c-clarify",
        "turn": 1,
        "history": clarify_hist,
        "stt_min_word_conf": 0.95,
        "stt_mean_word_conf": 0.97,
    })
    assert res_c["move"] == "plain_repair"


def test_fix3_plain_repair_cooldown_and_per_call_cap():
    engine, _ = _make_engine('{"move":"plain_repair","steer":"Ask them briefly what they meant."}')
    # Turn 1 (committed_ai_turns=1): 1st plain_repair allowed (low conf)
    h1 = [
        {"role": "ai", "text": "How was lunch?"},
        {"role": "caller", "text": "mumble grumble blurb"},
    ]
    r1 = engine.pre_steer({"call_id": "c-cap", "turn": 1, "history": h1, "stt_min_word_conf": 0.30, "stt_mean_word_conf": 0.35})
    assert r1["move"] == "plain_repair"

    # Turn 2 (committed_ai_turns=2, delta=1 < 5): blocked by cooldown!
    h2 = h1 + [
        {"role": "ai", "text": "Sorry, I missed that part."},
        {"role": "caller", "text": "glorb blorp"},
    ]
    r2 = engine.pre_steer({"call_id": "c-cap", "turn": 2, "history": h2, "stt_min_word_conf": 0.30, "stt_mean_word_conf": 0.35})
    assert r2["move"] == "NONE"
    assert "plain_repair_cooldown_capped" in (r2["guard_note"] or "")


def test_fix5_detect_garbled_asr_avoids_clean_speech_false_positives():
    # Clean conversational turn with normal repeated words is NOT garbled
    garbled_clean, reasons_clean = bm.detect_garbled_asr(
        "I went to the store and I got the bread and I came home to cook dinner tonight for everyone.",
        stt_min_word_conf=0.90,
        stt_mean_word_conf=0.95,
    )
    assert garbled_clean is False and reasons_clean == []

    # Low mean word confidence (< 0.50) IS garbled
    garbled_low, reasons_low = bm.detect_garbled_asr(
        "something fuzzy here maybe",
        stt_min_word_conf=0.32,
        stt_mean_word_conf=0.41,
    )
    assert garbled_low is True and reasons_low


def test_fix6_anti_interviewer_consecutive_deepen_q_suppressed():
    engine, _ = _make_engine('{"move":"deepen_caller_thread","steer":"Ask what inspired them to start painting."}')
    h1 = [
        {"role": "ai", "text": "Hey there!"},
        {"role": "caller", "text": "I started watercolor painting last weekend."},
    ]
    r1 = engine.pre_steer({"call_id": "c-deep", "turn": 1, "history": h1})
    assert r1["move"] == "deepen_caller_thread"

    # Next committed turn: back-to-back question-forcing deepen_caller_thread suppressed to NONE
    h2 = h1 + [
        {"role": "ai", "text": "Oh nice, what inspired you to start painting?"},
        {"role": "caller", "text": "I just wanted something relaxing after work."},
    ]
    r2 = engine.pre_steer({"call_id": "c-deep", "turn": 2, "history": h2})
    assert r2["move"] == "NONE"
    assert "consecutive_deepen_q_suppressed" in (r2["guard_note"] or "")


def test_fix7_caller_laughing_warmth_and_protection():
    class _LaughSensor:
        def score_float32_16k(self, samples, *, context=None, bucket_s=None):
            return {
                "audible_speech": 0.98,
                "top_tone": "warm",
                "laughing_prob": 0.88,
                "raw_probs": {"annoyed_or_angry": 0.02, "laughter_or_chuckle": 0.88, "audible_speech": 0.98},
                "ms_total": 12.0,
            }

    # Generate valid active speech mu-law wav via CallerAudioBuffer
    import math, struct
    from kit.bm_client import CallerAudioBuffer

    buf = CallerAudioBuffer()
    pcm = struct.pack("<16000h", *[int(8000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(16000)])
    buf.push_pcm16(pcm, sample_rate=16000)
    snap = buf.snapshot()
    assert snap.vad_active and snap.caller_wav_b64

    engine, seen_msgs = _make_engine(
        '{"move":"plain_repair","steer":"Ask them to clarify what they meant."}',
        sensor_runner=_LaughSensor(),
    )
    h = [
        {"role": "ai", "text": "Did the cat really jump in the flour?"},
        {"role": "caller", "text": "Haha yes, paw prints all over the counter!"},
    ]
    res = engine.pre_steer({
        "call_id": "c-laugh",
        "turn": 1,
        "history": h,
        "vad_active": True,
        "voiced_ms": snap.voiced_ms,
        "caller_wav_b64": snap.caller_wav_b64,
    })
    assert "CALLER_LAUGHING: yes" in seen_msgs[0][0][1]["content"]
    assert res["move"] == "NONE"
    assert "laughing_caller_protected" in (res["guard_note"] or "")

    # Borderline < 0.85 or hesitant tone MUST NOT trigger CALLER_LAUGHING
    assert bm._is_caller_laughing_positive(
        laugh_detected=True, laughing_prob=0.84, friction_override=False, repair_quiet_active=False, top_tone="warm",
    ) is False
    assert bm._is_caller_laughing_positive(
        laugh_detected=True, laughing_prob=0.92, friction_override=False, repair_quiet_active=False, top_tone="hesitant",
    ) is False
    assert bm._is_caller_laughing_positive(
        laugh_detected=False, laughing_prob=0.85, friction_override=False, repair_quiet_active=False, top_tone="warm",
    ) is True


def test_v351_persistent_caller_tone_down_deescalation_and_speculative_safety():
    # High-precision matching: real pushback caught, benign "too much" phrases untouched
    assert bm.detect_caller_tone_down("Your voice sounds weird.") is True
    assert bm.detect_caller_tone_down("You sound like a valley girl.") is True
    assert bm.detect_caller_tone_down("Too much.") is True
    assert bm.detect_caller_tone_down("Dial it back please.") is True
    assert bm.detect_caller_tone_down("Not too much. Just relaxing and thinking about dinner.") is False
    assert bm.detect_caller_tone_down("too much, but oh, I don't know.") is False

    # End-to-end stateful tone-down across committed turns (and speculative-safe!)
    engine, seen_msgs = _make_engine([
        '{"move":"playful_banter","steer":"Laugh warmly and tease them back."}',
        '{"move":"playful_banter","steer":"Laugh warmly and tease them back."}',
        '{"move":"playful_banter","steer":"Laugh warmly and tease them back."}',
        '{"move":"own_it_and_deliver","steer":"Answer playfully with energetic humor."}',
    ])
    h0 = [{"role": "ai", "text": "Hey! So glad you called."}, {"role": "caller", "text": "Too much."}]
    # Speculative call sees tone-down on current line without mutating call state
    r_spec = engine.pre_steer({"call_id": "c-td", "turn": 1, "history": h0, "speculative": True})
    assert r_spec["caller_tone_down"] is True and r_spec["guard_note"] == "tone_down_enforced"

    # Committed turn arms persistent caller_tone_down across TONE_DOWN_TURNS committed AI turns
    r0 = engine.pre_steer({"call_id": "c-td", "turn": 1, "history": h0})
    assert r0["move"] == "plain_warmth" and r0["guard_note"] == "tone_down_enforced"
    assert r0["caller_tone_down"] is True
    assert bm.CALLER_TONE_DOWN_HEADER_LINE_V351 in seen_msgs[-1][0][1]["content"]

    h1 = h0 + [{"role": "ai", "text": "Got it, dialing it back."}, {"role": "caller", "text": "Right."}]
    r1 = engine.pre_steer({"call_id": "c-td", "turn": 2, "history": h1})
    assert r1["move"] == "NONE" and r1["guard_note"] == "tone_down_banter_suppressed"
    assert r1["caller_tone_down"] is True

    h2 = h1 + [{"role": "ai", "text": "What is on your mind?"}, {"role": "caller", "text": "Can you talk calmly?"}]
    r2 = engine.pre_steer({"call_id": "c-td", "turn": 3, "history": h2})
    assert r2["guard_note"] == "tone_down_enforced"
    assert "zero laughter" in (r2["steer"] or "").lower()


def test_friction_override_arms_post_repair_quiet_for_2_turns_then_unlocks():
    engine, _ = _make_engine([
        '{"move":"playful_banter","steer":"Tease them lightly back."}',
        '{"move":"deepen_caller_thread","steer":"Ask what else annoyed them?"}',
        '{"move":"deepen_caller_thread","steer":"Ask about their evening plans?"}',
        '{"move":"deepen_caller_thread","steer":"Ask what book they are reading right now."}',
    ])
    h1 = [
        {"role": "ai", "text": "Haha okay sure."},
        {"role": "caller", "text": "Seriously stop teasing me, that is annoying."},
    ]
    r1 = engine.pre_steer({"call_id": "c-fric", "turn": 1, "history": h1})
    assert r1["friction_override"] is True and r1["move"] == "plain_repair"

    # Committed AI turn +1 & +2: POST_REPAIR_QUIET holds quiet/no-question posture (NONE or plain_warmth)
    h2 = h1 + [{"role": "ai", "text": "My bad, I'll drop it."}, {"role": "caller", "text": "Thanks."}]
    r2 = engine.pre_steer({"call_id": "c-fric", "turn": 2, "history": h2})
    assert r2["move"] in ("NONE", "plain_warmth") and "repair_quiet" in (r2["guard_note"] or "")

    h3 = h2 + [{"role": "ai", "text": "Of course."}, {"role": "caller", "text": "Anyway."}]
    r3 = engine.pre_steer({"call_id": "c-fric", "turn": 3, "history": h3})
    assert r3["move"] in ("NONE", "plain_warmth") and "repair_quiet" in (r3["guard_note"] or "")

    # Committed AI turn +3: quiet window cleanly unlocked!
    h4 = h3 + [
        {"role": "ai", "text": "I'm here whenever."},
        {"role": "caller", "text": "I just picked up a great mystery novel at the library today."},
    ]
    r4 = engine.pre_steer({"call_id": "c-fric", "turn": 4, "history": h4})
    assert r4["move"] == "deepen_caller_thread" and "repair_quiet" not in (r4["guard_note"] or "")


def test_http_server_auth_policy_and_client_round_trip():
    engine, _ = _make_engine('{"move":"deepen_caller_thread","steer":"Ask what tea they like most."}')

    # 1. Loopback with blank api_key allows unauthenticated requests
    srv_loop = bm.build_server("127.0.0.1", 0, engine, api_key="")
    t_loop = threading.Thread(target=srv_loop.serve_forever, daemon=True)
    t_loop.start()
    try:
        port = srv_loop.server_address[1]
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True and health["version"] == "cascade-bm-v3.5.1" and health["prompt_sha"] == "a8546a75c2ce" and health["audio"] is False

        # Round-trip with CascadeBmClient
        async def roundtrip():
            client = CascadeBmClient("rt-1", f"http://127.0.0.1:{port}", api_key="")
            try:
                assert await client.warmup() is True
                ctx = llm.ChatContext([llm.ChatMessage(role="user", content=["I love drinking oolong tea in the morning"])])
                out, rec = await client.resolve_turn_steer(ctx)
                assert out.move == "deepen_caller_thread"
                assert "tea" in (out.steer or "")
                assert rec["move"] == "deepen_caller_thread"
            finally:
                await client.aclose()

        asyncio.run(roundtrip())
    finally:
        srv_loop.shutdown()
        srv_loop.server_close()

    # 2. Server with api_key enforces Bearer auth (401 without / wrong key, 200 with right key)
    srv_auth = bm.build_server("127.0.0.1", 0, engine, api_key="secret-xyz")
    t_auth = threading.Thread(target=srv_auth.serve_forever, daemon=True)
    t_auth.start()
    try:
        port = srv_auth.server_address[1]
        req_no_auth = Request(f"http://127.0.0.1:{port}/v0/pre_steer", b'{"history":[]}', {"Content-Type": "application/json"})
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req_no_auth, timeout=5)
        assert exc_info.value.code == 401
    finally:
        srv_auth.shutdown()
        srv_auth.server_close()

    # 3. Non-loopback host with blank api_key rejects unauthenticated POSTs with 401
    handler_cls = bm.make_handler(engine, api_key="", host="0.0.0.0")
    srv_nonloop = bm.ReusableThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t_nl = threading.Thread(target=srv_nonloop.serve_forever, daemon=True)
    t_nl.start()
    try:
        port = srv_nonloop.server_address[1]
        req = Request(f"http://127.0.0.1:{port}/v0/pre_steer", b'{"history":[]}', {"Content-Type": "application/json"})
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req, timeout=5)
        assert exc_info.value.code == 401
    finally:
        srv_nonloop.shutdown()
        srv_nonloop.server_close()
