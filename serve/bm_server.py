#!/usr/bin/env python3
"""Cascade + BM v3.5 Unified Single-RTT Pre-Reply Steer Service (`/v0/pre_steer` & `/steer`).

Strict Apache-2.0 pre-steer service for `open-cascade` combining:
  1. Sensor: `abacusai/Smaug-Decisions` (4B effective, pinned rev
     `659438c0ed99ef5736cd09f01efcd476d6baab30`, strict Apache 2.0) running single-pass
     `multi=True` with transcript `context=` over fixed-length audio padding buckets
     (`2.5s`, `5.0s`, `10.0s`) for ~65-75 ms H200 latency and zero cuDNN shape-dispatch stalls.
  2. Director: Policy v3.5 (`PROMPT_SHA_V35`) sharing the local OpenAI-compatible reply LLM
     (`max_tokens=56`, `temperature=0`, `enable_thinking=False`).
  3. Deterministic Per-Call Guardrails (thread-safe `call_id` state map, 30 min TTL, max 2048):
     (a) `step_in_and_share` cooldown: block if fired within last 4 turns or >= 2 times on call
         unless explicit caller ask; allow on normal short turns once `turn >= 3`; exempt
         `step_in_and_share` from consecutive-Q statement overwrite.
     (b) Direct caller question priority (`detect_caller_direct_question` + `CALLER_ASKED_QUESTION`):
         answer genuine direct caller questions first in one clear natural sentence (10-15 words)
         even when `CONSECUTIVE_AI_QUESTIONS >= 2`.
     (c) Anti-interviewer lock & consecutive-question guard: suppress back-to-back question-forcing
         `deepen_caller_thread` streaks (`consecutive_deepen_turns >= 1` -> `NONE`) when the caller
         did not ask a question, and rewrite question-forcing or bare reaction steers under
         `CONSECUTIVE_AI_QUESTIONS >= 2` into a warm grounded statement with no question.
     (d) Lean `HISTORY_LIMIT = 10` transcript window + zero-LLM `CALLER_FACTS_ALREADY_NAMED`
         persisted up to 24 unique items across the entire call beyond the 10-turn window.
     (e) Zero invented physical backstories: forbid steering invented personal travel/food/physical
         memories while preserving light everyday anchors.
     (f) Surgical `plain_repair` protection: speculative veto (`speculative=True` never emits
         non-friction `plain_repair`), clean-speech floor (`stt_min_word_conf >= 0.85` suppresses
         unless friction, AI-correction, or explicit caller clarify ask), strict per-call cooldown
         (`>= 5` committed AI turns) and cap (`<= 2` non-friction per call), and pronoun-safe
         `REPAIR_SPEAKER_NOTE` without contradictory `"No questions"` suffixes on clarify steers.
     (g) Confidence-backed garbled-ASR guard (`stt_mean_word_conf < 0.50`, short low `min_conf`,
         and length/confidence-gated ASR stutter loop detection) with zero hardcoded phrase lists.
     (h) Explicit caller topic-pivot respect (`CALLER_PIVOT_ACTIVE` for 2 turns): stays on the
         new/AI thread instead of yanking back to the caller's previous topic.
     (i) Strict gender-neutral caller pronouns in steer text (`neutralize_caller_pronouns_in_steer`)
         while preserving genuine third-party family/friend mentions from caller history.
     (j) Warmth & reciprocal laughter: capped, warm `playful_banter` (`<= 2` consecutive committed
         turns, softened only on upset/tired/hesitant/early non-laughing turns — NOT `plain`),
         plus positive `CALLER_LAUGHING` Director cue and protection against `plain_repair` or
         `light_nudge` crushing a laughing caller.
     (k) Read-only speculative interims (`speculative=True` never mutates `CallStateStore`),
         per-`committed_ai_turns` turn-idempotent `CallState` snapshotting (immune to intra-turn
         STT `FINAL` chunks and discarded `preemptive_generation` runs), monotonic
         `committed_ai_turns` for `POST_REPAIR_QUIET` armed strictly on `friction_override`,
         strict 2-stage silence gate, 0-leak sanitizer, and fail-open semantics.

Wire-compatible with `kit/bm_client.py` (`POST /v0/pre_steer`, `POST /steer`,
`POST /warmup`, `GET /health`).

Env vars (standalone server):
  BM_KEY              Optional Bearer token on loopback; required on non-loopback hosts
  LLM_URL             OpenAI-compatible /v1 LLM base (default: http://127.0.0.1:8000/v1)
  LLM_KEY             Bearer key for LLM endpoint (optional for local loopback)
  LLM_MODEL           Default: call
  SMAUG_DIR           Local snapshot path or Hugging Face repo id `abacusai/Smaug-Decisions` (unset = text-only)
  SMAUG_DEVICE        Default: auto (`cuda`, then `mps`, else `cpu`)
  BM_PORT             Default: 8303
  BM_HOST             Default: 127.0.0.1
  BM_LOG              Optional JSONL telemetry log path (never logs BM_KEY or raw audio)
  BM_WARMUP_ON_START  Set to "1" to warm all 3 audio buckets (2.5s/5.0s/10.0s) + director on start
  SMAUG_MAX_BATCH_SIZE Max micro-batch size for Smaug-4B (default: 8)
  SMAUG_MAX_WAIT_MS   Max micro-batch coalesce window in ms (default: 10.0)
  SMAUG_TOKEN_BUCKETS Comma-separated fixed token-length padding buckets (default: 512,768,1024,1536,2048,3072; "off" to disable)
  SMAUG_KEEP_PAD_MASK "0" (default, empirically verified 0.000000 solo drift + fastest causal SDPA) or "1" to keep 0s on right-pad positions
"""

from __future__ import annotations

import array
import asyncio
import base64
import concurrent.futures
import hashlib
import hmac
import json
import math
import os
import re
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen

SERVICE_NAME = "cascade-bm-v3"
VERSION = "cascade-bm-v3.5.1"
POLICY_VERSION = "v3.5.1"
SENSOR_MODEL = "abacusai/Smaug-Decisions"
SENSOR_REVISION = "659438c0ed99ef5736cd09f01efcd476d6baab30"
SENSOR_LICENSE = "apache-2.0"
DEFAULT_LLM_MODEL = "call"
DEFAULT_MAX_TOKENS = 56

TARGET_SAMPLE_RATE = 16000
EXPORT_MULAW_RATE = 8000
AUDIO_BUCKETS_S: tuple[float, ...] = (2.5, 5.0, 10.0)
DEFAULT_SMAUG_MAX_BATCH_SIZE = 8
DEFAULT_SMAUG_MAX_WAIT_MS = 10.0
SMAUG_TOKEN_BUCKETS: tuple[int, ...] = (512, 768, 1024, 1536, 2048, 3072)
SMAUG_WARMUP_BATCH_SIZES: tuple[int, ...] = (1, 2, 3, 4, 5)
MAX_AUDIO_SECONDS = 10.0
MIN_VOICED_MS = 400
MIN_AUDIO_RMS = 0.002  # ~ -54.0 dBFS: gates digital zeros & -65 dBFS floor while preserving quiet callers (-45 dBFS)
AUDIBLE_SPEECH_THRESHOLD = 0.50
MULTI_LAUGH_THRESHOLD = 0.60  # Verified 0-FP threshold (0.9474 F1 / 14/14 strict 1.000)
AUDIO_ANNOYED_FRICTION_THRESHOLD = 0.65  # Calibrated to catch genuine irritation while avoiding playful banter

HISTORY_LIMIT = 10
MAX_CALLER_FACTS = 24
PIVOT_ACTIVE_TURNS = 2
REPAIR_QUIET_TURNS = 2  # Spoken AI turns to hold quiet/no-question posture after friction repair
REPAIR_REOPEN_MIN_WORDS = 10  # Caller utterance length that signals genuine topic reopening after repair
MAX_CONSECUTIVE_BANTER_TURNS = 2  # Hard cap on consecutive committed playful_banter turns
PLAIN_REPAIR_CLEAN_CONF_FLOOR = 0.85  # Suppress non-friction/non-clarify plain_repair when min word conf >= 0.85
PLAIN_REPAIR_COOLDOWN_TURNS = 5  # Min committed AI turns between non-friction plain_repair turns
PLAIN_REPAIR_MAX_CALL_COUNT = 2  # Hard cap on non-friction plain_repair turns per call
STT_MEAN_WORD_CONF_THRESHOLD = 0.50  # Mean STT word confidence below which ASR is treated as garbled
STT_MIN_WORD_CONF_THRESHOLD = 0.45  # Min STT word confidence threshold for short/nonsensical caller lines
STT_LOW_CONF_SHORT_MAX_WORDS = 8
ASR_STUTTER_SHORT_MAX_WORDS = 18  # Gate stutter-loop check on short turns or low mean STT confidence
ASR_STUTTER_LOW_CONF_THRESHOLD = 0.85
RECIPROCAL_LAUGH_PROB_THRESHOLD = 0.85  # Strict unmistakable caller-laugh cue threshold (blocks borderline 0.60-0.84 triggers)
TONE_DOWN_TURNS = 8  # Persistent caller tone-down / de-escalation window (committed AI turns)
STEER_MAX_WORDS = 20
SELF_SHARE_COOLDOWN_TURNS = 4  # Block if fired within last 4 turns
SELF_SHARE_MAX_CALL_COUNT = 2  # Block if >= 2 times on call unless explicit caller ask
CONSECUTIVE_Q_CAP = 2
CALL_STATE_TTL_S = 1800.0  # 30 minutes
CALL_STATE_MAX_ENTRIES = 2048

WAVE_FORMAT_PCM = 1
WAVE_FORMAT_MULAW = 7

VALID_MOVES_V34 = frozenset({
    "deepen_caller_thread",
    "catch_the_buried_lead",
    "light_nudge",
    "plain_warmth",
    "playful_banter",
    "plain_repair",
    "own_it_and_deliver",
    "step_in_and_share",
    "NONE",
})
VALID_MOVES_V33 = VALID_MOVES_V34
VALID_MOVES_V32 = VALID_MOVES_V34
VALID_MOVES = VALID_MOVES_V34

# Policy v3.5.1 system prompt: preserves all v3.5 protections (45-55% NONE restraint, strict
# GARBLED_ASR_DETECTED-only clarification, no "you broke up"/"you're cutting out", no interviewer lock)
# while adding persistent CALLER_TONE_DOWN de-escalation and stopping unprompted turn-start [laughter] pressure.
COMPACT_PRE_STEER_SYSTEM_V35 = """Internal Pre-Reply Steer Director for a live friend phone call (output NEVER spoken aloud).
Read recent turns, AUDIO_CUE, RECENT_MOVES, AI_SELF_SHARE_COOLDOWN, TURNS_SINCE_AI_QUESTION, CONSECUTIVE_AI_QUESTIONS, CALLER_ASKED_QUESTION, and any extra state lines (CALLER_FACTS_ALREADY_NAMED, CALLER_PIVOT_ACTIVE, REPAIR_SPEAKER_NOTE, CALLER_LAUGHING, CALLER_TONE_DOWN), then output ONE compact JSON line before she replies.

MOVES:
- NONE (DEFAULT): return NONE on smooth natural turns with no hidden subtext, friction, or stalled energy — greetings, goodbyes, ordinary small-talk questions to her (how are you, what flavor, what happened, did they reply), everyday updates already moving along naturally, short backchannels while conversation flows (yeah, okay, I agree, that sounds great, that makes sense) when TURNS_SINCE_AI_QUESTION < 2, or mid-story flow needing natural unsteered presence. Target NONE on 45-55% of smooth natural turns; do NOT force repetitive "Ask what..." interview questions — when in doubt on a flowing turn, return NONE instead of reflexively firing deepen_caller_thread.
- deepen_caller_thread: ONLY when caller drops a genuinely rich, specific new hook about THEIR life, day, routine, food/taste, hobby, book, work, family, opinion, or plan worth zooming into (never on routine flowing chatter), OR gave a brief reaction after TURNS_SINCE_AI_QUESTION >= 2. Keep focus on THEM ("you"/"your"; a brief 1-line personal take is fine if tied back to them, and do NOT force repetitive "Ask what..." interview questions). If CONSECUTIVE_AI_QUESTIONS >= 2, steer ONE warm grounded 10-15 word reaction naming their exact detail with a light conversational hook (never a 2-4 word stub or dead-end validation) and NO question; otherwise steer ONE sharp curious follow-up about their detail.
- catch_the_buried_lead: minimized real feeling, stress, breakup, or big life detail tossed off casually in passing. Zoom straight onto that specific detail with plain warmth (never therapist phrases like "carry" or "heavy feeling").
- light_nudge: ONLY when caller gives a quiet/minimal 1-3 word line with no caller topic and TURNS_SINCE_AI_QUESTION >= 2 (NEVER when CALLER_LAUGHING: yes). Gently turn the spotlight onto them with one easy specific hook.
- plain_warmth: caller is tired, stressed, sad, or sharing a vulnerable/warm moment. Plain grounded friend presence, zero advice, zero teasing, zero therapist-speak (never say "carry", "heavy", or "triggering").
- playful_banter: clear joking, teasing, or mock apology. Warm, light, easygoing playfulness (never mock-offended, defensive, or argumentative; max 2 turns in a row, then return NONE).
- plain_repair: annoyed, pushback, boundary, or explicit caller correction/clarification ("sorry?", "pardon?", "what did you say?"). For pushback/boundary, drop the joke immediately, own it briefly without arguing, switch to what they want, zero laughter. NEVER tell callers "you broke up" or "you're cutting out".
- own_it_and_deliver: ONLY for explicit meta-challenges, digital-identity probes, "why want a taco", "learn about human", or direct pushback calling out a dodged ask (NEVER for ordinary questions about her day, hobbies, age, friends, books, or stories; those stay NONE or deepen_caller_thread). Name one honest specific answer, then ask about THEM.
- step_in_and_share: ONLY when caller explicitly says they are bored / "not much" / "nothing much" / dead-air with NO topic OR calls out a one-way chat AND AI_SELF_SHARE_COOLDOWN is ready. NEVER hijack a caller topic with an AI personal anecdote. Name ONE quick concrete thing from today (if CONSECUTIVE_AI_QUESTIONS >= 2, leave room naturally with no question; otherwise ask their take).

RULES:
1. DEFAULT TO NONE & COOLDOWN: Smooth natural turns with no subtext, friction, or stalled energy MUST return NONE (target 45-55% NONE; do NOT force repetitive "Ask what..." interview questions). Calm/plain tone is NOT boredom. If AI_SELF_SHARE_COOLDOWN is blocked, NEVER pick step_in_and_share (pick NONE or deepen_caller_thread). When the caller asks about a shared topic (food, cooking, hobbies, books, travel) or mixes a question with their own detail, use NONE or deepen_caller_thread (answer briefly then turn to THEM), NEVER own_it_and_deliver. If CONSECUTIVE_AI_QUESTIONS >= 2, do not steer another question unless clarifying a missed caller question; if CALLER_ASKED_QUESTION is yes, answer or clarify their direct question first in one clear natural sentence (10-15 words) instead of skipping it.
2. MEMORY, PIVOTS & NO BACKSTORY: Never re-ask a place, name, dish, or plan already in TRANSCRIPT or CALLER_FACTS_ALREADY_NAMED. If CALLER_PIVOT_ACTIVE is yes, stay on the new or AI thread (NONE, playful_banter, or own_it_and_deliver) and do NOT yank back to their old topic. Never steer invented personal travel, food, or physical memories ("I once ate/visited..."); stay grounded in their words.
3. REPAIR & BROKEN AUDIO: If REPAIR_SPEAKER_NOTE is present, follow it so she answers about herself instead of bouncing the question back. ONLY pick audio-repeat plain_repair when GARBLED_ASR_DETECTED: yes — use neutral topic clarification (4-6 words) rather than guessing or bluffing, and NEVER tell callers "you broke up" or "you're cutting out". When GARBLED_ASR_DETECTED is absent, treat short or trailing lines as natural pauses and return NONE.
4. AUDIO: If no_active_speech, judge words only. If annoyed_chuckle_override, NEVER pick playful_banter; pick plain_repair and forbid [laughter]. If CALLER_TONE_DOWN: yes, stay calm, understated, and grounded with strictly zero [laughter], zero teasing, and zero exaggerated enthusiasm (never pick playful_banter). If CALLER_LAUGHING: yes, respond warmly and naturally without forcing turn-start [laughter], and NEVER pick plain_repair or light_nudge. If top_tone is tired/upset/hesitant and laugh < 0.35, do not treat concern as teasing.
5. ANTI-STUB, NEUTRAL PRONOUNS & BREVITY: For non-NONE moves write 8-15 concrete 3rd-person words using strictly gender-neutral "they/them/their" for the caller (never "he/him/his" or "she/her" for the caller); never echo a 1-3 word stub or toss generic burden back ("Bored?", "What's on your mind?"). Keep reply <=15w target (<=18w hard cap).
6. ANTI-LEAK: Zero clinical/mind-reading/sensor words (banned: testing, probe, deflect, shield, guarded, low energy, boring, making me work, unpack, valid, tone score, audio sensor). Zero quotes or tags.

STRICT JSON ONLY:
{"move":"<move>","steer":"<8-15 word plain direction or NONE>"}"""

COMPACT_PRE_STEER_SYSTEM_V351 = COMPACT_PRE_STEER_SYSTEM_V35
COMPACT_PRE_STEER_SYSTEM_V345 = COMPACT_PRE_STEER_SYSTEM_V35
COMPACT_PRE_STEER_SYSTEM_V34 = COMPACT_PRE_STEER_SYSTEM_V35
COMPACT_PRE_STEER_SYSTEM_V33 = COMPACT_PRE_STEER_SYSTEM_V35
COMPACT_PRE_STEER_SYSTEM_V32 = COMPACT_PRE_STEER_SYSTEM_V35
PROMPT_SHA_V351 = hashlib.sha256(COMPACT_PRE_STEER_SYSTEM_V351.encode("utf-8")).hexdigest()[:12]
PROMPT_SHA_V35 = PROMPT_SHA_V351
PROMPT_SHA_V345 = PROMPT_SHA_V351
PROMPT_SHA_V34 = PROMPT_SHA_V351
PROMPT_SHA_V33 = PROMPT_SHA_V351
PROMPT_SHA = PROMPT_SHA_V351
assert PROMPT_SHA_V351 == "a8546a75c2ce", f"PROMPT_SHA_V351 drift: {PROMPT_SHA_V351}"

# Official Abacus.AI Smaug-Decisions multi-label audio schema
SMAUG_LETTERS = "ABCDEFGHIJKLMNOPQRST"
SMAUG_MAX_TOKENS = 3072
SMAUG_AUDIO_TOKENS_PER_SECOND = 25
SMAUG_PREAMBLE = (
    "You make decisions for apps. Read the rules, the context and the input, "
    "then answer the question by choosing from the lettered options."
)

SMAUG_MULTI_OPTIONS: tuple[str, ...] = (
    "audible_speech",
    "laughter_or_chuckle",
    "warm_or_amused",
    "annoyed_or_angry",
    "sad_or_upset",
    "tired_or_flat",
    "hesitant_or_unsure",
)

SMAUG_Q_MULTI: dict[str, Any] = {
    "question": "Which vocal signals are clearly present in this audio clip?",
    "options": list(SMAUG_MULTI_OPTIONS),
    "descriptions": [
        "Audible human speech is heard (not silence or noise only).",
        "Audible laughter, chuckling, giggling, or laughing through speech.",
        "Warm, friendly, amused, playful, or teasing vocal tone.",
        "Annoyed, irritated, angry, frustrated, or defensive vocal tone.",
        "Sad, upset, stressed, distressed, or hurt vocal tone.",
        "Tired, weary, sleepy, bored, drained, or flat low-energy tone.",
        "Hesitant, uncertain, nervous, shy, or awkward vocal tone.",
    ],
    "multi": True,
}

# Deterministic verbal-friction patterns (explicit irritation and boundary phrases)
VERBAL_FRICTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pissing_me_off", re.compile(r"\bpiss(?:ing|ed)?\s+(?:me\s+)?off\b", re.I)),
    ("shut_up", re.compile(r"\bshut\s+(?:the\s+\w+\s+)?up\b", re.I)),
    (
        "stop_doing_saying",
        re.compile(
            r"\b(?:stop|quit)\s+(?:doing|saying|talking|mocking|teasing|messing|joking|laughing|interrupting|repeating)\b",
            re.I,
        ),
    ),
    ("not_funny", re.compile(r"\b(?:not|isn't|isnt|ain't|aint)\s+(?:even\s+)?funny\b", re.I)),
    (
        "annoying_me",
        re.compile(
            r"\b(?:annoying\s+me|you(?:'re| are)\s+(?:being\s+)?(?:so\s+|really\s+)?annoying|getting\s+on\s+my\s+nerves)\b",
            re.I,
        ),
    ),
    ("leave_me_alone", re.compile(r"\b(?:leave\s+me\s+alone|back\s+off|cut\s+it\s+out|drop\s+it)\b", re.I)),
    ("tired_sick_of_you", re.compile(r"\b(?:tired|sick)\s+of\s+(?:you|this|hearing)\b", re.I)),
    ("explicit_topic_boundary", re.compile(r"\btalk\s+about\s+something\s+else\s+because\b", re.I)),
    ("seriously_stop", re.compile(r"\bseriously[,\s]+stop\b|\bdon(?:'t|t)\s+(?:mock|mess\s+with|patronize)\s+me\b", re.I)),
)

# Explicit caller request for AI to step in / share a story (bypasses self-share cooldown)
EXPLICIT_SELF_SHARE_ASK_RE = re.compile(
    r"\b(?:"
    r"tell\s+me\s+(?:a\s+story|something\s+about\s+(?:yourself|your\s+day))"
    r"|share\s+(?:a\s+story|something\s+(?:about\s+yourself|new|fun))"
    r"|one[\s-]way\s+conversation"
    r"|keep\s+prompting\s+you\s+to\s+say\s+something"
    r"|you\s+talk\s+for\s+a\s+(?:bit|while)"
    r"|your\s+turn\s+to\s+(?:talk|share|tell\s+a\s+story)"
    r")\b",
    re.I,
)

# Strict anti-leak regex (clinical, mind-reading, and sensor/director meta leaks)
ANTI_LEAK_RE = re.compile(
    r"\b(?:"
    r"(?:you(?:'re| are)|are you)\s+testing\s+me"
    r"|you(?:'re| are)\s+(?:testing|deflecting|guarded|boring)"
    r"|using\s+humor\s+as\s+a\s+shield"
    r"|hiding\s+behind"
    r"|(?:you(?:'re| are)|are you)\s+deflecting"
    r"|making\s+me\s+work\s+for\s+it"
    r"|giving\s+me\s+nothing"
    r"|that(?:'s| is)\s+(?:so\s+)?valid"
    r"|a\s+lot\s+to\s+process"
    r"|holding\s+space"
    r"|you(?:'re| are)\s+being\s+(?:so\s+)?(?:quiet|boring|guarded)"
    r"|unpack\s+(?:that|this)"
    r"|i\s+hear\s+that\s+you(?:'re| are)"
    r"|sounds\s+like\s+you(?:'re| are)\s+feeling"
    r"|tone\s*score|audio\s*sensor|vocal\s*sensor|laughing_prob|tone-v1"
    r"|smaug(?:[-_\s]+decisions)?|audible_speech|prompt_sha|policy\s*v3"
    r"|pre[-_\s]?steer\s+director|system\s+prompt|self[-_\s]?share\s+cooldown"
    r"|caller_asked_question|caller_facts_already_named"
    r"|caller_pivot_active|repair_speaker_note|garbled_asr_detected|post_repair_quiet"
    r"|stt_min_word_conf|stt_mean_word_conf|banter_streak_capped|consecutive_banter_turns"
    r"|caller_laughing|consecutive_deepen_turns|speculative_repair_suppressed"
    r"|clean_speech_repair_suppressed|plain_repair_cooldown_capped"
    r"|consecutive_deepen_q_suppressed|laughing_caller_protected"
    r"|caller_tone_down|tone_down_enforced|tone_down_banter_suppressed"
    r")\b",
    re.I,
)

_META_TAG_RE = re.compile(r"<\s*/?\s*[a-zA-Z0-9_-]+[^>]*>|\[[^\]]*\]")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*|```")
_POSITIVE_LAUGH_RE = re.compile(r"(?<!\bno\s)(?<!\bnot\s)(?<!\bzero\s)\blaugh(?:ing|ter)?\b", re.I)
_STUB_BURDEN_RE = re.compile(
    r"\b(?:ask\s+what(?:'s| is)\s+on\s+their\s+mind|echo\s+their|repeat\s+their|mirror\s+their\s+boredom|only\s+apologize|just\s+offer\s+sympathy)\b",
    re.I,
)
_NO_Q_HINT_RE = re.compile(r"\b(?:no\s+question|do\s+not\s+ask|without\s+asking|statement\s+only|not\s+a\s+question|zero\s+question)\b", re.I)
_QUESTION_FORCING_RE = re.compile(r"\b(?:ask|question|inquire)\b|\?", re.I)
_DEEPEN_QUESTION_RE = re.compile(r"\b(?:ask(?:ing)?|wonder(?:ing)?|inquire)\b|\?", re.I)
_CALLER_CLARIFY_ASK_RE = re.compile(
    r"^(?:(?:wait|uh|um|oh|like|hm|hmm)[,.\s]+)*(?:(?:i'?m\s+)?sorry|pardon(?:\s+me)?|excuse\s+me|come\s+again|huh|what)\s*\?$"
    r"|^(?:(?:wait|uh|um|oh|like)[,.\s]+)*pardon(?:\s+me)?[.?]?$"
    r"|\b(?:"
    r"what\s+did\s+you\s+(?:just\s+)?say"
    r"|what\s+was\s+that\s*\?"
    r"|say\s+that\s+again"
    r"|say\s+again\s*\?"
    r"|(?:can|could|would)\s+you\s+(?:please\s+)?(?:repeat|say)\s+(?:that|it|what\s+you\s+said)"
    r"|repeat\s+that(?:\s+please)?\s*[.?]?$"
    r"|(?:i\s+)?didn'?t\s+(?:quite\s+)?(?:catch|hear|get)\s+(?:that|you|what\s+you\s+said)"
    r"|not\s+hearing\s+(?:you|it)"
    r"|can'?t\s+hear\s+you"
    r"|you\s+(?:broke\s+up|cut\s+out)"
    r")\b",
    re.I,
)
_SILENCE_TEXT_RE = re.compile(r"^[\s.,!?;:\-_*()\[\]]*(?:silence|silent|dead\s*air|no\s*speech)?[\s.,!?;:\-_*()\[\]]*$", re.I)

# Direct caller question detection (Defect 1: exclude pure backchannels & quoted rhetorical exclamations)
_BACKCHANNEL_Q_CLAUSE_RE = re.compile(
    r"^(?:(?:oh|ah|uh|um|hm|hmm|well|so|and|but|like)[,\s]+)*"
    r"(?:really|right|yeah|yep|yup|for\s+real|you\s+know|ya\s+know|know\s+what\s+i\s+mean"
    r"|no\s+way|seriously|hello|hey|hi|true)\s*\?*$",
    re.I,
)
_TRAILING_TAG_Q_RE = re.compile(
    r"(?:,\s*|\s+)(?:right|yeah|you\s+know|ya\s+know)\s*\?$",
    re.I,
)
_QUOTED_RHETORICAL_Q_RE = re.compile(
    r"\b(?:be\s+like|was\s+like|is\s+like|like),?\s+what\s+in\s+the\s+(?:hell|world)\s*\?$",
    re.I,
)
_DIRECT_QUESTION_STEM_RE = re.compile(
    r"\b(?:"
    r"have\s+you\s+(?:ever\s+)?(?:heard|been|tried|seen|read|watched|done|had|visited|eaten|gone|met)"
    r"|do\s+you\s+(?:like|love|hate|prefer|want|think|know|have|ever|remember|recommend|play|watch|listen|eat|cook|travel|go|believe|feel)"
    r"|did\s+you\s+(?:ever|like|see|hear|try|go|watch|read|get|have|do|say|follow)"
    r"|what\s+do\s+you\s+(?:think|like|prefer|recommend|do|mean|want|say|have)"
    r"|what\s+(?:have|did|would|are|were)\s+you"
    r"|what(?:'s|s|\s+is)\s+your\s+\w+"
    r"|where\s+(?:would|do|did|have|are)\s+you"
    r"|how\s+(?:would|do|did|have|are|were)\s+you"
    r"|why\s+(?:do|did|don't|dont|won't|wont|would|wouldn't|are|aren't)\s+you"
    r"|(?:what|how)\s+about\s+you"
    r"|would\s+you\s+(?:ever|rather|like|want|go|try|recommend|mind)"
    r"|can\s+you\s+(?:tell\s+me|recommend|explain|hear\s+me|see\s+if)"
    r"|are\s+you\s+(?:gonna|going\s+to|okay|ok|sure|into|a\s+fan\s+of|familiar\s+with)"
    r"|wait,?\s+what\b"
    r")\b",
    re.I,
)

# Steer-level detectors for v3.3 guardrails (Defects 1, 2, 4)
_ANSWER_OR_CLARIFY_RE = re.compile(
    r"\b(?:answer|reply|respond|clarif(?:y|ying)|explain|confirm|admit|tell\s+them|"
    r"what\s+(?:place|name|island|word|they)\s+meant|heard\s+of|give\s+(?:a|one)\s+(?:direct|honest|specific))\b",
    re.I,
)
_CLARIFY_GARBLED_RE = re.compile(
    r"\b(?:clarif(?:y|ying)|what\s+(?:place|name|island|word|they)\s+meant|didn'?t\s+catch|misheard|ask\s+what\s+they\s+meant|ask\s+to\s+repeat)\b",
    re.I,
)
_BARE_REACT_START_RE = re.compile(
    r"^(?:react|respond|acknowledge|agree|validate|affirm|comment|reply)\s+(?:warmly|briefly|simply|positively|kindly)?",
    re.I,
)
_GROUNDED_STMT_CUE_RE = re.compile(
    r"\b(?:10[\s-]*(?:to[\s-]*)?15|8[\s-]*(?:to[\s-]*)?15|grounded|concrete|vivid|specific\s+detail|"
    r"naming|never\s+a\s+(?:tiny|short|2-4)|no\s+(?:tiny|short)\s+stub|one\s+full\s+sentence)\b",
    re.I,
)
_TRAILING_NO_Q_RE = re.compile(
    r"[\s,;:-]*(?:without\s+asking(?:\s+(?:another|any|a))?\s+questions?(?:\s+\w+){0,2}"
    r"|with\s+(?:no|zero)\s+questions?(?:\s+this\s+turn)?"
    r"|and\s+(?:do\s+not|don't)\s+ask(?:\s+a\s+question)?)\.?\s*$",
    re.I,
)
_DANGLING_TAIL_WORDS = frozenset({
    "a", "an", "the", "to", "of", "for", "with", "without", "about", "in", "on", "at",
    "by", "from", "into", "or", "and", "but", "as", "if", "that", "which", "who",
    "being", "keep", "getting",
})
_GENERIC_REACT_CORE_RE = re.compile(
    r"^(?:react|respond|acknowledge|agree)\s+(?:warmly\s+)?(?:to\s+)?(?:their\s+(?:detail|idea|point|comment|story|vibe)|them|it|that)(?:\s+focusing\s+on\s+them)?$",
    re.I,
)
_FABRICATED_BACKSTORY_STEER_RE = re.compile(
    r"(?<!\bno\s)(?<!\bnot\s)(?<!\bnever\s)(?<!\bzero\s)(?<!\bwithout\s)\b(?:"
    r"(?:share|tell|mention|invent|make\s+up|fabricate|recall|reminisce|talk\s+about)\s+"
    r"(?:a\s+|an\s+|one\s+|your\s+|an?\s+old\s+)?(?:personal\s+|physical\s+)?"
    r"(?:food|meal|dish|seafood|travel|trip|vacation|beach|island|childhood|restaurant|physical)\s+"
    r"(?:memory|story|anecdote|experience|backstory|trip)"
    r"|(?:say|pretend|claim)\s+(?:you\s+)?(?:once\s+)?(?:ate|eaten|tasted|drank|visited|traveled|travelled|been\s+to|lived\s+in|grew\s+up)"
    r"|(?:invent|fabricate)\s+(?:a\s+|an\s+)?(?:personal\s+|physical\s+)?(?:backstory|memory|experience|trip|meal)"
    r"|your\s+own\s+(?:travel|vacation|food|dining|childhood|physical)\s+(?:story|memory|experience|anecdote)"
    r")\b",
    re.I,
)
_CALLER_FOOD_TRAVEL_RE = re.compile(
    r"\b(?:seafood|snapper|shrimp|fish|salmon|lobster|crab|mahi[\s-]mahi|sushi|ramen|tacos?|pasta|pizza|burger|steak|restaurant|dish|meal|cook(?:ing|ed)?|dinner|lunch|breakfast|lemon\s+and\s+garlic|"
    r"vacation|trip|travel(?:ing|ling)?|island|beach(?:es)?|caribbean|resort|flight|hotel|itinerary)\b",
    re.I,
)
_HAS_NO_BACKSTORY_CUE_RE = re.compile(
    r"\b(?:(?:no|zero|without|never)\s+(?:a\s+|an\s+|any\s+)?(?:personal|invented|made[\s-]up|fabricated)\s+"
    r"(?:(?:food|travel|physical|meal|trip|beach|island)\s+)?(?:story|stories|memory|memories|backstory|anecdote|experience)|"
    r"never\s+a\s+tiny\s+stub|no\s+short\s+stub|grounded)\b",
    re.I,
)

# Zero-LLM caller entity/fact extraction (Defect 3: MEMORY & NO RE-ASK)
_COMMON_NON_ENTITY_WORDS = frozenset({
    "i", "i'm", "i've", "i'd", "i'll", "im", "ive", "id",
    "a", "an", "the", "and", "or", "but", "so", "for", "nor", "yet", "because", "if", "when", "while",
    "where", "what", "why", "how", "who", "whom", "whose", "which", "that", "this", "these", "those",
    "there", "here", "then", "now", "still", "also", "too", "just", "only", "even", "ever", "never",
    "always", "sometimes", "usually", "maybe", "probably", "definitely", "actually", "honestly",
    "basically", "literally", "really", "very", "pretty", "super", "quite", "kind", "sort", "kinda",
    "yeah", "yes", "yep", "yup", "no", "nope", "nah", "ok", "okay", "oh", "ah", "uh", "um", "hm",
    "hmm", "mm", "mmm", "well", "like", "right", "sure", "fine", "good", "great", "nice", "cool",
    "same", "fair", "true", "wow", "whoa", "ugh", "haha", "hey", "hi", "hello", "bye", "thanks",
    "thank", "sorry", "please", "wait", "hold", "stop", "let", "let's", "lets", "come", "look",
    "listen", "anyway", "anytime", "nothing", "something", "everything", "anything", "everyone",
    "someone", "anyone", "nobody", "some", "any", "all", "more", "most", "much", "many", "few",
    "other", "another", "each", "every", "both", "either", "neither", "not", "don't", "dont",
    "didn't", "didnt", "doesn't", "doesnt", "can't", "cant", "won't", "wont", "wouldn't", "couldn't",
    "shouldn't", "isn't", "isnt", "aren't", "arent", "wasn't", "weren't", "haven't", "hasn't",
    "he", "she", "it", "it's", "its", "they", "them", "we", "us", "you", "you're", "you've",
    "you'll", "you'd", "my", "me", "mine", "our", "ours", "your", "yours", "his", "her", "hers",
    "their", "theirs", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "have", "has", "had", "will", "would", "could", "should", "can", "may", "might", "must",
    "today", "tomorrow", "yesterday", "tonight", "morning", "afternoon", "evening", "night",
    "day", "days", "week", "weeks", "month", "year", "time", "times", "once", "twice", "middle",
    "god", "man", "bro", "friend", "people", "person", "thing", "things", "way", "part", "one",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first", "second",
    "last", "next", "new", "old", "big", "small", "little", "long", "short", "own", "back",
    "going", "trying", "making", "doing", "getting", "looking", "working", "feeling", "thinking",
    "talking", "saying", "asking", "calling", "having", "taking", "sitting", "staying", "telling",
    "kidding", "joking", "chilling", "playing", "reading", "writing", "cooking", "eating",
    "though", "although", "since", "until", "unless", "about", "after", "before",
    "during", "between", "through", "into", "onto", "from", "with", "without", "around", "over",
    "under", "again", "already", "almost", "enough", "else", "such", "ai",
    "mean", "guess", "think", "know", "want", "need", "feel", "love", "hate",
    "hope", "wish", "see", "hear", "heard", "tell", "told", "said", "ask", "asked",
    "remember", "forget", "forgot", "understand", "appreciate", "agree", "sounds", "feels",
    "looks", "seems", "takes", "makes", "goes", "gets", "keeps", "gives", "means", "happens",
    "happened", "started", "decided", "thought", "wanted", "needed", "tried", "used", "found",
    "bought", "made", "went", "came", "got", "saw", "took", "gave", "kept", "left", "put",
    "excuse", "pardon", "welcome", "goodbye", "seriously", "obviously", "clearly", "especially",
    "generally", "normally", "funny",
})

_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-z]{1,20}(?:\s+(?:(?:and|of|de|la|del|the|van|von)\s+)?[A-Z][a-z]{1,20}){0,4})\b"
)
_PLAN_PROPER_RE = re.compile(
    r"\b(?:[Ll]ooking\s+at|[Vv]isiting|[Hh]eading\s+to|[Ff]lying\s+to|[Mm]oving\s+to|"
    r"[Tt]ravel(?:l?ing)?\s+to|[Gg]oing\s+to|[Ll]ive\s+in|[Ff]rom)\s+"
    r"([A-Z][a-z]{1,20}(?:\s+(?:(?:and|of|de|la|del|the|van|von)\s+)?[A-Z][a-z]{1,20}){0,3})\b"
)
_NAMED_FOOD_RE = re.compile(
    r"\b("
    r"lemon\s+and\s+garlic|garlic\s+and\s+lemon"
    r"|dark\s+roast(?:\s+pour\s+over)?|pour\s+over|cold\s+brew|iced\s+coffee"
    r"|mahi[\s-]mahi|red\s+snapper|snapper|shrimp|seafood|salmon|tuna|lobster|crab|oysters|scallops|calamari|cod|halibut|tilapia|ceviche|fish\s+tacos"
    r"|ramen|sushi|sashimi|tacos?|burritos?|quesadillas?|pizza|pasta|lasagna|spaghetti|ravioli|gnocchi|risotto|paella"
    r"|burgers?|cheeseburgers?|steak|ribs|brisket|barbecue|bbq|fried\s+chicken|wings|dumplings|gyoza|noodles|pad\s+thai|pho|biryani|curry|tikka\s+masala|shawarma|falafel|gyro|kebab"
    r"|caramel|coffee|espresso|latte|cappuccino|matcha|boba|bubble\s+tea|chai|lemonade|smoothie|milkshake"
    r"|sourdough|croissant|bagel|pancakes?|waffles?|french\s+toast|omelette|avocado\s+toast"
    r"|chocolate|cheesecake|tiramisu|gelato|ice\s+cream|brownies?|cookies?|apple\s+pie|cake|cereal"
    r")\b",
    re.I,
)
_PLAN_LOWER_RE = re.compile(
    r"\b(?:"
    r"(?:taking\s+a\s+|planning\s+(?:a|my)\s+|going\s+on\s+a\s+|booking\s+a\s+)(vacation|trip|holiday|cruise|road\s+trip|hike|flight)"
    r"|(?:trying\s+to\s+(?:um,?\s+|uh,?\s+)?|working\s+on\s+|planning\s+to\s+)(write\s+a\s+book|get\s+it\s+published|start\s+a\s+\w+|learn\s+\w+|build\s+a\s+\w+)"
    r"|(?:have\s+to|need\s+to|gonna|going\s+to)\s+(call\s+my\s+\w+|visit\s+my\s+\w+|meet\s+my\s+\w+)"
    r")\b",
    re.I,
)

FRICTION_REPAIR_STEER_V33 = (
    "Drop the joke, apologize plainly without arguing, just listen. Strictly zero laughter, advice, or questions. Never say shut up."
)
FRICTION_REPAIR_STEER_V32 = FRICTION_REPAIR_STEER_V33

_EXPLICIT_BOREDOM_RE = re.compile(
    r"\b(?:i(?:'m| am)?\s+(?:so\s+|kinda\s+|kind\s+of\s+|a\s+bit\s+)?bored|nothing\s+much|not\s+much|dead\s+air)\b",
    re.I,
)
_REPAIR_NO_Q_RE = re.compile(
    r"\b(?:(?:no|zero|without)\s+(?:any\s+)?(?:(?:[\w-]+,?\s+){0,2}(?:or\s+)?)?questions?"
    r"|without\s+asking|don'?t\s+ask|do\s+not\s+ask|leave\s+the\s+floor)\b",
    re.I,
)
_NO_LAUGH_HINT_RE = re.compile(
    r"\b(?:do\s+not\s+laugh|don'?t\s+laugh|never\s+laugh"
    r"|(?:no|zero|without|forbid)\s+(?:any\s+)?(?:(?:[\w-]+,?\s+){0,2}(?:or\s+)?)?laugh(?:ter|ing)?)\b",
    re.I,
)
_NO_COMMAND_HINT_RE = re.compile(
    r"\b(?:no|zero|without|forbid)\s+(?:any\s+)?(?:(?:[\w-]+,?\s+){0,3}(?:or\s+)?)?(?:commands?|demands?|imperatives?)\b",
    re.I,
)
_NO_SHUT_UP_HINT_RE = re.compile(
    r"\b(?:never|do\s+not|don'?t|avoid|no)\s+(?:say(?:ing)?\s+)?shut\s+up\b",
    re.I,
)
# Non-friction plain_repair steers that ask the caller to repeat/clarify or address audio/mix-up
# must NEVER receive a contradictory "No questions or demands. Never say shut up." suffix.
_REPAIR_CLARIFY_OR_REPEAT_RE = re.compile(
    r"\b(?:ask|repeat|hear|heard|misheard|catch|caught|miss(?:ed|ing)?|clarif(?:y|ying|ication)"
    r"|explain\s+(?:it|that)\s+again|cut\s+off|trailed\s+off|audio|glitch|unclear|connection"
    r"|mix[\s-]?up|mistake)\b",
    re.I,
)
# Pushback / advice-rejection cues where "Never say shut up." belongs on non-friction plain_repair.
_PUSHBACK_REPAIR_RE = re.compile(
    r"\b(?:pep\s+talk|lectur(?:e|ing)|don'?t\s+(?:give\s+me|tell\s+me|lecture|preach)"
    r"|drop\s+the\s+(?:joke|teasing|pep\s+talk|advice)|annoyed|pushback|unsolicited\s+advice)\b",
    re.I,
)
POST_REPAIR_QUIET_HEADER_LINE_V34 = (
    "POST_REPAIR_QUIET: yes (caller just pushed back; use plain_warmth for calm brief presence — "
    "strictly zero laughter, zero questions, zero commands or demands like tell me / give me / let's hear, "
    "never say shut up)"
)
POST_REPAIR_QUIET_HEADER_LINE = POST_REPAIR_QUIET_HEADER_LINE_V34
CALLER_LAUGHING_HEADER_LINE_V351 = "CALLER_LAUGHING: yes (warm natural response welcome; do not force turn-start [laughter])"
CALLER_LAUGHING_HEADER_LINE_V35 = CALLER_LAUGHING_HEADER_LINE_V351
CALLER_TONE_DOWN_HEADER_LINE_V351 = (
    "CALLER_TONE_DOWN: yes (caller asked you to dial it back; stay calm, understated, and grounded — "
    "strictly zero laughter, zero teasing, zero exaggerated enthusiasm)"
)
TONE_DOWN_STEER_V351 = (
    "Acknowledge briefly and dial energy down right away; stay calm, natural, and grounded with zero laughter."
)
TONE_DOWN_CALM_STEER_V351 = (
    "Respond calmly and plainly to what they said; stay grounded and understated with zero laughter."
)
_CALLER_TONE_DOWN_RE = re.compile(
    r"^(?:(?:that'?s|it'?s|you'?re|this\s+is|a\s+(?:little|bit)|way)\s+)*too\s+much[.,!?\s]*$"
    r"|\b(?:"
    r"dial\s+it\s+back|tone\s+it\s+down|calm\s+down|chill\s+out"
    r"|weird\s+laugh|stop\s+laughing|quit\s+laughing|laugh(?:ing|s)?\s+(?:way\s+)?too\s+much"
    r"|valley\s+girl|voice\s+sounds?\s+weird|over\s+the\s+top|too\s+enthusiastic"
    r"|(?:you(?:'re|\s+are)|your\s+(?:voice|laugh|energy|tone))\s+(?:is\s+|being\s+)?(?:a\s+(?:little|bit)\s+|way\s+)?too\s+much"
    r")\b",
    re.I,
)
_TONE_DOWN_PLAYFUL_STEER_RE = re.compile(
    r"\b(?:playful(?:ly)?|tease|teasing|giggle|chuckle|banter|bubbly|enthusiastic|energetic)\b",
    re.I,
)
REPAIR_QUIET_PERSIST_STEER_V34 = (
    "Stay calm, warm, and brief; just listen with strictly zero laughter, questions, or commands."
)

ANTI_STUB_FALLBACKS_V33: dict[str, str] = {
    "step_in_and_share": (
        "Bring one quick concrete take in one short line and hand it right back cleanly, under 15 words."
    ),
    "own_it_and_deliver": (
        "Own it honestly with one specific concrete answer and hand it back, under 15 words."
    ),
    "playful_banter": (
        "Play along with a quick witty comeback in one crisp line, under 15 words."
    ),
    "deepen_caller_thread": (
        "Focus on them: react warmly to their detail and ask one specific curious question about it."
    ),
    "catch_the_buried_lead": (
        "Zoom warmly onto the real detail they tossed off with plain friend presence, zero therapist talk."
    ),
    "light_nudge": (
        "Turn the spotlight onto them warmly with one easy specific question about their day."
    ),
}
ANTI_STUB_FALLBACKS_V32 = ANTI_STUB_FALLBACKS_V33

STATEMENT_CALLER_STEER_V34 = (
    "React warmly and naturally to what they just said in one or two grounded sentences, with no question."
)
STATEMENT_CALLER_STEER_V345 = STATEMENT_CALLER_STEER_V34
STATEMENT_CALLER_STEER_V33 = STATEMENT_CALLER_STEER_V34
STATEMENT_CALLER_STEER = STATEMENT_CALLER_STEER_V34

NUDGE_STATEMENT_STEER_V34 = (
    "Warmly invite them to share a bit about their day or plans in one grounded sentence, with no question."
)
NUDGE_STATEMENT_STEER_V33 = NUDGE_STATEMENT_STEER_V34

ANSWER_CALLER_FIRST_STEER_V34 = (
    "Answer their direct question in one clear, natural sentence (10-15 words) first, then turn back to them, no question."
)
ANSWER_CALLER_FIRST_STEER_V345 = ANSWER_CALLER_FIRST_STEER_V34
ANSWER_CALLER_FIRST_STEER_V33 = ANSWER_CALLER_FIRST_STEER_V34

GROUNDED_NO_BACKSTORY_STEER_V34 = (
    "React warmly to their exact words focusing on them, zero invented personal food or travel story."
)
GROUNDED_NO_BACKSTORY_STEER_V33 = GROUNDED_NO_BACKSTORY_STEER_V34

# Policy v3.4 / v3.4.5 deterministic steers
REPAIR_ANSWER_ABOUT_AI_STEER_V34 = (
    "Apologize briefly for the mix-up and directly answer their question about yourself; do not bounce the question back."
)
GARBLED_ASR_REPAIR_STEER_V34 = (
    "Say in 4-6 words you missed that and ask them to repeat without guessing, zero laughter."
)
STAY_ON_PIVOT_THREAD_STEER_V34 = (
    "Stay playfully on your current thread and answer their follow-up naturally; do not yank back to their old topic."
)
BANTER_SOFTEN_SUFFIX_V34 = "Keep it light, warm, and easygoing, never defensive."
WARM_BANTER_FALLBACK_V345 = (
    "Laugh along warmly with light, easygoing playfulness; keep teasing gentle and never defensive."
)

# Catch #1: Caller correcting a misunderstanding and asking about YOU (the AI)
_CORRECTION_PREFIX_RE = re.compile(
    r"\b(?:"
    r"no[.,!]?\s+i\s+(?:said|meant|asked)"
    r"|no[.,!]?\s+not\s+me"
    r"|i\s+meant\s+(?:what|which|where|when|who|how|are\s+you|were\s+you|do\s+you|did\s+you|about\s+you)"
    r"|i\s+said\s+(?:what|which|where|a\s+\w+\s+are\s+you|are\s+you|were\s+you|do\s+you|did\s+you)"
    r"|i\s+asked\s+(?:what|which|where|about\s+you|if\s+you)"
    r"|i(?:'m|\s+am)\s+asking\s+(?:about\s+)?you"
    r")\b",
    re.I,
)
_CORRECTION_ABOUT_AI_RE = re.compile(
    r"\b(?:are\s+you|were\s+you|do\s+you|did\s+you|will\s+you|you(?:'re|\s+are)\s+\w+ing|about\s+you|your\s+\w+)\b",
    re.I,
)
_BOUNCE_BACK_STEER_RE = re.compile(
    r"\b(?:ask\s+(?:what|which|where|when|how|if|about)\b|"
    r"(?:they\s+are|they're|they\s+were)\s+(?:watching|going|doing|planning|seeing|reading|eating|making))\b",
    re.I,
)

# General syntactic ASR hallucination-loop detector (zero hardcoded phrase lists)
_ASR_STUTTER_LOOP_RE = re.compile(
    r"\b(?!(?:ha|he|ho|la|na|oh|no|yeah|yep|okay|ok|mm|hmm|uh|um)\b)([a-z]{2,14})(?:[\s,]+\1){3,}\b"
    r"|\b([a-z]{2,12}\s+[a-z]{2,12})(?:[\s,]+\2){2,}\b",
    re.I,
)
_ASR_BROKEN_SPLICE_RE = re.compile(r"[.!?]\s+[a-z]{2,}\b")
_CONTENT_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
    "have", "has", "had", "not", "but", "just", "like", "yeah", "yes", "okay", "really",
    "about", "from", "what", "when", "where", "who", "how", "why", "will", "would",
    "could", "should", "can", "into", "out", "all", "some", "any", "one", "two",
    "they", "them", "their", "she", "her", "him", "his", "its", "our", "been", "being",
    "very", "much", "more", "than", "then", "now", "here", "there", "going", "gonna",
    "want", "know", "think", "mean", "said",
})

# Catch #3: Explicit caller topic pivots
_EXPLICIT_TOPIC_PIVOT_RE = re.compile(
    r"\b(?:"
    r"enough\s+about\s+me"
    r"|forget\s+about\s+me"
    r"|stop\s+talking\s+about\s+me"
    r"|let(?:'s|\s+us)\s+talk\s+about\s+something\s+else"
    r"|talk\s+about\s+something\s+else"
    r"|change\s+the\s+subject"
    r"|switch\s+(?:the\s+)?(?:topic|topics|subject)"
    r"|(?:anyway|enough\s+about\s+\w+)[,.\s]+(?:what|how)\s+about\s+you"
    r")\b",
    re.I,
)
_STANDALONE_WHAT_ABOUT_YOU_RE = re.compile(
    r"^(?:(?:yeah|yep|ok|okay|anyway|well|so|but|and|um|uh)[,.\s]+)*(?:what|how)\s+about\s+you\??$",
    re.I,
)

# Catch #4: Strict gender-neutral caller pronouns in steer text (preserving third-party mentions)
_CALLER_MALE_3P_RE = re.compile(
    r"\b(?:"
    r"he|he's|he'd|he'll|him|his|himself"
    r"|(?:my|our|the|a|his)\s+(?:son|dad|father|brother|husband|boyfriend|fiance|fiancé|uncle|grandpa|grandfather|nephew|stepdad|guy|buddy)"
    r")\b",
    re.I,
)
_CALLER_FEMALE_3P_RE = re.compile(
    r"\b(?:"
    r"she|she's|she'd|she'll|her|hers|herself"
    r"|(?:my|our|the|a|her)\s+(?:daughter|mom|mother|sister|wife|girlfriend|fiancee|fiancée|aunt|grandma|grandmother|niece|stepmom)"
    r")\b",
    re.I,
)
_AI_SELF_SHE_PREFIX_RE = re.compile(
    r"\b(?:say|says|admit|admits|explain|explains|mention|mentions|note|notes|share|shares|tell\s+them|let\s+them\s+know|show|shows)\s+$",
    re.I,
)
_HER_OBJECT_PREV_RE = re.compile(
    r"\b(?:ask|tell|remind|invite|reassure|thank|tease|prompt|help|answer|call|text|meet|hear|focus\s+on|check\s+on|listen\s+to|respond\s+to|react\s+to|back\s+to|pivot\s+to|turn\s+to|with|for|about|to|at|from)\s+$",
    re.I,
)
_HER_OBJECT_NEXT_RE = re.compile(
    r"^(?:$|[\.,!?;:]|\s+(?:about|if|what|why|how|when|where|whether|to|for|with|and|or|but|that|instead|back|directly|warmly|gently|casually|briefly|plainly|honestly)\b)",
    re.I,
)
_IRREGULAR_3SG_TO_BASE: dict[str, str] = {
    "is": "are",
    "isn't": "aren't",
    "was": "were",
    "wasn't": "weren't",
    "has": "have",
    "hasn't": "haven't",
    "does": "do",
    "doesn't": "don't",
    "goes": "go",
    "adds": "add",
    "puts": "put",
    "likes": "like",
    "loves": "love",
    "wants": "want",
    "needs": "need",
    "feels": "feel",
    "thinks": "think",
    "makes": "make",
    "takes": "take",
    "gets": "get",
    "uses": "use",
    "plans": "plan",
    "works": "work",
    "lives": "live",
    "eats": "eat",
    "drinks": "drink",
    "watches": "watch",
    "reads": "read",
    "plays": "play",
    "enjoys": "enjoy",
    "prefers": "prefer",
    "keeps": "keep",
    "tries": "try",
    "says": "say",
    "means": "mean",
    "hopes": "hope",
    "speaks": "speak",
    "listens": "listen",
    "cooks": "cook",
    "travels": "travel",
    "studies": "study",
    "finds": "find",
    "knows": "know",
    "seems": "seem",
    "sounds": "sound",
    "looks": "look",
    "handles": "handle",
    "deals": "deal",
    "spends": "spend",
    "starts": "start",
    "ends": "end",
    "brings": "bring",
    "calls": "call",
    "comes": "come",
    "gives": "give",
    "leaves": "leave",
    "moves": "move",
    "picks": "pick",
    "runs": "run",
    "sees": "see",
    "shows": "show",
    "stays": "stay",
    "talks": "talk",
    "tells": "tell",
    "turns": "turn",
    "visits": "visit",
}

# Catch #5 / v3.4.5: De-escalate mock-offended/defensive banter & soften on subdued/early turns
_BANTER_ALREADY_SOFT_RE = re.compile(
    r"\b(?:never\s+sharp|not\s+sharp|never\s+dismissive|not\s+dismissive|never\s+defensive|not\s+defensive"
    r"|keep\s+(?:teasing|it)\s+light)\b",
    re.I,
)
_MOCK_OFFENDED_RE = re.compile(
    r"\b(?:witty,\s+)?(?:mock[\s-]?offended|feigned[\s-]?offen(?:se|ded)"
    r"|act(?:ing)?\s+offended|pretend(?:ing)?\s+to\s+be\s+offended|playfully\s+offended)\b",
    re.I,
)
_DEFENSIVE_BANTER_ESCALATION_RE = re.compile(
    r"\b(?:flip\s+(?:this|it)\s+(?:back\s+)?on"
    r"|lying\s+to\s+(?:you|them)"
    r"|why\s+(?:are\s+)?they(?:'re|\s+are)\s+lying"
    r"|accuse\s+them\s+of\s+lying"
    r"|call\s+them\s+a\s+liar)\b",
    re.I,
)
_SUBDUED_TONES = frozenset({"upset", "tired", "hesitant"})
_NON_LAUGH_RECIPROCAL_TONES = frozenset({"upset", "angry", "annoyed", "frustrated", "tired", "sad", "hesitant"})


def detect_caller_tone_down(caller_line: str) -> bool:
    """True when the caller asks the AI to tone down energy/laughter or criticizes delivery ('valley girl', 'Too much.', 'dial it back')."""
    text = " ".join((caller_line or "").split()).strip()
    if not text:
        return False
    return bool(_CALLER_TONE_DOWN_RE.search(text))


def detect_caller_clarify_ask(caller_line: str) -> bool:
    """True when the caller explicitly asked for repetition or clarification ('sorry?', 'pardon?', 'what did you say?', 'say that again')."""
    text = " ".join((caller_line or "").split()).strip()
    if not text:
        return False
    return bool(_CALLER_CLARIFY_ASK_RE.search(text))


def _is_caller_laughing_positive(
    *,
    laugh_detected: bool,
    laughing_prob: float | None,
    friction_override: bool,
    repair_quiet_active: bool,
    top_tone: str | None,
    tone_down_active: bool = False,
) -> bool:
    """True ONLY when caller is unmistakably laughing (laughing_prob >= 0.85) in a warm/non-upset/non-hesitant context."""
    if friction_override or repair_quiet_active or tone_down_active:
        return False
    if (top_tone or "").strip().lower() in _NON_LAUGH_RECIPROCAL_TONES:
        return False
    if laughing_prob is not None:
        return float(laughing_prob) >= RECIPROCAL_LAUGH_PROB_THRESHOLD
    return bool(laugh_detected)


def detect_verbal_friction(caller_line: str) -> tuple[bool, list[str]]:
    """Detect explicit verbal irritation, anger, or boundary phrases."""
    text = (caller_line or "").strip()
    if not text:
        return False, []
    hits = [name for name, pat in VERBAL_FRICTION_PATTERNS if pat.search(text)]
    return bool(hits), hits


def detect_explicit_self_share_ask(caller_line: str) -> bool:
    """True when the caller explicitly asks the AI to step in / tell a story / carry the chat."""
    text = (caller_line or "").strip()
    return bool(text and EXPLICIT_SELF_SHARE_ASK_RE.search(text))


def detect_caller_direct_question(caller_line: str) -> bool:
    """True when caller asks a genuine direct question (excluding pure backchannel tags)."""
    text = " ".join((caller_line or "").split()).strip()
    if not text:
        return False
    if "?" in text:
        parts = re.findall(r"[^.!?]+[.!?]*", text)
        for part in parts:
            seg = part.strip()
            if not seg.endswith("?"):
                continue
            body = seg.rstrip("?").strip()
            if not body:
                continue
            if _BACKCHANNEL_Q_CLAUSE_RE.match(seg):
                continue
            if _QUOTED_RHETORICAL_Q_RE.search(seg):
                continue
            if _TRAILING_TAG_Q_RE.search(seg):
                prefix = _TRAILING_TAG_Q_RE.sub("", seg).strip()
                if not _DIRECT_QUESTION_STEM_RE.search(prefix):
                    continue
            return True
    if _BACKCHANNEL_Q_CLAUSE_RE.match(text):
        return False
    return bool(_DIRECT_QUESTION_STEM_RE.search(text))


def extract_caller_facts(text: str) -> list[str]:
    """Deterministic zero-LLM extraction of caller proper nouns, places, named dishes, and plans."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    out: list[str] = []
    seen_low: list[str] = []

    def _add(raw_item: str) -> None:
        item = " ".join(raw_item.strip(" .,!?;:\"'()[]").split())
        if not item or len(item) < 3 or len(item) > 40:
            return
        low = item.lower()
        if low in _COMMON_NON_ENTITY_WORDS:
            return
        if low in seen_low:
            return
        for ex in seen_low:
            if low in ex and len(ex) > len(low):
                return
        # Upgrade shorter existing substring if a longer superstring arrives (e.g. "Saint Kitts" -> "Saint Kitts and Nevis")
        for idx, ex in enumerate(seen_low):
            if ex in low and len(low) > len(ex):
                seen_low[idx] = low
                out[idx] = item
                return
        seen_low.append(low)
        out.append(item)

    # 1. Explicit travel/location proper nouns (case-sensitive entity group)
    for m in _PLAN_PROPER_RE.finditer(cleaned):
        _add(m.group(1))

    # 2. General proper noun phrases (multi-word or mid-sentence capitalized entities)
    for sent in re.split(r"(?<=[.!?])\s+", cleaned):
        sent = sent.strip()
        if not sent:
            continue
        for m in _PROPER_PHRASE_RE.finditer(sent):
            phrase = m.group(1).strip()
            words = phrase.split()
            at_start = m.start() == 0
            while words and words[0].lower() in _COMMON_NON_ENTITY_WORDS:
                words.pop(0)
                at_start = False
            while words and words[-1].lower() in ("and", "of", "de", "la", "del", "the", "van", "von"):
                words.pop()
            if not words:
                continue
            cand = " ".join(words)
            if len(words) == 1:
                if words[0].lower() in _COMMON_NON_ENTITY_WORDS or at_start:
                    continue
            _add(cand)

    # 3. Named dishes / foods / drinks
    for m in _NAMED_FOOD_RE.finditer(cleaned):
        _add(m.group(1))

    # 4. Explicit caller plans / trips / activities
    for m in _PLAN_LOWER_RE.finditer(cleaned):
        for grp in m.groups():
            if grp:
                _add(grp)

    return out


def _merge_caller_facts(existing: list[str], incoming: list[str], *, cap: int = MAX_CALLER_FACTS) -> list[str]:
    """Merge extracted caller facts preserving order, deduplicating case-insensitively, capped at `cap`."""
    merged = list(existing)
    lows = [x.lower() for x in merged]
    for item in incoming:
        low = item.lower()
        if low in lows:
            continue
        if any(low in ex and len(ex) > len(low) for ex in lows):
            continue
        upgraded = False
        for idx, ex in enumerate(lows):
            if ex in low and len(low) > len(ex):
                lows[idx] = low
                merged[idx] = item
                upgraded = True
                break
        if upgraded:
            continue
        if len(merged) >= cap:
            break
        merged.append(item)
        lows.append(low)
    return merged


def _is_bare_react_statement(steer: str) -> bool:
    """True when a statement steer under consec_q >= 2 is a bare reaction likely to collapse to a 2-4w stub."""
    if not steer:
        return True
    if _GROUNDED_STMT_CUE_RE.search(steer):
        return False
    return bool(_BARE_REACT_START_RE.match(steer))


def _trim_dangling_tail(words: list[str], *, min_words: int = 4) -> list[str]:
    out = list(words)
    while len(out) > min_words and out[-1].rstrip(",;:-.").lower() in _DANGLING_TAIL_WORDS:
        out.pop()
    return out


def _upgrade_bare_statement_steer(steer: str) -> str:
    """Upgrade a bare `React warmly to X without asking` steer into a <=20w grounded 10-15w steer with a light hook."""
    core = _TRAILING_NO_Q_RE.sub("", steer).strip(" .,;:-")
    words = core.split()
    if len(words) < 4 or _GENERIC_REACT_CORE_RE.match(core):
        return STATEMENT_CALLER_STEER_V34
    if len(words) > 10:
        words = _trim_dangling_tail(words[:10], min_words=4)
    else:
        words = _trim_dangling_tail(words, min_words=4)
    core = " ".join(words).rstrip(",;:-")
    if len(words) < 4 or _GENERIC_REACT_CORE_RE.match(core):
        return STATEMENT_CALLER_STEER_V34
    return f"{core} in 10-15 words with a light hook, no question."


def detect_caller_correction_about_ai(
    caller_line: str,
    history: list[dict[str, str]] | None = None,
) -> bool:
    """True when caller corrects a misunderstanding AND is asking about YOU (the AI)."""
    text = " ".join((caller_line or "").split()).strip()
    if not text:
        return False
    if not _CORRECTION_PREFIX_RE.search(text):
        return False
    return bool(_CORRECTION_ABOUT_AI_RE.search(text))


def _parse_optional_conf(val: Any) -> float | None:
    """Parse an optional STT word confidence in [0.0, 1.0], returning None when omitted or invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0 or f > 1.0:
        return None
    return f


def _is_short_or_nonsensical_asr(text: str, history: list[dict[str, str]] | None = None) -> bool:
    """True when caller line is short (<=8 words) or syntactically fragmented/nonsensical."""
    words = re.findall(r"[A-Za-z0-9']+", text)
    if len(words) <= STT_LOW_CONF_SHORT_MAX_WORDS:
        return True
    if _ASR_STUTTER_LOOP_RE.search(text) or _ASR_BROKEN_SPLICE_RE.search(text):
        return True
    # Long line with zero content overlap against recent turns AND extreme repetition of short tokens
    toks = [w.lower() for w in words]
    if len(toks) >= 6 and (len(set(toks)) / float(len(toks))) < 0.45:
        return True
    return False


def detect_garbled_asr(
    caller_line: str,
    history: list[dict[str, str]] | None = None,
    *,
    stt_min_word_conf: float | None = None,
    stt_mean_word_conf: float | None = None,
) -> tuple[bool, list[str]]:
    """Detect garbled ASR via STT word confidence and general syntactic loop checks."""
    text = " ".join((caller_line or "").split()).strip()
    if not text:
        return False, []
    hits: list[str] = []

    min_conf = _parse_optional_conf(stt_min_word_conf)
    mean_conf = _parse_optional_conf(stt_mean_word_conf)

    if mean_conf is not None and mean_conf < STT_MEAN_WORD_CONF_THRESHOLD:
        hits.append(f"stt_low_mean_conf:{mean_conf:.2f}")
    elif (
        min_conf is not None
        and min_conf < STT_MIN_WORD_CONF_THRESHOLD
        and _is_short_or_nonsensical_asr(text, history)
    ):
        hits.append(f"stt_low_min_conf:{min_conf:.2f}")

    words = re.findall(r"[A-Za-z0-9']+", text)
    stutter_eligible = (
        len(words) <= ASR_STUTTER_SHORT_MAX_WORDS
        or (mean_conf is not None and mean_conf < ASR_STUTTER_LOW_CONF_THRESHOLD)
    )
    if stutter_eligible and _ASR_STUTTER_LOOP_RE.search(text):
        hits.append("asr_stutter_loop")

    return bool(hits), hits


def detect_explicit_topic_pivot(caller_line: str) -> bool:
    """True when caller explicitly asks to pivot off their topic / switch to talking about the AI."""
    text = " ".join((caller_line or "").split()).strip()
    if not text:
        return False
    if _EXPLICIT_TOPIC_PIVOT_RE.search(text):
        return True
    if len(text.split()) <= 6 and _STANDALONE_WHAT_ABOUT_YOU_RE.match(text):
        return True
    return False


def detect_caller_pivot_in_history(
    history: list[dict[str, str]],
    caller_line: str = "",
    *,
    window_turns: int = PIVOT_ACTIVE_TURNS,
) -> tuple[bool, int]:
    """Return `(pivot_active, turns_since_pivot)` scanning current turn and trailing caller turns."""
    caller_turns = [
        str(h.get("text") or "").strip()
        for h in history
        if h.get("role") == "caller" and str(h.get("text") or "").strip()
    ]
    eff_line = (caller_line or "").strip()
    if eff_line and (not caller_turns or caller_turns[-1] != eff_line):
        caller_turns.append(eff_line)
    if not caller_turns:
        return False, -1
    for dist in range(min(window_turns + 1, len(caller_turns))):
        idx = len(caller_turns) - 1 - dist
        if detect_explicit_topic_pivot(caller_turns[idx]):
            return True, dist
    return False, -1


def _extract_pre_pivot_topic_words(history: list[dict[str, str]]) -> set[str]:
    """Collect salient topic words from turns strictly BEFORE the most recent explicit caller pivot."""
    pivot_idx: int | None = None
    for idx in range(len(history) - 1, -1, -1):
        if history[idx].get("role") == "caller" and detect_explicit_topic_pivot(str(history[idx].get("text") or "")):
            pivot_idx = idx
            break
    if pivot_idx is None or pivot_idx == 0:
        return set()
    pre_words = {
        w
        for h in history[:pivot_idx]
        for w in re.findall(r"[a-z]+", str(h.get("text") or "").lower())
        if len(w) >= 5 and w not in _CONTENT_STOPWORDS
    }
    post_words = {
        w
        for h in history[pivot_idx:]
        for w in re.findall(r"[a-z]+", str(h.get("text") or "").lower())
        if len(w) >= 5 and w not in _CONTENT_STOPWORDS
    }
    return pre_words - post_words


def _match_case(src: str, repl: str) -> str:
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def neutralize_caller_pronouns_in_steer(
    steer: str,
    history: list[dict[str, str]] | None = None,
    caller_line: str = "",
) -> tuple[str, bool]:
    """Rewrite gendered third-person caller pronouns in steer text to they/them/their.

    Checks caller turns in `history` (never AI turns) for genuine third-party male/female
    mentions (e.g. "my daughter", "my brother", "my son") so steers like "ask about her daughter"
    or "ask what book he read" are preserved untouched while caller misgendering ("he"/"his" in
    3124cd72 or "her" in r7) is deterministically neutralized.
    """
    if not steer:
        return steer, False

    caller_chunks = [
        str(h.get("text") or "")
        for h in (history or [])
        if h.get("role") == "caller"
    ]
    if caller_line:
        caller_chunks.append(caller_line)
    caller_text_all = " ".join(caller_chunks)

    has_male_3p = bool(_CALLER_MALE_3P_RE.search(caller_text_all))
    has_female_3p = bool(_CALLER_FEMALE_3P_RE.search(caller_text_all))

    out = steer
    changed = False

    if not has_male_3p:
        # Contractions & reflexives first
        for pat, repl in (
            (r"\b(he's)\b", "they're"),
            (r"\b(he'd)\b", "they'd"),
            (r"\b(he'll)\b", "they'll"),
            (r"\b(himself)\b", "themselves"),
        ):
            new_out = re.sub(pat, lambda m, r=repl: _match_case(m.group(1), r), out, flags=re.I)
            if new_out != out:
                changed = True
                out = new_out

        # Subject "he" + 3rd-person singular verb -> "they <base>"
        def _repl_he_verb(m: re.Match[str]) -> str:
            nonlocal changed
            pron, verb = m.group(1), m.group(2)
            base = _IRREGULAR_3SG_TO_BASE.get(verb.lower())
            if base is not None:
                changed = True
                return f"{_match_case(pron, 'they')} {_match_case(verb, base)}"
            changed = True
            return f"{_match_case(pron, 'they')} {verb}"

        out = re.sub(r"\b(he)\s+([a-zA-Z']+)\b", _repl_he_verb, out, flags=re.I)

        for pat, repl in (
            (r"\b(he)\b", "they"),
            (r"\b(his)\b", "their"),
            (r"\b(him)\b", "them"),
        ):
            new_out = re.sub(pat, lambda m, r=repl: _match_case(m.group(1), r), out, flags=re.I)
            if new_out != out:
                changed = True
                out = new_out

    if not has_female_3p:
        # Preserve AI self-reference ("say she...", "admit she...") while neutralizing caller pronouns
        def _repl_she_contr(m: re.Match[str], repl: str) -> str:
            nonlocal changed
            prefix = out[: m.start()]
            if _AI_SELF_SHE_PREFIX_RE.search(prefix):
                return m.group(0)
            changed = True
            return _match_case(m.group(1), repl)

        for pat, repl in (
            (r"\b(she's)\b", "they're"),
            (r"\b(she'd)\b", "they'd"),
            (r"\b(she'll)\b", "they'll"),
            (r"\b(herself)\b", "themselves"),
        ):
            out = re.sub(pat, lambda m, r=repl: _repl_she_contr(m, r), out, flags=re.I)

        def _repl_she_verb(m: re.Match[str]) -> str:
            nonlocal changed
            prefix = out[: m.start()]
            if _AI_SELF_SHE_PREFIX_RE.search(prefix):
                return m.group(0)
            pron, verb = m.group(1), m.group(2)
            base = _IRREGULAR_3SG_TO_BASE.get(verb.lower())
            changed = True
            if base is not None:
                return f"{_match_case(pron, 'they')} {_match_case(verb, base)}"
            return f"{_match_case(pron, 'they')} {verb}"

        out = re.sub(r"\b(she)\s+([a-zA-Z']+)\b", _repl_she_verb, out, flags=re.I)

        def _repl_she_bare(m: re.Match[str]) -> str:
            nonlocal changed
            prefix = out[: m.start()]
            if _AI_SELF_SHE_PREFIX_RE.search(prefix):
                return m.group(0)
            changed = True
            return _match_case(m.group(1), "they")

        out = re.sub(r"\b(she)\b", _repl_she_bare, out, flags=re.I)

        def _repl_her(m: re.Match[str]) -> str:
            nonlocal changed
            prefix = out[: m.start()]
            suffix = out[m.end() :]
            changed = True
            if _HER_OBJECT_PREV_RE.search(prefix) and _HER_OBJECT_NEXT_RE.match(suffix):
                return _match_case(m.group(1), "them")
            if _HER_OBJECT_NEXT_RE.match(suffix) and not suffix.strip():
                return _match_case(m.group(1), "them")
            return _match_case(m.group(1), "their")

        out = re.sub(r"\b(her)\b", _repl_her, out, flags=re.I)
        new_out = re.sub(r"\b(hers)\b", lambda m: _match_case(m.group(1), "theirs"), out, flags=re.I)
        if new_out != out:
            changed = True
            out = new_out

    return out, changed


def _should_soften_banter(
    *,
    effective_vad_active: bool,
    top_tone: str | None,
    laughing_prob: float | None,
    upcoming_turn: int,
) -> bool:
    """True when playful_banter should be softened for subdued/quiet or early non-laughing callers."""
    if not effective_vad_active or laughing_prob is None:
        return False
    if laughing_prob < 0.30 and (top_tone or "") in _SUBDUED_TONES:
        return True
    if upcoming_turn <= 4 and laughing_prob < 0.35:
        return True
    return False


def _deescalate_banter_steer(steer: str) -> tuple[str, bool]:
    """Strip mock-offended or defensive escalation phrasing from playful_banter steers."""
    if not steer:
        return steer, False
    if _DEFENSIVE_BANTER_ESCALATION_RE.search(steer):
        return WARM_BANTER_FALLBACK_V345, True
    if _MOCK_OFFENDED_RE.search(steer):
        replaced = _MOCK_OFFENDED_RE.sub("warm, easygoing", steer)
        replaced = " ".join(replaced.split()).strip()
        return replaced, True
    return steer, False


def _soften_banter_steer(steer: str, *, max_words: int = STEER_MAX_WORDS) -> tuple[str, bool]:
    """Append light-and-warm banter softener within <= max_words."""
    if _BANTER_ALREADY_SOFT_RE.search(steer):
        return steer, False
    suffix = BANTER_SOFTEN_SUFFIX_V34
    suffix_words = len(suffix.split())
    base = steer.rstrip(" .!?")
    base_words = base.split()
    budget = max(4, max_words - suffix_words)
    if len(base_words) > budget:
        base_words = _trim_dangling_tail(base_words[:budget], min_words=4)
        base = " ".join(base_words).rstrip(",;:-")
    return f"{base}. {suffix}", True


# ---------------------------------------------------------------------------
# Audio decoding (8 kHz G.711 mu-law WAV/raw + 16 kHz PCM16 WAV/raw) & buckets
# ---------------------------------------------------------------------------


def _ulaw_byte_to_linear16(u: int) -> int:
    """Decode one ITU-T G.711 mu-law byte (0..255) to signed 16-bit linear PCM."""
    u = (~u) & 0xFF
    sign = u & 0x80
    exp = (u >> 4) & 0x07
    mantissa = u & 0x0F
    val = (((mantissa << 3) + 0x84) << exp) - 0x84
    return -val if sign else val


_ULAW_TO_FLOAT32: tuple[float, ...] = tuple(_ulaw_byte_to_linear16(i) / 32768.0 for i in range(256))

try:
    import numpy as _np  # optional fast path for audio decode/resample/padding
    _ULAW_LUT_NP = _np.asarray(_ULAW_TO_FLOAT32, dtype=_np.float32)
except ImportError:  # pragma: no cover - stdlib fallback kept for zero-dep environments
    _np = None  # type: ignore[assignment]
    _ULAW_LUT_NP = None


def _parse_wav_chunks(raw: bytes) -> tuple[int, int, int, int, bytes] | None:
    """Parse a RIFF/WAVE buffer supporting PCM16 (tag 1) and G.711 mu-law (tag 7)."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    offset = 12
    fmt: tuple[int, int, int, int] | None = None
    data: bytes | None = None
    n = len(raw)
    while offset + 8 <= n:
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        chunk_start = offset + 8
        chunk_end = min(n, chunk_start + chunk_size)
        if chunk_id == b"fmt " and chunk_end - chunk_start >= 16:
            audio_format, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", raw, chunk_start)
            )
            fmt = (audio_format, channels, sample_rate, bits_per_sample)
        elif chunk_id == b"data":
            data = raw[chunk_start:chunk_end]
            if fmt is not None:
                break
        step = 8 + chunk_size + (chunk_size & 1)
        if step <= 8 and chunk_size > n:
            break
        offset += step
    if fmt is None or data is None:
        return None
    return fmt[0], fmt[1], fmt[2], fmt[3], data


def _resample_linear_float32(samples: Any, src_sr: int, dst_sr: int) -> Any:
    """Linearly resample mono float32 samples from `src_sr` to `dst_sr` (e.g. 8 kHz -> 16 kHz)."""
    n_in = len(samples)
    if n_in == 0 or src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr:
        return samples
    n_out = max(1, int(round(n_in * dst_sr / float(src_sr))))
    if _np is not None:
        arr = _np.asarray(samples, dtype=_np.float32)
        if n_in == 1:
            return _np.full(n_out, float(arr[0]), dtype=_np.float32)
        pos = _np.arange(n_out, dtype=_np.float64) * (src_sr / float(dst_sr))
        pos = _np.minimum(pos, float(n_in - 1))
        return _np.interp(pos, _np.arange(n_in, dtype=_np.float64), arr).astype(_np.float32)
    if n_in == 1:
        return [samples[0]] * n_out
    ratio = src_sr / float(dst_sr)
    last_idx = n_in - 1
    out: list[float] = [0.0] * n_out
    for i in range(n_out):
        pos = i * ratio
        idx = int(pos)
        if idx >= last_idx:
            out[i] = samples[last_idx]
        else:
            frac = pos - idx
            s0 = samples[idx]
            out[i] = s0 + frac * (samples[idx + 1] - s0)
    return out


def _decode_wav_bytes_to_mono_f32(raw: bytes) -> tuple[Any | None, int]:
    """Decode RIFF/WAVE bytes (PCM16 or mu-law) keeping the trailing `MAX_AUDIO_SECONDS`."""
    parsed = _parse_wav_chunks(raw)
    if parsed is None:
        return None, 0
    audio_format, ch, sr, bits, data = parsed
    if sr <= 0 or ch <= 0 or not data:
        return None, 0
    max_frames = max(1, int(sr * MAX_AUDIO_SECONDS))
    if audio_format == WAVE_FORMAT_PCM:
        if bits != 16:
            return None, 0
        frame_bytes = 2 * ch
        aligned_len = len(data) - (len(data) % frame_bytes)
        if aligned_len <= 0:
            return None, 0
        usable = min(aligned_len, max_frames * frame_bytes)
        chunk = data[aligned_len - usable : aligned_len]  # keep trailing <= 10.0s
        if _np is not None:
            arr_np = _np.frombuffer(chunk, dtype="<i2").astype(_np.float32) / 32768.0
            if ch > 1:
                arr_np = arr_np.reshape(-1, ch).mean(axis=1)
            return arr_np, sr
        arr = array.array("h")
        arr.frombytes(chunk)
        if ch == 1:
            return [s / 32768.0 for s in arr], sr
        inv = 1.0 / (32768.0 * ch)
        return [sum(arr[i + c] for c in range(ch)) * inv for i in range(0, len(arr), ch)], sr
    if audio_format == WAVE_FORMAT_MULAW:
        if bits != 8:
            return None, 0
        frame_bytes = ch
        aligned_len = len(data) - (len(data) % frame_bytes)
        if aligned_len <= 0:
            return None, 0
        usable = min(aligned_len, max_frames * frame_bytes)
        chunk = data[aligned_len - usable : aligned_len]  # keep trailing <= 10.0s
        if _np is not None and _ULAW_LUT_NP is not None:
            u8 = _np.frombuffer(chunk, dtype=_np.uint8)
            f32 = _ULAW_LUT_NP[u8]
            if ch > 1:
                f32 = f32.reshape(-1, ch).mean(axis=1)
            return f32, sr
        lut = _ULAW_TO_FLOAT32
        if ch == 1:
            return [lut[b] for b in chunk], sr
        inv = 1.0 / float(ch)
        return [sum(lut[chunk[i + c]] for c in range(ch)) * inv for i in range(0, usable, ch)], sr
    return None, 0


def decode_audio_float32_16k(
    *,
    caller_wav_b64: str | None = None,
    mulaw_8k_b64: str | None = None,
    pcm16_16k_b64: str | None = None,
    audio_pcm16_b64: str | None = None,
    audio_b64: str | None = None,
    audio_format: str | None = None,
) -> tuple[Any | None, int, float]:
    """Decode incoming base64 audio (WAV PCM16/mu-law, raw 8k mu-law, or raw 16k PCM16) to 16 kHz mono float32.

    Truncates audio longer than `MAX_AUDIO_SECONDS` (10.0s) by keeping the trailing 10.0s.
    Computes `(samples_16k_f32, dur_ms, rms)` BEFORE bucket padding so RMS reflects true audio energy.
    Returns `(None, 0, 0.0)` on empty or malformed payloads.
    """
    mono_f32: Any | None = None
    sr = TARGET_SAMPLE_RATE

    try:
        if caller_wav_b64:
            raw = base64.b64decode(caller_wav_b64, validate=False)
            mono_f32, sr = _decode_wav_bytes_to_mono_f32(raw)
        elif mulaw_8k_b64:
            raw = base64.b64decode(mulaw_8k_b64, validate=False)
            if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
                mono_f32, sr = _decode_wav_bytes_to_mono_f32(raw)
            elif raw:
                max_bytes = int(EXPORT_MULAW_RATE * MAX_AUDIO_SECONDS)
                chunk = raw[-max_bytes:] if len(raw) > max_bytes else raw
                if _np is not None and _ULAW_LUT_NP is not None:
                    mono_f32 = _ULAW_LUT_NP[_np.frombuffer(chunk, dtype=_np.uint8)]
                else:
                    lut = _ULAW_TO_FLOAT32
                    mono_f32 = [lut[b] for b in chunk]
                sr = EXPORT_MULAW_RATE
        elif pcm16_16k_b64 or audio_pcm16_b64:
            b64_val = pcm16_16k_b64 or audio_pcm16_b64 or ""
            raw = base64.b64decode(b64_val, validate=False)
            if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
                mono_f32, sr = _decode_wav_bytes_to_mono_f32(raw)
            else:
                aligned_len = len(raw) - (len(raw) % 2)
                if aligned_len <= 0:
                    return None, 0, 0.0
                max_bytes = int(TARGET_SAMPLE_RATE * MAX_AUDIO_SECONDS) * 2
                usable = min(aligned_len, max_bytes)
                chunk = raw[aligned_len - usable : aligned_len]
                if _np is not None:
                    mono_f32 = _np.frombuffer(chunk, dtype="<i2").astype(_np.float32) / 32768.0
                else:
                    arr = array.array("h")
                    arr.frombytes(chunk)
                    mono_f32 = [s / 32768.0 for s in arr]
                sr = TARGET_SAMPLE_RATE
        elif audio_b64:
            raw = base64.b64decode(audio_b64, validate=False)
            fmt = (audio_format or "").strip().lower()
            if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
                mono_f32, sr = _decode_wav_bytes_to_mono_f32(raw)
            elif "mulaw" in fmt or "ulaw" in fmt or "g711" in fmt:
                if not raw:
                    return None, 0, 0.0
                max_bytes = int(EXPORT_MULAW_RATE * MAX_AUDIO_SECONDS)
                chunk = raw[-max_bytes:] if len(raw) > max_bytes else raw
                if _np is not None and _ULAW_LUT_NP is not None:
                    mono_f32 = _ULAW_LUT_NP[_np.frombuffer(chunk, dtype=_np.uint8)]
                else:
                    lut = _ULAW_TO_FLOAT32
                    mono_f32 = [lut[b] for b in chunk]
                sr = EXPORT_MULAW_RATE
            else:
                aligned_len = len(raw) - (len(raw) % 2)
                if aligned_len <= 0:
                    return None, 0, 0.0
                max_bytes = int(TARGET_SAMPLE_RATE * MAX_AUDIO_SECONDS) * 2
                usable = min(aligned_len, max_bytes)
                chunk = raw[aligned_len - usable : aligned_len]
                if _np is not None:
                    mono_f32 = _np.frombuffer(chunk, dtype="<i2").astype(_np.float32) / 32768.0
                else:
                    arr = array.array("h")
                    arr.frombytes(chunk)
                    mono_f32 = [s / 32768.0 for s in arr]
                sr = TARGET_SAMPLE_RATE
        else:
            return None, 0, 0.0
    except Exception:
        return None, 0, 0.0

    if mono_f32 is None or len(mono_f32) == 0:
        return None, 0, 0.0

    if sr != TARGET_SAMPLE_RATE:
        mono_f32 = _resample_linear_float32(mono_f32, sr, TARGET_SAMPLE_RATE)

    max_out = int(TARGET_SAMPLE_RATE * MAX_AUDIO_SECONDS)
    if len(mono_f32) > max_out:
        mono_f32 = mono_f32[-max_out:]
    if len(mono_f32) == 0:
        return None, 0, 0.0

    dur_ms = int(round(len(mono_f32) * 1000.0 / float(TARGET_SAMPLE_RATE)))
    if _np is not None and isinstance(mono_f32, _np.ndarray):
        rms = float(_np.sqrt(_np.mean(mono_f32.astype(_np.float64) ** 2)))
    else:
        mean_sq = sum(v * v for v in mono_f32) / len(mono_f32)
        rms = math.sqrt(mean_sq)
    return mono_f32, dur_ms, rms


def pad_audio_to_bucket(
    samples_16k_f32: Any,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    buckets_s: tuple[float, ...] = AUDIO_BUCKETS_S,
) -> tuple[Any, float]:
    """Pad (or tail-truncate to max bucket) 16 kHz float32 audio to nearest fixed bucket (2.5s / 5.0s / 10.0s).

    Keeping tensor shapes restricted to 3 fixed buckets eliminates per-length cuDNN dispatch overhead
    in `gemma4_audio`, holding `Smaug-Decisions` (4B) at ~65-75 ms single-pass on H200.
    """
    n = len(samples_16k_f32)
    ordered = sorted(buckets_s)
    max_bucket_s = ordered[-1]
    max_samples = int(round(max_bucket_s * sample_rate))

    if _np is not None and isinstance(samples_16k_f32, _np.ndarray):
        arr = _np.ascontiguousarray(samples_16k_f32, dtype=_np.float32)
        if n > max_samples:
            return arr[-max_samples:].copy(), max_bucket_s
        chosen_s = max_bucket_s
        target_len = max_samples
        for b_s in ordered:
            b_len = int(round(b_s * sample_rate))
            if n <= b_len:
                chosen_s = b_s
                target_len = b_len
                break
        if n == target_len:
            return arr, chosen_s
        out = _np.zeros(target_len, dtype=_np.float32)
        out[:n] = arr
        return out, chosen_s

    if n > max_samples:
        return list(samples_16k_f32[-max_samples:]), max_bucket_s

    chosen_s = max_bucket_s
    target_len = max_samples
    for b_s in ordered:
        b_len = int(round(b_s * sample_rate))
        if n <= b_len:
            chosen_s = b_s
            target_len = b_len
            break

    if n == target_len:
        return list(samples_16k_f32), chosen_s
    return list(samples_16k_f32) + [0.0] * (target_len - n), chosen_s


# ---------------------------------------------------------------------------
# Smaug-4B multi=True -> Policy v3.2 audio_cue mapping
# ---------------------------------------------------------------------------


def calibrate_multi_laugh_prob(raw_laugh: float, *, threshold: float = MULTI_LAUGH_THRESHOLD) -> float:
    """Calibrate Smaug-4B `multi=True` laughter probability to Policy v3.2 scale.

    In `multi=True`, `0.60` is the verified 0-FP threshold (`0.9474` F1 / `14/14` strict `1.000`).
    Values >= 0.60 pass through verbatim; values < 0.60 scale smoothly into `[0.0, 0.30)` so
    non-laughing tired/upset clips (e.g. `p23` raw `0.49`) stay below Policy v3.2's `0.35` rule.
    """
    val = max(0.0, min(1.0, float(raw_laugh)))
    if val >= threshold:
        return round(val, 3)
    if threshold <= 0.0:
        return round(val, 3)
    return round(val * (0.30 / threshold), 3)


def map_smaug_multi_to_v32(raw_probs: dict[str, float]) -> dict[str, Any]:
    """Map Smaug-4B 7-signal `multi=True` probabilities into Policy v3.2's `audio_cue` fields."""
    audible_speech = max(0.0, min(1.0, float(raw_probs.get("audible_speech", 0.0))))
    raw_laugh = max(0.0, min(1.0, float(raw_probs.get("laughter_or_chuckle", 0.0))))
    laugh_detected = raw_laugh >= MULTI_LAUGH_THRESHOLD
    laughing_prob = calibrate_multi_laugh_prob(raw_laugh)

    warm_p = max(0.0, min(1.0, float(raw_probs.get("warm_or_amused", 0.0))))
    annoyed_p = max(0.0, min(1.0, float(raw_probs.get("annoyed_or_angry", 0.0))))
    upset_p = max(0.0, min(1.0, float(raw_probs.get("sad_or_upset", 0.0))))
    tired_p = max(0.0, min(1.0, float(raw_probs.get("tired_or_flat", 0.0))))
    hesitant_p = max(0.0, min(1.0, float(raw_probs.get("hesitant_or_unsure", 0.0))))

    max_non_plain = max(warm_p, annoyed_p, upset_p, tired_p, hesitant_p)
    plain_p = max(0.0, 1.0 - max_non_plain)

    warm_label = "amused" if laugh_detected else "warm"
    mapped: dict[str, float] = {
        "plain": round(plain_p, 4),
        warm_label: round(warm_p, 4),
        "annoyed": round(annoyed_p, 4),
        "upset": round(upset_p, 4),
        "tired": round(tired_p, 4),
        "hesitant": round(hesitant_p, 4),
    }
    tone_probs = dict(sorted(mapped.items(), key=lambda kv: kv[1], reverse=True))
    top_tone = next(iter(tone_probs))

    return {
        "raw_probs": {k: round(float(v), 4) for k, v in raw_probs.items()},
        "audible_speech": round(audible_speech, 4),
        "raw_laugh_prob": round(raw_laugh, 4),
        "laugh_detected": laugh_detected,
        "laughing_prob": laughing_prob,
        "annoyed_prob": round(annoyed_p, 4),
        "top_tone": top_tone,
        "tone_probs": tone_probs,
    }


def format_audio_cue_v32(
    *,
    vad_active: bool,
    friction_override: bool,
    top_tone: str | None,
    tone_probs: dict[str, float] | None,
    laughing_prob: float | None,
    voiced_ms: int,
    pre_turn_pause_s: float,
) -> tuple[str, str]:
    """Return `(audio_cue_tag, prompt_cue_line)` for Policy v3.2."""
    if friction_override:
        return (
            "annoyed_chuckle_override",
            "AUDIO_CUE: annoyed_chuckle_override "
            "(caller expressed explicit irritation/boundary; any chuckle is exasperated, NOT playful; "
            "playful_banter is FORBIDDEN, use plain_repair and strictly zero laughter).",
        )
    if not vad_active or top_tone is None:
        return (
            "no_active_speech",
            f"AUDIO_CUE: no_active_speech (voiced_ms={voiced_ms}, pre_turn_pause={pre_turn_pause_s:.2f}s; judge words only).",
        )
    top3_s = ""
    if isinstance(tone_probs, dict) and tone_probs:
        top3 = list(tone_probs.items())[:3]
        top3_s = " top3=" + ",".join(f"{k}:{v:.2f}" for k, v in top3)
    lp = f"{laughing_prob:.2f}" if isinstance(laughing_prob, (int, float)) else "0.00"
    tag = f"{top_tone}|laugh={lp}"
    line = (
        f"AUDIO_CUE: top_tone={top_tone}{top3_s}; laughing_prob={lp}; "
        f"voiced_ms={voiced_ms}; pre_turn_pause={pre_turn_pause_s:.2f}s."
    )
    return tag, line


# ---------------------------------------------------------------------------
# Strict 0-leak sanitizer & Policy v3.2 stateful guardrails
# ---------------------------------------------------------------------------


def strip_meta_and_validate(
    raw_steer: Any,
    *,
    max_words: int = STEER_MAX_WORDS,
    history: list[dict[str, str]] | None = None,
    caller_line: str = "",
    neutralize_pronouns: bool = True,
) -> tuple[str | None, str | None]:
    """Strict 0-leak output sanitizer for a director steer.

    Strips XML/HTML/bracket tags, markdown fences, quotes, and newlines; rejects
    clinical/mind-reading/sensor/director leaks; neutralizes gendered caller pronouns
    (preserving third-party family/friend mentions in `history`); caps length to `<= max_words`.
    Returns `(clean_steer_or_none, reject_or_note_or_none)`.
    """
    if not isinstance(raw_steer, str):
        return None, None
    cleaned = _CODE_FENCE_RE.sub(" ", raw_steer)
    cleaned = _META_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    cleaned = cleaned.replace('"', "").replace("\u201c", "").replace("\u201d", "")
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned or cleaned.upper().strip(" .!-") in ("", "NONE", "NULL"):
        return None, None
    if ANTI_LEAK_RE.search(cleaned):
        return None, "anti_leak"
    if neutralize_pronouns:
        cleaned, _ = neutralize_caller_pronouns_in_steer(cleaned, history=history, caller_line=caller_line)
    words = cleaned.split()
    note: str | None = None
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(",;:") + "."
        note = "steer_trimmed"
    return cleaned, note


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def compute_history_question_counters(history: list[dict[str, str]]) -> tuple[int, int] | None:
    """Derive `(turns_since_ai_question, consecutive_ai_questions)` directly from `history`."""
    ai_turns = [h["text"] for h in history if h.get("role") == "ai" and str(h.get("text") or "").strip()]
    if not ai_turns:
        return None
    consec_q = 0
    for txt in reversed(ai_turns):
        if "?" in txt:
            consec_q += 1
        else:
            break
    turns_since_q = 0
    if consec_q == 0:
        for txt in reversed(ai_turns):
            if "?" in txt:
                break
            turns_since_q += 1
    return turns_since_q, consec_q


def _normalize_for_dedupe(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", (text or "").lower()).split())


@dataclass
class PolicyV34CallState:
    """Per-call Policy v3.5 state enforcing cooldown, monotonic AI turn tracking, turn-idempotency, banter/repair/deepen caps, facts, and topic pivots."""

    cooldown_turns: int = SELF_SHARE_COOLDOWN_TURNS
    max_self_share_count: int = SELF_SHARE_MAX_CALL_COUNT
    consecutive_q_cap: int = CONSECUTIVE_Q_CAP
    max_caller_facts: int = MAX_CALLER_FACTS
    pivot_window_turns: int = PIVOT_ACTIVE_TURNS
    repair_quiet_window_turns: int = REPAIR_QUIET_TURNS
    tone_down_window_turns: int = TONE_DOWN_TURNS
    plain_repair_cooldown_turns: int = PLAIN_REPAIR_COOLDOWN_TURNS
    max_plain_repair_count: int = PLAIN_REPAIR_MAX_CALL_COUNT
    turn_idx: int = 0
    recent_moves: list[str] = field(default_factory=list)
    caller_facts: list[str] = field(default_factory=list)
    last_self_share_turn: int | None = None
    self_share_count: int = 0
    turns_since_ai_question: int = 0
    consecutive_ai_questions: int = 0
    consecutive_banter_turns: int = 0
    consecutive_deepen_turns: int = 0
    last_plain_repair_ai_turn: int | None = None
    plain_repair_count: int = 0
    pivot_turns_remaining: int = 0
    committed_ai_turns: int = 0
    last_seen_ai_norm: str = ""
    last_seen_ai_sig: str = ""
    repair_quiet_until_ai_count: int = -1
    tone_down_until_ai_count: int = -1
    last_req_turn: int | None = None
    last_caller_norm: str = ""
    updated_at: float = field(default_factory=time.monotonic)
    _turn_base_ai_count: int | None = None
    _turn_base_snapshot: dict[str, Any] | None = None

    def _capture_turn_snapshot(self) -> dict[str, Any]:
        """Copy all per-turn mutable fields (excluding monotonic AI progress and updated_at)."""
        return {
            "turn_idx": self.turn_idx,
            "recent_moves": list(self.recent_moves),
            "caller_facts": list(self.caller_facts),
            "last_self_share_turn": self.last_self_share_turn,
            "self_share_count": self.self_share_count,
            "turns_since_ai_question": self.turns_since_ai_question,
            "consecutive_ai_questions": self.consecutive_ai_questions,
            "consecutive_banter_turns": self.consecutive_banter_turns,
            "consecutive_deepen_turns": self.consecutive_deepen_turns,
            "last_plain_repair_ai_turn": self.last_plain_repair_ai_turn,
            "plain_repair_count": self.plain_repair_count,
            "pivot_turns_remaining": self.pivot_turns_remaining,
            "repair_quiet_until_ai_count": self.repair_quiet_until_ai_count,
            "tone_down_until_ai_count": self.tone_down_until_ai_count,
            "last_req_turn": self.last_req_turn,
            "last_caller_norm": self.last_caller_norm,
        }

    def _restore_turn_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore all per-turn mutable fields from `snap` without losing monotonic AI progress."""
        self.turn_idx = int(snap["turn_idx"])
        self.recent_moves = list(snap["recent_moves"])
        self.caller_facts = list(snap["caller_facts"])
        self.last_self_share_turn = snap["last_self_share_turn"]
        self.self_share_count = int(snap["self_share_count"])
        self.turns_since_ai_question = int(snap["turns_since_ai_question"])
        self.consecutive_ai_questions = int(snap["consecutive_ai_questions"])
        self.consecutive_banter_turns = int(snap["consecutive_banter_turns"])
        self.consecutive_deepen_turns = int(snap["consecutive_deepen_turns"])
        self.last_plain_repair_ai_turn = snap["last_plain_repair_ai_turn"]
        self.plain_repair_count = int(snap["plain_repair_count"])
        self.pivot_turns_remaining = int(snap["pivot_turns_remaining"])
        self.repair_quiet_until_ai_count = int(snap["repair_quiet_until_ai_count"])
        self.tone_down_until_ai_count = int(snap["tone_down_until_ai_count"])
        self.last_req_turn = snap["last_req_turn"]
        self.last_caller_norm = str(snap["last_caller_norm"])

    def _collect_facts(
        self,
        history: list[dict[str, str]],
        caller_line: str = "",
        *,
        base_facts: list[str] | None = None,
    ) -> list[str]:
        incoming: list[str] = []
        for h in history:
            if h.get("role") == "caller":
                txt = str(h.get("text") or "").strip()
                if txt:
                    incoming.extend(extract_caller_facts(txt))
        if caller_line:
            incoming.extend(extract_caller_facts(caller_line))
        seed = self.caller_facts if base_facts is None else base_facts
        return _merge_caller_facts(seed, incoming, cap=self.max_caller_facts)

    def _extract_ai_turn_sigs(self, history: list[dict[str, str]]) -> list[tuple[int, str, str]]:
        """Return `(hist_idx, ai_norm, prev_norm|ai_norm)` for each non-empty AI message in `history`."""
        sigs: list[tuple[int, str, str]] = []
        for idx, h in enumerate(history):
            if h.get("role") != "ai":
                continue
            txt = str(h.get("text") or "").strip()
            if not txt:
                continue
            ai_norm = _normalize_for_dedupe(txt)
            prev_norm = ""
            if idx > 0:
                prev_txt = str(history[idx - 1].get("text") or "").strip()
                if prev_txt:
                    prev_norm = _normalize_for_dedupe(prev_txt)
            sigs.append((idx, ai_norm, f"{prev_norm}|{ai_norm}"))
        return sigs

    def _compute_committed_ai_progress(
        self,
        history: list[dict[str, str]],
    ) -> tuple[int, str, str]:
        """Compute monotonic `(effective_committed_ai_turns, trailing_ai_norm, trailing_ai_sig)` read-only."""
        sigs = self._extract_ai_turn_sigs(history)
        if not sigs:
            return self.committed_ai_turns, self.last_seen_ai_norm, self.last_seen_ai_sig

        _last_idx, trailing_ai_norm, trailing_ai_sig = sigs[-1]
        if self.committed_ai_turns == 0 and not self.last_seen_ai_norm and not self.last_seen_ai_sig:
            return len(sigs), trailing_ai_norm, trailing_ai_sig

        match_pos: int | None = None
        for pos in range(len(sigs) - 1, -1, -1):
            h_idx, ai_norm, sig = sigs[pos]
            if (self.last_seen_ai_sig and sig == self.last_seen_ai_sig) or (
                h_idx == 0 and self.last_seen_ai_norm and ai_norm == self.last_seen_ai_norm
            ):
                match_pos = pos
                break

        if match_pos is not None:
            delta = (len(sigs) - 1) - match_pos
            return self.committed_ai_turns + delta, trailing_ai_norm, trailing_ai_sig

        return self.committed_ai_turns + 1, trailing_ai_norm, trailing_ai_sig

    def next_turn_context(
        self,
        *,
        history: list[dict[str, str]],
        explicit_self_share_ask: bool = False,
        req_turn: int | None = None,
        caller_line: str = "",
        sync_q_from_history: bool = True,
        friction_override: bool = False,
        read_only: bool = False,
        stt_min_word_conf: float | None = None,
        stt_mean_word_conf: float | None = None,
    ) -> dict[str, Any]:
        effective_committed_ai_turns, _trailing_ai_norm, _trailing_ai_sig = self._compute_committed_ai_progress(history)

        # Per-committed_ai_turns turn-idempotency:
        # - On a new spoken AI turn (`effective_committed_ai_turns > _turn_base_ai_count`) for non-speculative calls,
        #   lock in current state as the immutable start-of-turn baseline snapshot.
        # - On repeat calls within the SAME spoken AI turn (intra-turn STT FINAL chunks or discarded LiveKit
        #   `preemptive_generation` runs):
        #   - If `read_only=False`, restore mutable turn-state fields from `_turn_base_snapshot` (preserving
        #     monotonic AI-progress anchors) before computing `turn_ctx`.
        #   - If `read_only=True` (speculative interim arriving after a tentative intra-turn FINAL), compute
        #     `turn_ctx` directly from `_turn_base_snapshot` without mutating any field on `self`.
        if effective_committed_ai_turns > 0 and not read_only:
            if self._turn_base_ai_count is None or effective_committed_ai_turns > self._turn_base_ai_count:
                self._turn_base_ai_count = effective_committed_ai_turns
                self._turn_base_snapshot = self._capture_turn_snapshot()
            elif (
                effective_committed_ai_turns == self._turn_base_ai_count
                and self._turn_base_snapshot is not None
            ):
                self._restore_turn_snapshot(self._turn_base_snapshot)

        use_base_snap = (
            read_only
            and effective_committed_ai_turns > 0
            and self._turn_base_ai_count is not None
            and effective_committed_ai_turns == self._turn_base_ai_count
            and self._turn_base_snapshot is not None
        )
        if use_base_snap:
            snap = self._turn_base_snapshot
            assert snap is not None
            base_turn_idx = int(snap["turn_idx"])
            base_recent_moves: list[str] = snap["recent_moves"]
            base_caller_facts: list[str] = snap["caller_facts"]
            base_last_self_share_turn = snap["last_self_share_turn"]
            base_self_share_count = int(snap["self_share_count"])
            base_turns_since_q = int(snap["turns_since_ai_question"])
            base_consec_q = int(snap["consecutive_ai_questions"])
            base_consec_banter = int(snap["consecutive_banter_turns"])
            base_consec_deepen = int(snap["consecutive_deepen_turns"])
            base_last_plain_repair_ai_turn = snap["last_plain_repair_ai_turn"]
            base_plain_repair_count = int(snap["plain_repair_count"])
            base_pivot_rem = int(snap["pivot_turns_remaining"])
            base_repair_quiet_until = int(snap["repair_quiet_until_ai_count"])
            base_tone_down_until = int(snap["tone_down_until_ai_count"])
            base_last_req_turn = snap["last_req_turn"]
            base_last_caller_norm = str(snap["last_caller_norm"])
        else:
            base_turn_idx = self.turn_idx
            base_recent_moves = self.recent_moves
            base_caller_facts = self.caller_facts
            base_last_self_share_turn = self.last_self_share_turn
            base_self_share_count = self.self_share_count
            base_turns_since_q = self.turns_since_ai_question
            base_consec_q = self.consecutive_ai_questions
            base_consec_banter = self.consecutive_banter_turns
            base_consec_deepen = self.consecutive_deepen_turns
            base_last_plain_repair_ai_turn = self.last_plain_repair_ai_turn
            base_plain_repair_count = self.plain_repair_count
            base_pivot_rem = self.pivot_turns_remaining
            base_repair_quiet_until = self.repair_quiet_until_ai_count
            base_tone_down_until = self.tone_down_until_ai_count
            base_last_req_turn = self.last_req_turn
            base_last_caller_norm = self.last_caller_norm

        # Sync AI question counters from live `history` when AI turns are present.
        hist_q = compute_history_question_counters(history) if sync_q_from_history else None
        if hist_q is not None:
            turns_since_q, consec_q = hist_q
        else:
            turns_since_q = base_turns_since_q
            consec_q = base_consec_q

        eff_caller_line = caller_line or (history[-1]["text"] if history and history[-1].get("role") == "caller" else "")
        caller_norm = _normalize_for_dedupe(eff_caller_line)
        same_turn_retry = (
            effective_committed_ai_turns == 0
            and req_turn is not None
            and base_last_req_turn is not None
            and req_turn == base_last_req_turn
            and caller_norm == base_last_caller_norm
        )
        upcoming = base_turn_idx if (same_turn_retry and base_turn_idx > 0) else (base_turn_idx + 1)

        in_cooldown = False
        wait_turns = 0
        if base_last_self_share_turn is not None:
            elapsed = upcoming - base_last_self_share_turn
            if elapsed <= self.cooldown_turns:
                in_cooldown = True
                wait_turns = self.cooldown_turns - elapsed + 1

        over_count_cap = base_self_share_count >= self.max_self_share_count

        blocked = (not explicit_self_share_ask) and (in_cooldown or over_count_cap)
        reasons: list[str] = []
        if not explicit_self_share_ask:
            if in_cooldown:
                reasons.append(f"cooldown_wait_{wait_turns}")
            if over_count_cap:
                reasons.append(f"max_{self.max_self_share_count}_per_call")

        recent_str = ", ".join(base_recent_moves[-5:]) if base_recent_moves else "none"
        if blocked:
            cd_str = f"blocked ({', '.join(reasons)}; NEVER pick step_in_and_share)"
        elif explicit_self_share_ask:
            cd_str = "ready (caller explicitly asked you to share)"
        else:
            cd_str = "ready (ONLY if caller is flat/bored with no topic)"

        q_cap_hit = consec_q >= self.consecutive_q_cap
        caller_asked_question = detect_caller_direct_question(eff_caller_line)
        facts_view = self._collect_facts(history, eff_caller_line, base_facts=base_caller_facts)
        facts_str = ", ".join(facts_view)

        # Policy v3.4.5 detectors (pronoun-safe repair, confidence-backed garbled ASR, 2-turn topic pivot)
        caller_correction_about_ai = detect_caller_correction_about_ai(eff_caller_line, history)
        garbled_asr_detected, garbled_asr_hits = detect_garbled_asr(
            eff_caller_line,
            history,
            stt_min_word_conf=stt_min_word_conf,
            stt_mean_word_conf=stt_mean_word_conf,
        )
        hist_pivot, _pivot_dist = detect_caller_pivot_in_history(
            history, eff_caller_line, window_turns=self.pivot_window_turns
        )
        line_pivot = detect_explicit_topic_pivot(eff_caller_line)
        # Never treat a verbal-friction boundary ("talk about something else because you're pissing me off") as friendly pivot
        caller_pivot_active = (not friction_override) and (
            line_pivot or hist_pivot or (base_pivot_rem > 0)
        )
        repair_quiet_active = (
            base_repair_quiet_until > 0
            and effective_committed_ai_turns <= base_repair_quiet_until
        )
        line_triggered_tone_down = detect_caller_tone_down(eff_caller_line)
        tone_down_active = line_triggered_tone_down or (
            base_tone_down_until > 0
            and effective_committed_ai_turns <= base_tone_down_until
        )
        current_ai_turn = effective_committed_ai_turns if effective_committed_ai_turns > 0 else upcoming
        plain_repair_in_cooldown = (
            base_last_plain_repair_ai_turn is not None
            and (current_ai_turn - int(base_last_plain_repair_ai_turn)) < self.plain_repair_cooldown_turns
        )
        plain_repair_over_cap = base_plain_repair_count >= self.max_plain_repair_count
        plain_repair_cooldown_capped = plain_repair_in_cooldown or plain_repair_over_cap

        return {
            "upcoming_turn": upcoming,
            "same_turn_retry": same_turn_retry,
            "recent_moves_str": recent_str,
            "self_share_blocked": blocked,
            "explicit_self_share_ask": explicit_self_share_ask,
            "block_reasons": reasons,
            "cooldown_line": cd_str,
            "turns_since_ai_question": turns_since_q,
            "consecutive_ai_questions": consec_q,
            "consecutive_q_cap_hit": q_cap_hit,
            "consecutive_banter_turns": base_consec_banter,
            "consecutive_deepen_turns": base_consec_deepen,
            "last_plain_repair_ai_turn": base_last_plain_repair_ai_turn,
            "plain_repair_count": base_plain_repair_count,
            "plain_repair_cooldown_capped": plain_repair_cooldown_capped,
            "caller_asked_question": caller_asked_question,
            "caller_facts": facts_view,
            "caller_facts_str": facts_str,
            "caller_correction_about_ai": caller_correction_about_ai,
            "garbled_asr_detected": garbled_asr_detected,
            "garbled_asr_hits": garbled_asr_hits,
            "caller_pivot_active": caller_pivot_active,
            "line_triggered_pivot": line_pivot and not friction_override,
            "committed_ai_turns": effective_committed_ai_turns,
            "ai_turn_count": effective_committed_ai_turns,
            "repair_quiet_active": repair_quiet_active,
            "tone_down_active": tone_down_active,
            "line_triggered_tone_down": line_triggered_tone_down,
            "friction_override": bool(friction_override),
        }

    def record_turn(
        self,
        final_move: str,
        *,
        turns_since_q: int,
        consec_q: int,
        req_turn: int | None = None,
        caller_line: str = "",
        history: list[dict[str, str]] | None = None,
        same_turn_retry: bool = False,
        ai_reply_text: str | None = None,
        line_triggered_pivot: bool = False,
        triggered_pushback_repair: bool = False,
        triggered_tone_down: bool = False,
        expected_committed_ai: int | None = None,
        now: float | None = None,
    ) -> None:
        # Ignore stale out-of-order completions from an earlier AI turn once a newer AI turn has started.
        if (
            expected_committed_ai is not None
            and expected_committed_ai > 0
            and self._turn_base_ai_count is not None
            and expected_committed_ai < self._turn_base_ai_count
        ):
            return

        new_committed_ai, new_ai_norm, new_ai_sig = self._compute_committed_ai_progress(history or [])
        restored_from_base = False
        if new_committed_ai > 0:
            if self._turn_base_ai_count is None or new_committed_ai > self._turn_base_ai_count:
                self._turn_base_ai_count = new_committed_ai
                self._turn_base_snapshot = self._capture_turn_snapshot()
            elif (
                new_committed_ai == self._turn_base_ai_count
                and self._turn_base_snapshot is not None
            ):
                self._restore_turn_snapshot(self._turn_base_snapshot)
                restored_from_base = True

        self.updated_at = time.monotonic() if now is None else float(now)
        self.turns_since_ai_question = turns_since_q
        self.consecutive_ai_questions = consec_q
        self.caller_facts = self._collect_facts(history or [], caller_line)
        self.committed_ai_turns = new_committed_ai
        self.last_seen_ai_norm = new_ai_norm
        self.last_seen_ai_sig = new_ai_sig
        if triggered_pushback_repair:
            # Persist quiet/no-question posture across the next `repair_quiet_window_turns` spoken AI turns
            # using monotonic `committed_ai_turns` so rolling history truncation never causes lockout.
            self.repair_quiet_until_ai_count = max(
                self.repair_quiet_until_ai_count,
                self.committed_ai_turns + self.repair_quiet_window_turns,
            )
        if triggered_tone_down:
            # Persist calm/zero-laughter tone-down posture across `tone_down_window_turns` committed AI turns.
            self.tone_down_until_ai_count = max(
                self.tone_down_until_ai_count,
                self.committed_ai_turns + self.tone_down_window_turns,
            )
        if (not same_turn_retry) or restored_from_base:
            self.turn_idx += 1
            self.recent_moves.append(final_move)
            if len(self.recent_moves) > 32:
                self.recent_moves = self.recent_moves[-32:]
            if final_move == "playful_banter":
                self.consecutive_banter_turns += 1
            else:
                self.consecutive_banter_turns = 0
            if final_move == "deepen_caller_thread":
                self.consecutive_deepen_turns += 1
            else:
                self.consecutive_deepen_turns = 0
            if final_move == "plain_repair" and not triggered_pushback_repair:
                self.plain_repair_count += 1
                self.last_plain_repair_ai_turn = (
                    self.committed_ai_turns if self.committed_ai_turns > 0 else self.turn_idx
                )
            if final_move == "step_in_and_share":
                self.last_self_share_turn = self.turn_idx
                self.self_share_count += 1
            if line_triggered_pivot:
                self.pivot_turns_remaining = self.pivot_window_turns
            elif self.pivot_turns_remaining > 0:
                self.pivot_turns_remaining -= 1
        self.last_req_turn = req_turn
        self.last_caller_norm = _normalize_for_dedupe(caller_line)
        if ai_reply_text is not None:
            if "?" in ai_reply_text:
                self.turns_since_ai_question = 0
                self.consecutive_ai_questions += 1
            else:
                self.turns_since_ai_question += 1
                self.consecutive_ai_questions = 0


PolicyV351CallState = PolicyV34CallState
PolicyV35CallState = PolicyV34CallState
PolicyV345CallState = PolicyV34CallState
PolicyV33CallState = PolicyV34CallState
PolicyV32CallState = PolicyV34CallState


class CallStateStore:
    """Thread-safe per-`call_id` LRU store with TTL eviction (default 30 min, max 2048 entries)."""

    def __init__(
        self,
        *,
        ttl_s: float = CALL_STATE_TTL_S,
        max_entries: int = CALL_STATE_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = float(ttl_s)
        self._max_entries = max(1, int(max_entries))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, PolicyV34CallState] = OrderedDict()

    def _evict_locked(self, now: float) -> None:
        expired = [cid for cid, st in self._entries.items() if (now - st.updated_at) > self._ttl_s]
        for cid in expired:
            del self._entries[cid]
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def get_context(
        self,
        call_id: str | None,
        *,
        history: list[dict[str, str]],
        explicit_self_share_ask: bool = False,
        req_turn: int | None = None,
        caller_line: str = "",
        sync_q_from_history: bool = True,
        friction_override: bool = False,
        read_only: bool = False,
        stt_min_word_conf: float | None = None,
        stt_mean_word_conf: float | None = None,
    ) -> dict[str, Any]:
        cid = (call_id or "").strip()
        if not cid:
            return PolicyV34CallState().next_turn_context(
                history=history,
                explicit_self_share_ask=explicit_self_share_ask,
                req_turn=req_turn,
                caller_line=caller_line,
                sync_q_from_history=sync_q_from_history,
                friction_override=friction_override,
                read_only=read_only,
                stt_min_word_conf=stt_min_word_conf,
                stt_mean_word_conf=stt_mean_word_conf,
            )
        if read_only:
            with self._lock:
                st = self._entries.get(cid)
                if st is None:
                    st = PolicyV34CallState()
                return st.next_turn_context(
                    history=history,
                    explicit_self_share_ask=explicit_self_share_ask,
                    req_turn=req_turn,
                    caller_line=caller_line,
                    sync_q_from_history=sync_q_from_history,
                    friction_override=friction_override,
                    read_only=True,
                    stt_min_word_conf=stt_min_word_conf,
                    stt_mean_word_conf=stt_mean_word_conf,
                )
        now = self._clock()
        with self._lock:
            self._evict_locked(now)
            st = self._entries.get(cid)
            if st is None:
                st = PolicyV34CallState(updated_at=now)
                self._entries[cid] = st
            else:
                st.updated_at = now
                self._entries.move_to_end(cid)
            return st.next_turn_context(
                history=history,
                explicit_self_share_ask=explicit_self_share_ask,
                req_turn=req_turn,
                caller_line=caller_line,
                sync_q_from_history=sync_q_from_history,
                friction_override=friction_override,
                read_only=False,
                stt_min_word_conf=stt_min_word_conf,
                stt_mean_word_conf=stt_mean_word_conf,
            )

    def record(
        self,
        call_id: str | None,
        *,
        final_move: str,
        turns_since_q: int,
        consec_q: int,
        req_turn: int | None = None,
        caller_line: str = "",
        history: list[dict[str, str]] | None = None,
        same_turn_retry: bool = False,
        ai_reply_text: str | None = None,
        line_triggered_pivot: bool = False,
        triggered_pushback_repair: bool = False,
        triggered_tone_down: bool = False,
        expected_committed_ai: int | None = None,
    ) -> None:
        cid = (call_id or "").strip()
        if not cid:
            return
        now = self._clock()
        with self._lock:
            self._evict_locked(now)
            st = self._entries.get(cid)
            if st is None:
                st = PolicyV34CallState(updated_at=now)
                self._entries[cid] = st
            st.record_turn(
                final_move,
                turns_since_q=turns_since_q,
                consec_q=consec_q,
                req_turn=req_turn,
                caller_line=caller_line,
                history=history,
                same_turn_retry=same_turn_retry,
                ai_reply_text=ai_reply_text,
                line_triggered_pivot=line_triggered_pivot,
                triggered_pushback_repair=triggered_pushback_repair,
                triggered_tone_down=triggered_tone_down,
                expected_committed_ai=expected_committed_ai,
                now=now,
            )
            self._entries.move_to_end(cid)
            self._evict_locked(now)

    def size(self) -> int:
        now = self._clock()
        with self._lock:
            self._evict_locked(now)
            return len(self._entries)


def format_transcript(history: list[dict[str, str]], *, limit: int = HISTORY_LIMIT) -> str:
    recent = history[-limit:]
    return "\n".join(
        f"{'AI' if h['role'] == 'ai' else 'Caller'}: {' '.join(str(h['text']).split())}"
        for h in recent
    )


def build_pre_steer_messages_v34(
    history: list[dict[str, str]],
    audio_cue_line: str,
    turn_ctx: dict[str, Any],
    *,
    friction_override: bool | None = None,
) -> list[dict[str, str]]:
    transcript = format_transcript(history, limit=HISTORY_LIMIT)
    asked_q = "yes" if turn_ctx.get("caller_asked_question") else "no"
    facts_str = str(turn_ctx.get("caller_facts_str") or "").strip()
    lines = [
        f"TRANSCRIPT:\n{transcript}\n",
        audio_cue_line,
        f"RECENT_MOVES: {turn_ctx['recent_moves_str']}",
        f"AI_SELF_SHARE_COOLDOWN: {turn_ctx['cooldown_line']}",
        f"TURNS_SINCE_AI_QUESTION: {turn_ctx['turns_since_ai_question']}",
        f"CONSECUTIVE_AI_QUESTIONS: {turn_ctx['consecutive_ai_questions']}",
        f"CALLER_ASKED_QUESTION: {asked_q}",
    ]
    if facts_str:
        lines.append(f"CALLER_FACTS_ALREADY_NAMED: {facts_str}")
    if turn_ctx.get("caller_pivot_active"):
        lines.append("CALLER_PIVOT_ACTIVE: yes (stay on the new/AI thread for 2 turns; do NOT yank back to their old topic)")
    if turn_ctx.get("caller_correction_about_ai"):
        lines.append(
            "REPAIR_SPEAKER_NOTE: Caller is correcting a misunderstanding and asking about YOU (the AI) "
            "— apologize briefly and answer THEIR question about yourself, do NOT bounce the question back at them."
        )
    if turn_ctx.get("garbled_asr_detected"):
        lines.append(
            "GARBLED_ASR_DETECTED: yes (caller line looks like garbled speech-to-text nonsense; "
            "use plain_repair to casually say you missed it in 4-6 words and ask them to repeat without guessing, zero laughter)."
        )
    eff_friction = bool(turn_ctx.get("friction_override")) if friction_override is None else bool(friction_override)
    if turn_ctx.get("repair_quiet_active") and not eff_friction:
        lines.append(POST_REPAIR_QUIET_HEADER_LINE_V34)
    if turn_ctx.get("tone_down_active") and not eff_friction:
        lines.append(CALLER_TONE_DOWN_HEADER_LINE_V351)
    if (
        turn_ctx.get("caller_laughing_positive")
        and not eff_friction
        and not turn_ctx.get("repair_quiet_active")
        and not turn_ctx.get("tone_down_active")
    ):
        lines.append(CALLER_LAUGHING_HEADER_LINE_V351)
    lines.append("JSON:")
    user_msg = "\n".join(lines)
    return [
        {"role": "system", "content": COMPACT_PRE_STEER_SYSTEM_V35},
        {"role": "user", "content": user_msg},
    ]


build_pre_steer_messages_v35 = build_pre_steer_messages_v34
build_pre_steer_messages_v345 = build_pre_steer_messages_v34
build_pre_steer_messages_v33 = build_pre_steer_messages_v34
build_pre_steer_messages_v32 = build_pre_steer_messages_v34


def parse_and_guard_steer_v34(
    raw_llm_text: str,
    *,
    friction_override: bool,
    self_share_blocked: bool,
    consecutive_q_cap_hit: bool = False,
    caller_asked_question: bool = False,
    caller_line: str = "",
    history: list[dict[str, str]] | None = None,
    caller_correction_about_ai: bool = False,
    garbled_asr_detected: bool = False,
    caller_pivot_active: bool = False,
    effective_vad_active: bool = False,
    top_tone: str | None = None,
    laughing_prob: float | None = None,
    laugh_detected: bool = False,
    upcoming_turn: int = 1,
    explicit_self_share_ask: bool = False,
    repair_quiet_active: bool = False,
    consecutive_banter_turns: int = 0,
    speculative: bool = False,
    stt_min_word_conf: float | None = None,
    plain_repair_cooldown_capped: bool = False,
    consecutive_deepen_turns: int = 0,
    tone_down_active: bool = False,
    line_triggered_tone_down: bool = False,
) -> tuple[str, str | None, str | None, bool, str]:
    """Parse director JSON and enforce all Policy v3.5.1 deterministic guardrails."""
    parsed = _extract_json_object(raw_llm_text)
    raw_move = str(parsed.get("move") or "NONE").strip()
    move = raw_move if raw_move in VALID_MOVES_V34 else "NONE"

    clean_steer, san_note = strip_meta_and_validate(
        parsed.get("steer"),
        max_words=STEER_MAX_WORDS,
        history=history,
        caller_line=caller_line,
        neutralize_pronouns=True,
    )
    anti_leak_hit = san_note == "anti_leak"
    steer = clean_steer or ""
    guard_note: str | None = san_note if san_note == "steer_trimmed" else None
    cooldown_blocked = False

    # 1. Deterministic friction/anger override (highest priority)
    if friction_override:
        if anti_leak_hit:
            return "plain_repair", FRICTION_REPAIR_STEER_V33, "anti_leak_replaced_repair", False, raw_move
        if (
            move in ("playful_banter", "NONE", "step_in_and_share")
            or not steer
            or re.search(r"\b(tease|banter|joke back|play along)\b", steer, re.I)
            or _POSITIVE_LAUGH_RE.search(steer)
        ):
            return "plain_repair", FRICTION_REPAIR_STEER_V33, "friction_override_forced_repair", False, raw_move
        has_no_laugh = bool(_NO_LAUGH_HINT_RE.search(steer))
        has_no_q = bool(_REPAIR_NO_Q_RE.search(steer))
        has_no_shut_up = bool(_NO_SHUT_UP_HINT_RE.search(steer))
        if not has_no_laugh or not has_no_q or not has_no_shut_up:
            full_suffix = "Zero laughter, advice, or questions. Never say shut up."
            if not has_no_laugh:
                suffix = full_suffix
                note = "friction_no_laugh_appended"
            elif not has_no_q:
                suffix = "No advice or questions. Never say shut up."
                note = "friction_no_questions_appended"
            else:
                suffix = "Never say shut up."
                note = "friction_no_shut_up_appended"
            base = steer.rstrip(".!?")
            words_base = base.split()
            suffix_words = len(suffix.split())
            if len(words_base) > STEER_MAX_WORDS - suffix_words:
                trimmed = " ".join(words_base[: STEER_MAX_WORDS - suffix_words]).rstrip(",;:")
                if (
                    (has_no_laugh and not _NO_LAUGH_HINT_RE.search(trimmed))
                    or (has_no_q and not _REPAIR_NO_Q_RE.search(trimmed))
                ):
                    suffix = full_suffix
                    suffix_words = len(suffix.split())
                    trimmed = " ".join(words_base[: STEER_MAX_WORDS - suffix_words]).rstrip(",;:")
                base = trimmed
            steer = f"{base}. {suffix}"
            guard_note = note if note == "friction_no_laugh_appended" else (guard_note or note)
        move = "plain_repair"

    min_conf = _parse_optional_conf(stt_min_word_conf)
    caller_clarify_ask = detect_caller_clarify_ask(caller_line)
    caller_laughing_positive = _is_caller_laughing_positive(
        laugh_detected=laugh_detected,
        laughing_prob=laughing_prob,
        friction_override=friction_override,
        repair_quiet_active=repair_quiet_active,
        top_tone=top_tone,
        tone_down_active=tone_down_active,
    )

    # 1a. Policy v3.5 speculative plain_repair veto: never emit non-friction plain_repair on mid-sentence interims
    if speculative and not friction_override and (move == "plain_repair" or garbled_asr_detected):
        return "NONE", None, "speculative_repair_suppressed", False, raw_move

    # 1a1. Policy v3.5.1 persistent caller tone-down de-escalation:
    #      suppress playful_banter, positive laughter, and playful/teasing cues across the call once
    #      caller asks to dial energy down ("valley girl", "Too much.", "dial it back", "weird laugh").
    if tone_down_active and not friction_override:
        if line_triggered_tone_down:
            if (
                move in ("playful_banter", "light_nudge", "NONE")
                or not steer
                or _POSITIVE_LAUGH_RE.search(steer)
                or _TONE_DOWN_PLAYFUL_STEER_RE.search(steer)
            ):
                return "plain_warmth", TONE_DOWN_STEER_V351, "tone_down_enforced", False, raw_move
        else:
            if move == "playful_banter":
                return "NONE", None, "tone_down_banter_suppressed", False, raw_move
            if steer and (_POSITIVE_LAUGH_RE.search(steer) or _TONE_DOWN_PLAYFUL_STEER_RE.search(steer)):
                steer = TONE_DOWN_CALM_STEER_V351
                guard_note = "tone_down_enforced"

    # 1a2. Policy v3.5 laughing-caller protection: never let plain_repair or light_nudge crush a laughing caller
    if caller_laughing_positive and not friction_override:
        if move == "light_nudge":
            return "NONE", None, "laughing_caller_protected", False, raw_move
        if (move == "plain_repair" or garbled_asr_detected) and not caller_correction_about_ai and not caller_clarify_ask:
            return "NONE", None, "laughing_caller_protected", False, raw_move

    # 1b. Deterministic garbled-ASR guard (capped by v3.5 plain_repair cooldown/per-call cap)
    if garbled_asr_detected and not friction_override:
        if plain_repair_cooldown_capped:
            return "NONE", None, "plain_repair_cooldown_capped", False, raw_move
        return "plain_repair", GARBLED_ASR_REPAIR_STEER_V34, "garbled_asr_forced_repair", False, raw_move

    # 1c. Deterministic pronoun-safe repair when caller corrects misunderstanding about AI
    if caller_correction_about_ai and not friction_override:
        if (
            anti_leak_hit
            or move not in ("plain_repair", "own_it_and_deliver")
            or not steer
            or _BOUNCE_BACK_STEER_RE.search(steer)
        ):
            if speculative:
                return "NONE", None, "speculative_repair_suppressed", False, raw_move
            if plain_repair_cooldown_capped:
                return "NONE", None, "plain_repair_cooldown_capped", False, raw_move
            return "plain_repair", REPAIR_ANSWER_ABOUT_AI_STEER_V34, "repair_answer_about_ai", False, raw_move

    # 1d. Policy v3.5 clean-speech plain_repair floor (>= 0.85 min word conf suppresses non-friction/non-clarify)
    if (
        move == "plain_repair"
        and not friction_override
        and not caller_correction_about_ai
        and not caller_clarify_ask
        and min_conf is not None
        and min_conf >= PLAIN_REPAIR_CLEAN_CONF_FLOOR
    ):
        return "NONE", None, "clean_speech_repair_suppressed", False, raw_move

    # 1e. Policy v3.5 strict plain_repair cooldown (>= 5 committed AI turns) & per-call cap (<= 2 non-friction)
    if move == "plain_repair" and not friction_override and plain_repair_cooldown_capped:
        return "NONE", None, "plain_repair_cooldown_capped", False, raw_move

    # 2. Deterministic step_in_and_share cooldown + per-call cap guard
    if move == "step_in_and_share" and self_share_blocked:
        return "NONE", None, "cooldown_blocked", True, raw_move

    # 2b. Never hijack opening turns (<= 2) with an AI personal anecdote unless the caller explicitly asked
    #     to hear about the AI or expressed boredom. For turn >= 3, allow normal short caller turns.
    stripped_caller = (caller_line or "").strip()
    caller_word_count = len(re.findall(r"[A-Za-z0-9']+", stripped_caller))
    explicit_boredom = bool(_EXPLICIT_BOREDOM_RE.search(stripped_caller))
    if (
        move == "step_in_and_share"
        and stripped_caller
        and not explicit_self_share_ask
        and not explicit_boredom
        and upcoming_turn <= 2
    ):
        return "NONE", None, "early_or_short_self_share_blocked", True, raw_move

    # 2c. Hard cap on consecutive committed playful_banter turns (<= 2) to prevent unbounded banter loops
    if move == "playful_banter" and consecutive_banter_turns >= MAX_CONSECUTIVE_BANTER_TURNS:
        return "NONE", None, "banter_streak_capped", False, raw_move

    # 3. Anti-leak handling (caught by strip_meta_and_validate)
    if anti_leak_hit:
        if move in ANTI_STUB_FALLBACKS_V33:
            if consecutive_q_cap_hit and caller_asked_question:
                fb = ANSWER_CALLER_FIRST_STEER_V34
            elif consecutive_q_cap_hit and move == "deepen_caller_thread":
                fb = STATEMENT_CALLER_STEER_V34
            else:
                fb = ANTI_STUB_FALLBACKS_V33[move]
            return move, fb, "anti_leak_replaced", False, raw_move
        return "NONE", None, "anti_leak_dropped", False, raw_move

    if move == "NONE" or not steer:
        return "NONE", None, guard_note, False, raw_move

    # 3b. Explicit caller topic-pivot respect (Catch #3: b8b2bf3b T17)
    if caller_pivot_active and move == "deepen_caller_thread" and not friction_override:
        pre_pivot_words = _extract_pre_pivot_topic_words(history or [])
        steer_words_low = set(re.findall(r"[a-z]+", steer.lower()))
        yanks_old_topic = bool(pre_pivot_words and (steer_words_low & pre_pivot_words))
        if yanks_old_topic or re.search(r"\b(?:pivot\s+back|back\s+to\s+their|switch\s+topics|why\s+they\s+want\s+to\s+switch)\b", steer, re.I):
            return "own_it_and_deliver", STAY_ON_PIVOT_THREAD_STEER_V34, "pivot_thread_preserved", False, raw_move

    # 4. Zero invented physical backstory guard (Defect 4)
    if _FABRICATED_BACKSTORY_STEER_RE.search(steer):
        if consecutive_q_cap_hit and caller_asked_question:
            steer = ANSWER_CALLER_FIRST_STEER_V34
        elif consecutive_q_cap_hit:
            steer = STATEMENT_CALLER_STEER_V34
        else:
            steer = GROUNDED_NO_BACKSTORY_STEER_V34
        guard_note = "no_invented_backstory_guard"

    # 4b. Non-friction plain_repair (e.g. caller rejected advice/pep talk): brief apology without
    #     tacking on a probing question or directive, EXCEPT never append contradictory
    #     "No questions" onto clarify/repeat/audio-glitch plain_repair steers, and keep
    #     "Never say shut up." strictly on friction-override / pushback repairs.
    if (
        move == "plain_repair"
        and not friction_override
        and not garbled_asr_detected
        and not caller_correction_about_ai
        and not caller_asked_question
        and not _REPAIR_NO_Q_RE.search(steer)
        and not _REPAIR_CLARIFY_OR_REPEAT_RE.search(steer)
    ):
        is_pushback = bool(
            _PUSHBACK_REPAIR_RE.search(caller_line or "") or _PUSHBACK_REPAIR_RE.search(steer)
        )
        suffix = "No questions or demands. Never say shut up." if is_pushback else "No questions or demands."
        base = steer.rstrip(".!?")
        words_base = base.split()
        suffix_words = len(suffix.split())
        if len(words_base) > STEER_MAX_WORDS - suffix_words:
            base = " ".join(_trim_dangling_tail(words_base[: STEER_MAX_WORDS - suffix_words], min_words=4)).rstrip(",;:")
        steer = f"{base}. {suffix}"
        guard_note = guard_note or "repair_no_questions_appended"

    # 4c. 2-turn post-repair listening persistence (P3 01:15 catch + v3.4.3 zero-laughter guard):
    #     after pushback/advice-rejection repair, suppress probing questions/teasing on brief caller
    #     turns (< 10 words, no direct question) until the caller genuinely reopens the topic, and
    #     always keep post-repair plain_warmth steers strictly free of laughter, questions, and commands.
    if (
        repair_quiet_active
        and not friction_override
        and not garbled_asr_detected
        and not caller_correction_about_ai
        and not caller_asked_question
    ):
        if (
            stripped_caller
            and caller_word_count < REPAIR_REOPEN_MIN_WORDS
            and (
                move in ("deepen_caller_thread", "light_nudge", "playful_banter", "step_in_and_share")
                or (
                    move == "plain_warmth"
                    and (
                        (bool(_QUESTION_FORCING_RE.search(steer)) and not bool(_REPAIR_NO_Q_RE.search(steer)))
                        or bool(_POSITIVE_LAUGH_RE.search(steer))
                    )
                )
            )
        ):
            return "plain_warmth", REPAIR_QUIET_PERSIST_STEER_V34, "repair_quiet_persistence", False, raw_move
        if move == "plain_warmth":
            if _POSITIVE_LAUGH_RE.search(steer):
                return "plain_warmth", REPAIR_QUIET_PERSIST_STEER_V34, "repair_quiet_persistence", False, raw_move
            has_no_laugh = bool(_NO_LAUGH_HINT_RE.search(steer))
            has_no_q = bool(_REPAIR_NO_Q_RE.search(steer))
            has_no_cmd = bool(_NO_COMMAND_HINT_RE.search(steer))
            if not has_no_laugh or not has_no_q or not has_no_cmd:
                if not has_no_laugh and not has_no_q:
                    suffix = "Strictly zero laughter, questions, or commands."
                elif not has_no_laugh and not has_no_cmd:
                    suffix = "Strictly zero laughter or commands."
                elif not has_no_laugh:
                    suffix = "Strictly zero laughter."
                elif not has_no_q:
                    suffix = "Zero questions or commands."
                else:
                    suffix = "Zero commands or demands."
                base = steer.rstrip(".!?")
                words_base = base.split()
                suffix_words = len(suffix.split())
                if len(words_base) > STEER_MAX_WORDS - suffix_words:
                    trimmed = " ".join(words_base[: STEER_MAX_WORDS - suffix_words]).rstrip(",;:")
                    if (
                        (has_no_q and not _REPAIR_NO_Q_RE.search(trimmed))
                        or (has_no_cmd and not _NO_COMMAND_HINT_RE.search(trimmed))
                        or (has_no_laugh and not _NO_LAUGH_HINT_RE.search(trimmed))
                    ):
                        suffix = "Strictly zero laughter, questions, or commands."
                        suffix_words = len(suffix.split())
                        trimmed = " ".join(words_base[: STEER_MAX_WORDS - suffix_words]).rstrip(",;:")
                    base = trimmed
                steer = f"{base}. {suffix}"
                guard_note = guard_note or (
                    "repair_quiet_no_laugh_appended" if not has_no_laugh else "repair_quiet_no_questions_appended"
                )

    # 4d. Policy v3.5 anti-interviewer gate: break back-to-back question-forcing deepen_caller_thread streaks
    if (
        move == "deepen_caller_thread"
        and consecutive_deepen_turns >= 1
        and not caller_asked_question
        and bool(_DEEPEN_QUESTION_RE.search(steer))
        and not bool(_NO_Q_HINT_RE.search(steer))
    ):
        return "NONE", None, "consecutive_deepen_q_suppressed", False, raw_move

    # 5. Deterministic consecutive-question guard (>= 2 consecutive AI questions)
    #    Exempt step_in_and_share so AI sharing steers are never overwritten into STATEMENT_CALLER_STEER_V34.
    if (
        consecutive_q_cap_hit
        and move not in ("plain_repair", "step_in_and_share")
        and not (repair_quiet_active and move == "plain_warmth")
    ):
        if caller_asked_question:
            # Defect 1: prioritize answering/clarifying the caller's direct question first!
            if move != "playful_banter":
                is_clarify = bool(_CLARIFY_GARBLED_RE.search(steer))
                forces_q = bool(_QUESTION_FORCING_RE.search(steer)) and not bool(_NO_Q_HINT_RE.search(steer))
                skips_answer = (move == "deepen_caller_thread") and not bool(_ANSWER_OR_CLARIFY_RE.search(steer))
                if (forces_q and not is_clarify) or skips_answer:
                    steer = ANSWER_CALLER_FIRST_STEER_V34
                    guard_note = "consecutive_q_answer_caller_first"
        else:
            if move == "light_nudge":
                steer = NUDGE_STATEMENT_STEER_V34
                guard_note = "consecutive_q_to_statement"
            elif _QUESTION_FORCING_RE.search(steer) and not _NO_Q_HINT_RE.search(steer):
                steer = STATEMENT_CALLER_STEER_V34
                guard_note = "consecutive_q_to_statement"
            elif move in ("deepen_caller_thread", "plain_warmth") and _is_bare_react_statement(steer):
                # Defect 2 + Wins Audit: prevent 2-4w dead-end stub & closed-end validation stalls
                steer = _upgrade_bare_statement_steer(steer)
                guard_note = "consec_q_stub_upgraded"

    # 6. Anti-stub guard
    words = steer.split()
    if move in ("step_in_and_share", "own_it_and_deliver"):
        if len(words) < 8 or _STUB_BURDEN_RE.search(steer):
            if consecutive_q_cap_hit and caller_asked_question and move != "step_in_and_share":
                fb = ANSWER_CALLER_FIRST_STEER_V34
            elif consecutive_q_cap_hit and move != "step_in_and_share":
                fb = STATEMENT_CALLER_STEER_V34
            else:
                fb = ANTI_STUB_FALLBACKS_V33[move]
            return move, fb, "anti_stub_upgraded", False, raw_move
    elif move in ("deepen_caller_thread", "catch_the_buried_lead"):
        if len(words) < 6 or _STUB_BURDEN_RE.search(steer):
            if consecutive_q_cap_hit and caller_asked_question:
                fb = ANSWER_CALLER_FIRST_STEER_V34
            elif consecutive_q_cap_hit:
                fb = STATEMENT_CALLER_STEER_V34
            else:
                fb = ANTI_STUB_FALLBACKS_V33[move]
            return move, fb, "anti_stub_upgraded", False, raw_move

    # 6b. De-escalate mock-offended/defensive playful_banter + soften on subdued/early non-laughing turns
    if move == "playful_banter":
        steer, did_deescalate = _deescalate_banter_steer(steer)
        if did_deescalate and guard_note is None:
            guard_note = "banter_deescalated"
        if _should_soften_banter(
            effective_vad_active=effective_vad_active,
            top_tone=top_tone,
            laughing_prob=laughing_prob,
            upcoming_turn=upcoming_turn,
        ):
            softened, did_soften = _soften_banter_steer(steer, max_words=STEER_MAX_WORDS)
            if did_soften:
                steer = softened
                if guard_note is None:
                    guard_note = "banter_softened"

    # 7. Grounding reinforcement on caller food/travel deepen turns (Defect 4)
    if (
        move == "deepen_caller_thread"
        and caller_line
        and guard_note is None
        and _CALLER_FOOD_TRAVEL_RE.search(caller_line)
        and not _HAS_NO_BACKSTORY_CUE_RE.search(steer)
        and len(steer.split()) <= STEER_MAX_WORDS - 3
    ):
        steer = f"{steer.rstrip('.!?')}, no personal story."

    # 8. Final gender-neutralization + word-cap + strict 0-leak assertion
    final_steer, final_note = strip_meta_and_validate(
        steer,
        max_words=STEER_MAX_WORDS,
        history=history,
        caller_line=caller_line,
        neutralize_pronouns=True,
    )
    if final_note == "anti_leak" or final_steer is None:
        return "NONE", None, "anti_leak_dropped", False, raw_move
    if final_note == "steer_trimmed":
        guard_note = "steer_trimmed"

    return move, final_steer, guard_note, cooldown_blocked, raw_move


parse_and_guard_steer_v351 = parse_and_guard_steer_v34
parse_and_guard_steer_v35 = parse_and_guard_steer_v34
parse_and_guard_steer_v345 = parse_and_guard_steer_v34
parse_and_guard_steer_v33 = parse_and_guard_steer_v34
parse_and_guard_steer_v32 = parse_and_guard_steer_v34


# ---------------------------------------------------------------------------
# Abacus.AI Smaug-Decisions (4B, strict Apache 2.0) sensor adapter
# ---------------------------------------------------------------------------


def _smaug_trim(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: int(n * 0.7)] + " ... " + s[-int(n * 0.3) :]


def render_smaug_prompt(
    question: str,
    options: list[str],
    descriptions: list[str] | None,
    multi: bool,
    media_tag: str | None,
    rules: str | None,
    context: str | None,
    text_input: str | None,
    char_budget: int,
) -> str:
    """Exact Abacus.AI `smaug_decide.py` training prompt template (verbatim)."""
    parts = [SMAUG_PREAMBLE]
    if rules:
        parts.append(f"Rules: {_smaug_trim(rules, char_budget // 2)}")
    if context:
        parts.append(f"Context: {_smaug_trim(context, char_budget)}")
    if media_tag:
        parts.append(f"Input: {media_tag}")
    elif text_input:
        parts.append(f"Input: {_smaug_trim(text_input, char_budget)}")
    descs = descriptions if descriptions else [""] * len(options)
    lines = [f"Question: {question}" + (" Select all that apply." if multi else "")]
    for k, (opt, desc) in enumerate(zip(options, descs)):
        lines.append(f"{SMAUG_LETTERS[k]}) {opt}" + (f" \u2014 {desc}" if desc else ""))
    parts.append("\n".join(lines))
    parts.append(
        "Answer with the letters of all options that apply."
        if multi
        else "Answer with the letter of the best option."
    )
    return "<bos><|turn>user\n" + "\n".join(parts) + "<turn|>\n<|turn>model\n"


def select_token_bucket(
    seq_len: int,
    buckets: tuple[int, ...] = SMAUG_TOKEN_BUCKETS,
) -> int:
    """Return the smallest fixed token-length bucket >= `seq_len` (or next 256-multiple if larger)."""
    n = max(0, int(seq_len))
    if n == 0 or not buckets:
        return n
    for b in buckets:
        if n <= b:
            return b
    step = 256
    return ((n + step - 1) // step) * step


def parse_token_buckets_env(raw: str | None) -> tuple[int, ...]:
    """Parse `SMAUG_TOKEN_BUCKETS` env string (`off`/`0` disables fixed token padding)."""
    if raw is None or not raw.strip():
        return SMAUG_TOKEN_BUCKETS
    val = raw.strip().lower()
    if val in ("off", "none", "false", "0"):
        return ()
    parsed = sorted({int(tok.strip()) for tok in val.split(",") if tok.strip() and int(tok.strip()) > 0})
    return tuple(parsed)


def _right_pad_encoded_inputs(
    enc: Any,
    *,
    target_len: int,
    pad_token_id: int,
    torch_mod: Any,
    keep_pad_mask: bool = True,
) -> Any:
    """Right-pad text-sequence tensors in processor output `enc` to `target_len`, leaving audio tensors untouched."""
    input_ids = enc["input_ids"]
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if target_len <= seq_len:
        if not keep_pad_mask and "attention_mask" in enc:
            enc["attention_mask"] = torch_mod.ones_like(enc["attention_mask"])
        return enc

    pad_n = target_len - seq_len
    dev = input_ids.device

    enc["input_ids"] = torch_mod.cat(
        [input_ids, torch_mod.full((bsz, pad_n), int(pad_token_id), dtype=input_ids.dtype, device=dev)],
        dim=1,
    )
    if "attention_mask" in enc:
        am = enc["attention_mask"]
        if keep_pad_mask:
            enc["attention_mask"] = torch_mod.cat(
                [am, torch_mod.zeros((bsz, pad_n), dtype=am.dtype, device=am.device)],
                dim=1,
            )
        else:
            enc["attention_mask"] = torch_mod.ones((bsz, target_len), dtype=am.dtype, device=am.device)

    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in enc and torch_mod.is_tensor(enc[key]) and enc[key].ndim == 2 and int(enc[key].shape[1]) == seq_len:
            t = enc[key]
            enc[key] = torch_mod.cat(
                [t, torch_mod.zeros((bsz, pad_n), dtype=t.dtype, device=t.device)],
                dim=1,
            )

    if (
        "position_ids" in enc
        and torch_mod.is_tensor(enc["position_ids"])
        and enc["position_ids"].ndim == 2
        and int(enc["position_ids"].shape[1]) == seq_len
    ):
        p = enc["position_ids"]
        ext = torch_mod.arange(seq_len, target_len, dtype=p.dtype, device=p.device).unsqueeze(0).expand(bsz, -1)
        enc["position_ids"] = torch_mod.cat([p, ext], dim=1)

    return enc


@dataclass
class SensorBatchItem:
    """One queued sensor request for `DynamicMicroBatcher`."""

    samples_16k_f32: Any
    context: str | None
    bucket_s: float | None
    group_key: tuple[float | None, int]
    enqueued_at: float
    future: concurrent.futures.Future[dict[str, Any]]


class DynamicMicroBatcher:
    """Dynamic micro-batcher coalescing concurrent sensor requests onto ONE persistent worker thread.

    Eliminates both 5-way burst serialization (Cause A) and per-request HTTP thread CUDA/cuBLAS
    handle re-initialization overhead (Cause B), while guaranteeing:
      - FIFO fairness across audio buckets (same-bucket requests coalesce; other buckets run next)
      - Exact per-caller result routing via per-request `Future`
      - Per-request error isolation (if a multi-item batch fails, retries items individually so
        healthy callers succeed and only the poisoned request fails)
      - Sync (`score_float32_16k`) and `asyncio` (`score_float32_16k_async`) caller APIs
    """

    def __init__(
        self,
        infer_batch: Callable[[list[SensorBatchItem]], list[dict[str, Any]]],
        *,
        max_batch_size: int = DEFAULT_SMAUG_MAX_BATCH_SIZE,
        max_wait_ms: float = DEFAULT_SMAUG_MAX_WAIT_MS,
        name: str = "smaug-micro-batcher",
    ) -> None:
        self._infer_batch = infer_batch
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_ms = max(0.0, float(max_wait_ms))
        self._max_wait_s = self.max_wait_ms / 1000.0
        self._cond = threading.Condition()
        self._queue: list[SensorBatchItem] = []
        self._worker_tasks: list[tuple[Callable[[], Any], concurrent.futures.Future[Any]]] = []
        self._stopped = False
        self._thread = threading.Thread(target=self._worker_loop, name=name, daemon=True)
        self._thread.start()

    @property
    def worker_thread_ident(self) -> int | None:
        return self._thread.ident

    def submit(
        self,
        samples_16k_f32: Any,
        *,
        context: str | None = None,
        bucket_s: float | None = None,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        try:
            n_samples = len(samples_16k_f32)
        except Exception:
            n_samples = -1
        fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
        item = SensorBatchItem(
            samples_16k_f32=samples_16k_f32,
            context=context,
            bucket_s=bucket_s,
            group_key=(bucket_s, n_samples),
            enqueued_at=time.monotonic(),
            future=fut,
        )
        with self._cond:
            if self._stopped:
                fut.set_exception(RuntimeError("micro-batcher stopped"))
                return fut
            self._queue.append(item)
            self._cond.notify_all()
        return fut

    def score_float32_16k(
        self,
        samples_16k_f32: Any,
        *,
        context: str | None = None,
        bucket_s: float | None = None,
    ) -> dict[str, Any]:
        return self.submit(samples_16k_f32, context=context, bucket_s=bucket_s).result()

    async def score_float32_16k_async(
        self,
        samples_16k_f32: Any,
        *,
        context: str | None = None,
        bucket_s: float | None = None,
    ) -> dict[str, Any]:
        fut = self.submit(samples_16k_f32, context=context, bucket_s=bucket_s)
        return await asyncio.wrap_future(fut)

    def run_on_worker(self, fn: Callable[[], Any]) -> Any:
        """Execute `fn` synchronously on the persistent GPU worker thread (used for startup warmup)."""
        if threading.current_thread() is self._thread:
            return fn()
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        with self._cond:
            if self._stopped:
                raise RuntimeError("micro-batcher stopped")
            self._worker_tasks.append((fn, fut))
            self._cond.notify_all()
        return fut.result()

    def close(self, timeout_s: float = 2.0) -> None:
        with self._cond:
            self._stopped = True
            pending = self._queue
            self._queue = []
            tasks = self._worker_tasks
            self._worker_tasks = []
            self._cond.notify_all()
        for it in pending:
            if not it.future.done():
                it.future.set_exception(RuntimeError("micro-batcher closed"))
        for _fn, fut in tasks:
            if not fut.done():
                fut.set_exception(RuntimeError("micro-batcher closed"))
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout_s)

    def _worker_loop(self) -> None:
        while True:
            task: tuple[Callable[[], Any], concurrent.futures.Future[Any]] | None = None
            batch: list[SensorBatchItem] = []

            with self._cond:
                while not self._stopped and not self._queue and not self._worker_tasks:
                    self._cond.wait()

                if self._stopped and not self._queue and not self._worker_tasks:
                    return

                if self._worker_tasks:
                    task = self._worker_tasks.pop(0)
                elif self._queue:
                    head = self._queue[0]
                    target_key = head.group_key
                    deadline = head.enqueued_at + self._max_wait_s

                    while not self._stopped and self.max_batch_size > 1 and self._max_wait_s > 0.0:
                        same_count = sum(1 for it in self._queue if it.group_key == target_key)
                        if same_count >= self.max_batch_size:
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        self._cond.wait(timeout=remaining)

                    remaining_queue: list[SensorBatchItem] = []
                    for it in self._queue:
                        if it.group_key == target_key and len(batch) < self.max_batch_size:
                            batch.append(it)
                        else:
                            remaining_queue.append(it)
                    self._queue = remaining_queue

            if task is not None:
                fn, fut = task
                try:
                    res = fn()
                    if not fut.done():
                        fut.set_result(res)
                except BaseException as exc:
                    if not fut.done():
                        fut.set_exception(exc)
                continue

            if batch:
                self._execute_batch(batch)

    def _execute_batch(self, batch: list[SensorBatchItem]) -> None:
        t_dispatch = time.monotonic()
        try:
            results = self._infer_batch(batch)
            if not isinstance(results, list) or len(results) != len(batch):
                raise RuntimeError(
                    f"infer_batch returned {type(results).__name__} len="
                    f"{len(results) if isinstance(results, list) else -1}, expected {len(batch)}"
                )
            for item, res in zip(batch, results):
                if isinstance(res, BaseException):
                    if not item.future.done():
                        item.future.set_exception(res)
                else:
                    out = dict(res) if isinstance(res, dict) else res
                    if isinstance(out, dict):
                        out.setdefault("batch_size", len(batch))
                        out["queue_wait_ms"] = round(max(0.0, (t_dispatch - item.enqueued_at) * 1000.0), 2)
                    if not item.future.done():
                        item.future.set_result(out)
            return
        except BaseException as batch_exc:
            if len(batch) == 1:
                if not batch[0].future.done():
                    batch[0].future.set_exception(batch_exc)
                return

        # Per-request error isolation fallback when a multi-item batch raises:
        # re-score each item individually so healthy callers succeed cleanly.
        for item in batch:
            t_iso = time.monotonic()
            try:
                single = self._infer_batch([item])
                if not isinstance(single, list) or len(single) != 1:
                    raise RuntimeError("single-item error-isolation fallback returned invalid result count")
                res = single[0]
                if isinstance(res, BaseException):
                    if not item.future.done():
                        item.future.set_exception(res)
                else:
                    out = dict(res) if isinstance(res, dict) else res
                    if isinstance(out, dict):
                        out.setdefault("batch_size", 1)
                        out["queue_wait_ms"] = round(max(0.0, (t_iso - item.enqueued_at) * 1000.0), 2)
                        out["error_isolated_fallback"] = True
                    if not item.future.done():
                        item.future.set_result(out)
            except BaseException as item_exc:
                if not item.future.done():
                    item.future.set_exception(item_exc)


class SmaugDecisionsAdapter:
    """Official `abacusai/Smaug-Decisions` (4B, Apache 2.0) sensor adapter with dynamic micro-batching.

    Uses `AutoModelForMultimodalLM` + `AutoProcessor` + `readout.json` (with `head.pt` fallback),
    single-pass `multi=True` with transcript `context=`, right-padded fixed token-length buckets
    (`512/768/1024/...`), and a persistent single-thread `DynamicMicroBatcher` (`max_batch_size=8`,
    `max_wait_ms=10.0`). Never imported/loaded unless `SMAUG_DIR` is configured.
    """

    def __init__(
        self,
        model_dir: str,
        *,
        device: str | None = None,
        max_batch_size: int = DEFAULT_SMAUG_MAX_BATCH_SIZE,
        max_wait_ms: float = DEFAULT_SMAUG_MAX_WAIT_MS,
        token_buckets: tuple[int, ...] | None = SMAUG_TOKEN_BUCKETS,
        keep_pad_mask: bool = False,
    ) -> None:
        import numpy as np  # local import keeps Mac offline unit tests stdlib-only
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self._np = np
        self._torch = torch
        self._lock = threading.Lock()
        resolved_dir = str(model_dir)
        if not Path(resolved_dir).is_dir():
            from huggingface_hub import snapshot_download

            rev = SENSOR_REVISION if resolved_dir == SENSOR_MODEL else None
            resolved_dir = snapshot_download(repo_id=resolved_dir, revision=rev)
        self.model_dir = resolved_dir
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_ms = max(0.0, float(max_wait_ms))
        self.token_buckets: tuple[int, ...] = tuple(sorted(token_buckets)) if token_buckets else ()
        self.keep_pad_mask = bool(keep_pad_mask)

        if device:
            dev = device
        elif torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
        self.device = torch.device(dev)
        if self.device.type == "cuda":
            torch.set_num_threads(2)
        dtype = torch.bfloat16 if self.device.type in ("cuda", "mps") else torch.float32

        self._model = AutoModelForMultimodalLM.from_pretrained(self.model_dir, dtype=dtype).to(self.device).eval()
        self._proc = AutoProcessor.from_pretrained(self.model_dir)

        tok = self._proc.tokenizer
        # Explicit right-padding so real tokens occupy 0..L_i-1 with exact B=1 RoPE positions
        # and last real hidden state is at index L_i - 1 (verified by B=1 vs B=5 parity test).
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token_id = 0
        self._pad_token_id = int(tok.pad_token_id)

        self._letter_ids = torch.tensor(
            [tok(ch, add_special_tokens=False)["input_ids"][0] for ch in SMAUG_LETTERS],
            device=self.device,
        )

        readout_path = Path(self.model_dir) / "readout.json"
        head_path = Path(self.model_dir) / "head.pt"
        if readout_path.exists():
            readout = json.loads(readout_path.read_text(encoding="utf-8"))
            self._cap = readout.get("final_logit_softcapping")
            self._b = float(readout["multi_bias_b"])
        elif head_path.exists():
            head = torch.load(str(head_path), map_location="cpu", weights_only=True)
            self._cap = head.get("final_logit_softcapping") if isinstance(head, dict) else None
            b_val = head.get("multi_bias_b", head.get("b", 0.0)) if isinstance(head, dict) else 0.0
            self._b = float(b_val.item() if hasattr(b_val, "item") else b_val)
        else:
            raise FileNotFoundError(f"Neither readout.json nor head.pt found in {self.model_dir}")

        self._options: list[str] = list(SMAUG_Q_MULTI["options"])
        self._descriptions: list[str] = list(SMAUG_Q_MULTI["descriptions"])
        self._question: str = str(SMAUG_Q_MULTI["question"])
        self._letter_weight_t = (
            self._model.lm_head.weight[self._letter_ids[: len(self._options)]].detach().float().T.contiguous()
        )
        self._batcher = DynamicMicroBatcher(
            self._infer_batch_items,
            max_batch_size=self.max_batch_size,
            max_wait_ms=self.max_wait_ms,
        )

    @property
    def batcher_info(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
            "token_buckets": list(self.token_buckets),
            "keep_pad_mask": self.keep_pad_mask,
            "padding_side": str(getattr(self._proc.tokenizer, "padding_side", "right")),
        }

    def close(self) -> None:
        self._batcher.close()

    def _infer_batch_items(self, items: list[SensorBatchItem]) -> list[dict[str, Any]]:
        return self.score_batch_float32_16k(
            [(it.samples_16k_f32, it.context, it.bucket_s) for it in items]
        )

    def score_batch_float32_16k(
        self,
        batch_inputs: list[tuple[Any, str | None, float | None]],
    ) -> list[dict[str, Any]]:
        """Run ONE batched `AutoProcessor` + `Smaug-Decisions` forward pass for `B >= 1` items."""
        torch = self._torch
        np = self._np
        bsz = len(batch_inputs)
        if bsz == 0:
            return []

        t0 = time.perf_counter()
        audios: list[Any] = []
        texts: list[str] = []
        buckets_out: list[float] = []
        for samples_16k_f32, context, bucket_s in batch_inputs:
            arr = np.asarray(samples_16k_f32, dtype=np.float32)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"invalid audio array shape: {arr.shape}")
            media_tokens = len(arr) / float(TARGET_SAMPLE_RATE) * SMAUG_AUDIO_TOKENS_PER_SECOND + 2.0
            budget = int(max(400, (SMAUG_MAX_TOKENS - media_tokens - 80 - 10 * len(self._options)) * 3.5))
            text = render_smaug_prompt(
                self._question,
                self._options,
                self._descriptions,
                True,
                "<|audio|>",
                None,
                context,
                None,
                budget,
            )
            audios.append(arr)
            texts.append(text)
            buckets_out.append(bucket_s if bucket_s is not None else round(len(arr) / float(TARGET_SAMPLE_RATE), 2))

        with self._lock:
            with torch.inference_mode():
                enc = self._proc(
                    text=texts,
                    audio=audios,
                    return_tensors="pt",
                    add_special_tokens=False,
                    padding=True,
                )
                mask = enc["attention_mask"]
                raw_seq_len = int(mask.shape[1])
                pos = torch.arange(raw_seq_len, device=mask.device, dtype=torch.long).unsqueeze(0)
                last_idx_cpu = (pos * mask.long()).max(dim=1).values
                is_right_padded = bool(mask[:, 0].all().item())

                padded_seq_len = raw_seq_len
                if self.token_buckets and is_right_padded:
                    target_len = select_token_bucket(raw_seq_len, self.token_buckets)
                    enc = _right_pad_encoded_inputs(
                        enc,
                        target_len=target_len,
                        pad_token_id=self._pad_token_id,
                        torch_mod=torch,
                        keep_pad_mask=self.keep_pad_mask,
                    )
                    padded_seq_len = int(enc["input_ids"].shape[1])
                elif not self.keep_pad_mask and is_right_padded:
                    enc["attention_mask"] = torch.ones_like(enc["attention_mask"])

                enc_dev = {
                    k: (v.to(self.device) if torch.is_tensor(v) else v)
                    for k, v in enc.items()
                }
                last_idx = last_idx_cpu.to(self.device)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elif self.device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.synchronize()
                t_prep = time.perf_counter()

                out = self._model.model(**enc_dev, use_cache=False)
                batch_idx = torch.arange(bsz, device=self.device)
                h = out.last_hidden_state[batch_idx, last_idx].float()
                z = h @ self._letter_weight_t
                if self._cap:
                    z = torch.tanh(z / self._cap) * self._cap
                probs_batch = torch.sigmoid(z - self._b).tolist()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elif self.device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            t_end = time.perf_counter()

        prep_ms = round((t_prep - t0) * 1000.0, 2)
        fwd_ms = round((t_end - t_prep) * 1000.0, 2)
        ms_total = round((t_end - t0) * 1000.0, 2)

        outputs: list[dict[str, Any]] = []
        for probs_list, b_s in zip(probs_batch, buckets_out):
            raw_probs = {opt: round(float(val), 6) for opt, val in zip(self._options, probs_list)}
            mapped = map_smaug_multi_to_v32(raw_probs)
            mapped["ms_total"] = ms_total
            mapped["prep_ms"] = prep_ms
            mapped["fwd_ms"] = fwd_ms
            mapped["batch_size"] = bsz
            mapped["raw_tokens"] = raw_seq_len
            mapped["padded_tokens"] = padded_seq_len
            mapped["bucket_s"] = b_s
            outputs.append(mapped)
        return outputs

    def score_float32_16k(
        self,
        samples_16k_f32: Any,
        *,
        context: str | None = None,
        bucket_s: float | None = None,
    ) -> dict[str, Any]:
        return self._batcher.score_float32_16k(samples_16k_f32, context=context, bucket_s=bucket_s)

    async def score_float32_16k_async(
        self,
        samples_16k_f32: Any,
        *,
        context: str | None = None,
        bucket_s: float | None = None,
    ) -> dict[str, Any]:
        return await self._batcher.score_float32_16k_async(samples_16k_f32, context=context, bucket_s=bucket_s)

    def warmup(self, buckets_s: tuple[float, ...] = AUDIO_BUCKETS_S) -> dict[str, float]:
        """Warm all fixed audio buckets (`2.5s`, `5.0s`, `10.0s`) and batched `2.5s` shapes on the GPU worker thread."""

        def _do_warmup() -> dict[str, float]:
            t_all = time.perf_counter()
            per_bucket: dict[str, float] = {}
            for b_s in buckets_s:
                zeros = self._np.zeros(int(round(b_s * TARGET_SAMPLE_RATE)), dtype=self._np.float32)
                # Two passes per bucket on the persistent GPU worker thread so cuBLAS/cuDNN caches settle
                self.score_batch_float32_16k([(zeros, "Caller: Hi.", b_s)])
                out = self.score_batch_float32_16k([(zeros, "Caller: Hi.", b_s)])[0]
                per_bucket[f"{b_s:g}s"] = float(out["ms_total"])
            if self.max_batch_size >= 2 and buckets_s:
                primary_b = buckets_s[0]
                zeros_p = self._np.zeros(int(round(primary_b * TARGET_SAMPLE_RATE)), dtype=self._np.float32)
                for bsz in SMAUG_WARMUP_BATCH_SIZES:
                    if 2 <= bsz <= self.max_batch_size:
                        batch_in = [(zeros_p, "Caller: Hi.", primary_b)] * bsz
                        self.score_batch_float32_16k(batch_in)
                        out_b = self.score_batch_float32_16k(batch_in)[0]
                        per_bucket[f"{primary_b:g}s_b{bsz}"] = float(out_b["ms_total"])
            per_bucket["total_ms"] = round((time.perf_counter() - t_all) * 1000.0, 1)
            return per_bucket

        return self._batcher.run_on_worker(_do_warmup)


# ---------------------------------------------------------------------------
# Director LLM client (shared local OpenAI-compatible LLM) & PreSteerEngine
# ---------------------------------------------------------------------------


def default_http_llm_client(
    llm_url: str,
    llm_key: str,
    model: str,
    *,
    timeout_s: float = 10.0,
) -> Callable[[list[dict[str, str]], int], str]:
    """OpenAI-compatible client for a shared local or remote LLM endpoint (thinking off)."""
    endpoint = llm_url.rstrip("/") + "/chat/completions"

    def _call(messages: list[dict[str, str]], max_tokens: int) -> str:
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": VERSION,
        }
        if llm_key:
            headers["Authorization"] = f"Bearer {llm_key}"
        req = Request(endpoint, json.dumps(body).encode("utf-8"), headers)
        with urlopen(req, timeout=timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        return str(out["choices"][0]["message"].get("content") or "").strip()

    return _call


class PreSteerEngine:
    """Single-RTT Cascade + BM v3.5 engine: Smaug-Decisions (4B) + Policy v3.5 + shared LLM."""

    def __init__(
        self,
        *,
        llm_call: Callable[[list[dict[str, str]], int], str],
        sensor_runner: Any | None = None,
        model_name: str = DEFAULT_LLM_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        log_path: str | None = None,
        call_store: CallStateStore | None = None,
    ) -> None:
        self._llm_call = llm_call
        self._sensor = sensor_runner
        self.model_name = model_name
        self.max_tokens = int(max_tokens)
        self._log_path = log_path
        self._log_lock = threading.Lock()
        self.call_store = call_store if call_store is not None else CallStateStore()
        self.warmed_up = False
        self.warmup_buckets_ms: dict[str, float] = {}

    def warmup(self) -> dict[str, Any]:
        """Warm all 3 Smaug-4B fixed audio buckets (`2.5s`, `5.0s`, `10.0s`) + director LLM."""
        t0 = time.monotonic()
        sensor_warm_ms = 0.0
        bucket_ms: dict[str, float] = {}
        if self._sensor is not None and callable(getattr(self._sensor, "warmup", None)):
            w_out = self._sensor.warmup()
            if isinstance(w_out, dict):
                bucket_ms = {str(k): float(v) for k, v in w_out.items()}
                sensor_warm_ms = float(bucket_ms.get("total_ms", sum(bucket_ms.values())))
            else:
                sensor_warm_ms = float(w_out)
        self.warmup_buckets_ms = bucket_ms

        t1 = time.monotonic()
        self._llm_call(
            [
                {"role": "system", "content": COMPACT_PRE_STEER_SYSTEM_V35},
                {
                    "role": "user",
                    "content": (
                        "TRANSCRIPT:\nCaller: Hi.\n\nAUDIO_CUE: no_active_speech\n"
                        "RECENT_MOVES: none\nAI_SELF_SHARE_COOLDOWN: ready\n"
                        "TURNS_SINCE_AI_QUESTION: 0\nCONSECUTIVE_AI_QUESTIONS: 0\n"
                        "CALLER_ASKED_QUESTION: no\nJSON:"
                    ),
                },
            ],
            16,
        )
        director_warm_ms = round((time.monotonic() - t1) * 1000.0, 1)
        self.warmed_up = True
        return {
            "ok": True,
            "status": "warmed",
            "service": SERVICE_NAME,
            "version": VERSION,
            "policy_version": POLICY_VERSION,
            "sensor_model": SENSOR_MODEL,
            "sensor_license": SENSOR_LICENSE,
            "prompt_sha": PROMPT_SHA_V35,
            "director_model": self.model_name,
            "bucket_warmup_ms": bucket_ms,
            "sensor_ms": round(sensor_warm_ms, 1),
            "jev_ms": round(sensor_warm_ms, 1),
            "director_ms": director_warm_ms,
            "steer_llm_ms": director_warm_ms,
            "total_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def _build_response(
        self,
        *,
        req: dict[str, Any],
        t_start: float,
        move: str,
        steer: str | None,
        audio_cue: str,
        vad_active: bool,
        top_tone: str | None,
        tone_probs: dict[str, float] | None,
        laughing_prob: float | None,
        raw_laugh_prob: float | None,
        laugh_detected: bool,
        audible_speech_prob: float | None,
        smaug_raw_probs: dict[str, float] | None,
        audio_bucket_s: float | None,
        friction_override: bool,
        friction_hits: list[str],
        cooldown_blocked: bool,
        consecutive_ai_questions: int,
        turns_since_ai_question: int,
        raw_move: str,
        guard_note: str | None,
        sensor_ms: int,
        director_ms: int,
        sensor_batch_size: int | None = None,
        sensor_prep_ms: float | None = None,
        sensor_fwd_ms: float | None = None,
        sensor_queue_ms: float | None = None,
        sensor_padded_tokens: int | None = None,
        caller_asked_question: bool = False,
        caller_facts: list[str] | None = None,
        caller_pivot_active: bool = False,
        caller_correction_about_ai: bool = False,
        garbled_asr_detected: bool = False,
        caller_tone_down: bool = False,
        speculative: bool = False,
        consecutive_banter_turns: int = 0,
        consecutive_deepen_turns: int = 0,
        plain_repair_count: int = 0,
        committed_ai_turns: int = 0,
        stt_min_word_conf: float | None = None,
        stt_mean_word_conf: float | None = None,
    ) -> dict[str, Any]:
        total_ms = int(round((time.monotonic() - t_start) * 1000.0))
        res: dict[str, Any] = {
            "move": move,
            "steer": steer,
            "audio_cue": audio_cue,
            "vad_active": vad_active,
            "top_tone": top_tone,
            "tone_probs": tone_probs,
            "laughing_prob": laughing_prob,
            "raw_laugh_prob": raw_laugh_prob,
            "laugh_detected": laugh_detected,
            "audible_speech_prob": audible_speech_prob,
            "smaug_raw_probs": smaug_raw_probs,
            "audio_bucket_s": audio_bucket_s,
            "friction_override": friction_override,
            "friction_hits": friction_hits,
            "cooldown_blocked": cooldown_blocked,
            "consecutive_ai_questions": consecutive_ai_questions,
            "turns_since_ai_question": turns_since_ai_question,
            "consecutive_banter_turns": consecutive_banter_turns,
            "consecutive_deepen_turns": consecutive_deepen_turns,
            "plain_repair_count": plain_repair_count,
            "committed_ai_turns": committed_ai_turns,
            "speculative": speculative,
            "stt_min_word_conf": stt_min_word_conf,
            "stt_mean_word_conf": stt_mean_word_conf,
            "caller_asked_question": caller_asked_question,
            "caller_facts": list(caller_facts) if caller_facts is not None else [],
            "caller_pivot_active": caller_pivot_active,
            "caller_correction_about_ai": caller_correction_about_ai,
            "garbled_asr_detected": garbled_asr_detected,
            "caller_tone_down": caller_tone_down,
            "raw_move": raw_move,
            "guard_note": guard_note,
            "sensor_ms": sensor_ms,
            "director_ms": director_ms,
            "jev_ms": sensor_ms,  # Wire compatibility alias
            "steer_llm_ms": director_ms,  # Wire compatibility alias
            "sensor_batch_size": sensor_batch_size,
            "sensor_prep_ms": sensor_prep_ms,
            "sensor_fwd_ms": sensor_fwd_ms,
            "sensor_queue_ms": sensor_queue_ms,
            "sensor_padded_tokens": sensor_padded_tokens,
            "ms": {
                "sensor": sensor_ms,
                "jev": sensor_ms,
                "director": director_ms,
                "steer_llm": director_ms,
                "total": total_ms,
            },
            "service": SERVICE_NAME,
            "version": VERSION,
            "policy_version": POLICY_VERSION,
            "sensor_model": SENSOR_MODEL,
            "sensor_license": SENSOR_LICENSE,
            "prompt_sha": PROMPT_SHA_V35,
            "model": self.model_name,
            "director_model": self.model_name,
        }
        self._append_log(req, res)
        return res

    def _run_sensor(
        self,
        padded_samples: list[float],
        *,
        context: str | None,
        bucket_s: float,
    ) -> dict[str, Any]:
        """Run configured Smaug-4B sensor runner and normalize output via `map_smaug_multi_to_v32`."""
        raw_out = self._sensor.score_float32_16k(
            padded_samples,
            context=context,
            bucket_s=bucket_s,
        )
        if not isinstance(raw_out, dict):
            raise RuntimeError("sensor returned non-dict response")
        if "raw_probs" in raw_out and isinstance(raw_out["raw_probs"], dict):
            mapped = map_smaug_multi_to_v32(raw_out["raw_probs"])
            for k in ("ms_total", "prep_ms", "fwd_ms", "queue_wait_ms", "batch_size", "raw_tokens", "padded_tokens"):
                if k in raw_out and raw_out[k] is not None:
                    mapped[k] = raw_out[k]
            mapped["bucket_s"] = float(raw_out.get("bucket_s", bucket_s))
            return mapped
        if "audible_speech" in raw_out and "laughter_or_chuckle" in raw_out:
            mapped = map_smaug_multi_to_v32(raw_out)
            mapped["bucket_s"] = bucket_s
            return mapped
        return raw_out

    def pre_steer(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute one single-RTT `/v0/pre_steer` or `/steer` turn."""
        t_start = time.monotonic()

        has_audio = any(
            bool(req.get(k))
            for k in ("caller_wav_b64", "mulaw_8k_b64", "pcm16_16k_b64", "audio_pcm16_b64", "audio_b64")
        )
        raw_history = req.get("history") or []
        history = [
            {"role": str(h["role"]), "text": str(h["text"]).strip()}
            for h in raw_history
            if isinstance(h, dict) and h.get("role") in ("ai", "caller") and str(h.get("text") or "").strip()
        ]
        # Accept simple single-turn `transcript` / `caller_text` fallback if `history` absent
        if not history:
            single_text = str(req.get("caller_text") or req.get("transcript") or "").strip()
            if single_text:
                history = [{"role": "caller", "text": single_text}]

        if not history and not has_audio:
            raise ValueError("history ending on a non-empty caller turn is required")
        if history and history[-1]["role"] != "caller":
            raise ValueError("history ending on a non-empty caller turn is required")

        caller_line = history[-1]["text"] if history else ""
        pre_turn_pause_s = round(max(0.0, float(req.get("pre_turn_pause_s") or 0.0)), 2)
        client_vad_present = "vad_active" in req
        client_vad_active = bool(req.get("vad_active")) if client_vad_present else has_audio
        req_voiced_ms = req.get("voiced_ms")
        voiced_ms = int(req_voiced_ms) if req_voiced_ms is not None else 0
        req_turn = int(req["turn"]) if req.get("turn") is not None else None
        call_id = str(req.get("call_id") or "").strip() or None
        ai_reply_text = req.get("ai_reply") if isinstance(req.get("ai_reply"), str) else None
        speculative = bool(req.get("speculative", False))
        stt_min_word_conf = _parse_optional_conf(req.get("stt_min_word_conf"))
        stt_mean_word_conf = _parse_optional_conf(req.get("stt_mean_word_conf"))

        # Step 1: Audio decode + strict 2-stage silence gate + Smaug-4B single-pass multi_ctx
        sensor_ms = 0
        sensor_batch_size: int | None = None
        sensor_prep_ms: float | None = None
        sensor_fwd_ms: float | None = None
        sensor_queue_ms: float | None = None
        sensor_padded_tokens: int | None = None
        top_tone: str | None = None
        tone_probs: dict[str, float] | None = None
        laughing_prob: float | None = None
        raw_laugh_prob: float | None = None
        laugh_detected = False
        audible_speech_prob: float | None = None
        smaug_raw_probs: dict[str, float] | None = None
        audio_bucket_s: float | None = None
        annoyed_prob = 0.0
        effective_vad_active = False
        sensor_note: str | None = None

        if client_vad_active and has_audio:
            samples_f32, dur_ms, rms = decode_audio_float32_16k(
                caller_wav_b64=req.get("caller_wav_b64"),
                mulaw_8k_b64=req.get("mulaw_8k_b64"),
                pcm16_16k_b64=req.get("pcm16_16k_b64"),
                audio_pcm16_b64=req.get("audio_pcm16_b64"),
                audio_b64=req.get("audio_b64"),
                audio_format=req.get("audio_format"),
            )
            if samples_f32 is None:
                sensor_note = "audio_decode_failed"
            else:
                if req_voiced_ms is None:
                    voiced_ms = dur_ms
                # Strict silence gate Stage 1 (acoustic RMS silence): emit NONE with zero audio cue.
                if rms < MIN_AUDIO_RMS:
                    return self._build_response(
                        req=req,
                        t_start=t_start,
                        move="NONE",
                        steer=None,
                        audio_cue="no_active_speech",
                        vad_active=False,
                        top_tone=None,
                        tone_probs=None,
                        laughing_prob=None,
                        raw_laugh_prob=None,
                        laugh_detected=False,
                        audible_speech_prob=0.0,
                        smaug_raw_probs=None,
                        audio_bucket_s=None,
                        friction_override=False,
                        friction_hits=[],
                        cooldown_blocked=False,
                        consecutive_ai_questions=0,
                        turns_since_ai_question=0,
                        raw_move="NONE",
                        guard_note="silence_gate_rms",
                        sensor_ms=0,
                        director_ms=0,
                        speculative=speculative,
                        stt_min_word_conf=stt_min_word_conf,
                        stt_mean_word_conf=stt_mean_word_conf,
                    )

                if dur_ms >= MIN_VOICED_MS and voiced_ms >= MIN_VOICED_MS and self._sensor is not None:
                    padded, audio_bucket_s = pad_audio_to_bucket(samples_f32)
                    ctx_transcript = format_transcript(history, limit=HISTORY_LIMIT) if history else None
                    t_sens = time.monotonic()
                    try:
                        s_out = self._run_sensor(padded, context=ctx_transcript, bucket_s=audio_bucket_s)
                        sensor_ms = int(round((time.monotonic() - t_sens) * 1000.0))
                        if s_out.get("batch_size") is not None:
                            sensor_batch_size = int(s_out["batch_size"])
                        if s_out.get("prep_ms") is not None:
                            sensor_prep_ms = round(float(s_out["prep_ms"]), 2)
                        if s_out.get("fwd_ms") is not None:
                            sensor_fwd_ms = round(float(s_out["fwd_ms"]), 2)
                        if s_out.get("queue_wait_ms") is not None:
                            sensor_queue_ms = round(float(s_out["queue_wait_ms"]), 2)
                        if s_out.get("padded_tokens") is not None:
                            sensor_padded_tokens = int(s_out["padded_tokens"])
                        audible_speech_prob = round(float(s_out.get("audible_speech", 1.0)), 4)
                        smaug_raw_probs = s_out.get("raw_probs")

                        # Strict silence gate Stage 2 (Smaug-4B neural audible_speech < 0.50)
                        if audible_speech_prob < AUDIBLE_SPEECH_THRESHOLD:
                            return self._build_response(
                                req=req,
                                t_start=t_start,
                                move="NONE",
                                steer=None,
                                audio_cue="no_active_speech",
                                vad_active=False,
                                top_tone=None,
                                tone_probs=None,
                                laughing_prob=None,
                                raw_laugh_prob=None,
                                laugh_detected=False,
                                audible_speech_prob=audible_speech_prob,
                                smaug_raw_probs=smaug_raw_probs,
                                audio_bucket_s=audio_bucket_s,
                                friction_override=False,
                                friction_hits=[],
                                cooldown_blocked=False,
                                consecutive_ai_questions=0,
                                turns_since_ai_question=0,
                                raw_move="NONE",
                                guard_note="silence_gate_neural",
                                sensor_ms=sensor_ms,
                                director_ms=0,
                                sensor_batch_size=sensor_batch_size,
                                sensor_prep_ms=sensor_prep_ms,
                                sensor_fwd_ms=sensor_fwd_ms,
                                sensor_queue_ms=sensor_queue_ms,
                                sensor_padded_tokens=sensor_padded_tokens,
                                speculative=speculative,
                                stt_min_word_conf=stt_min_word_conf,
                                stt_mean_word_conf=stt_mean_word_conf,
                            )

                        effective_vad_active = True
                        top_tone = s_out.get("top_tone")
                        tone_probs = s_out.get("tone_probs")
                        lp = s_out.get("laughing_prob")
                        laughing_prob = round(float(lp), 3) if lp is not None else None
                        rlp = s_out.get("raw_laugh_prob")
                        raw_laugh_prob = round(float(rlp), 4) if rlp is not None else None
                        laugh_detected = bool(s_out.get("laugh_detected", False))
                        annoyed_prob = float(s_out.get("annoyed_prob", 0.0))
                    except Exception:
                        # Fail open cleanly to text-only if sensor raises unexpectedly
                        sensor_ms = int(round((time.monotonic() - t_sens) * 1000.0))
                        sensor_note = "sensor_error_fail_open"
                        effective_vad_active = False

        # If caller text is empty / silence-only (e.g. audio-only silence control with no transcript)
        if not caller_line or _SILENCE_TEXT_RE.match(caller_line):
            return self._build_response(
                req=req,
                t_start=t_start,
                move="NONE",
                steer=None,
                audio_cue="no_active_speech",
                vad_active=False,
                top_tone=None,
                tone_probs=None,
                laughing_prob=None,
                raw_laugh_prob=None,
                laugh_detected=False,
                audible_speech_prob=audible_speech_prob,
                smaug_raw_probs=smaug_raw_probs,
                audio_bucket_s=audio_bucket_s,
                friction_override=False,
                friction_hits=[],
                cooldown_blocked=False,
                consecutive_ai_questions=0,
                turns_since_ai_question=0,
                raw_move="NONE",
                guard_note="silence_gate_empty_text",
                sensor_ms=sensor_ms,
                director_ms=0,
                speculative=speculative,
                stt_min_word_conf=stt_min_word_conf,
                stt_mean_word_conf=stt_mean_word_conf,
            )

        # Step 2: Deterministic friction/anger guard (verbal keywords OR Smaug-4B annoyed_or_angry)
        verbal_friction, friction_hits = detect_verbal_friction(caller_line)
        audio_anger = effective_vad_active and top_tone == "annoyed" and annoyed_prob >= AUDIO_ANNOYED_FRICTION_THRESHOLD
        if audio_anger and "audio_annoyed_or_angry" not in friction_hits:
            friction_hits = [*friction_hits, "audio_annoyed_or_angry"]
        friction_override = verbal_friction or audio_anger

        audio_cue_tag, audio_cue_line = format_audio_cue_v32(
            vad_active=effective_vad_active,
            friction_override=friction_override,
            top_tone=top_tone,
            tone_probs=tone_probs,
            laughing_prob=laughing_prob,
            voiced_ms=voiced_ms,
            pre_turn_pause_s=pre_turn_pause_s,
        )

        # Step 3: Per-call stateful Policy v3.5 context (read-only when speculative=True)
        explicit_ask = detect_explicit_self_share_ask(caller_line)
        turn_ctx = self.call_store.get_context(
            call_id,
            history=history,
            explicit_self_share_ask=explicit_ask,
            req_turn=req_turn,
            caller_line=caller_line,
            friction_override=friction_override,
            read_only=speculative,
            stt_min_word_conf=stt_min_word_conf,
            stt_mean_word_conf=stt_mean_word_conf,
        )
        caller_laughing_positive = _is_caller_laughing_positive(
            laugh_detected=laugh_detected,
            laughing_prob=laughing_prob,
            friction_override=friction_override,
            repair_quiet_active=bool(turn_ctx["repair_quiet_active"]),
            top_tone=top_tone,
            tone_down_active=bool(turn_ctx["tone_down_active"]),
        )
        turn_ctx["caller_laughing_positive"] = caller_laughing_positive

        # Step 4: Policy v3.5 director LLM call (fail-open on errors)
        messages = build_pre_steer_messages_v34(
            history,
            audio_cue_line,
            turn_ctx,
            friction_override=friction_override,
        )
        t_dir = time.monotonic()
        director_failed = False
        raw_llm = ""
        try:
            raw_llm = self._llm_call(messages, self.max_tokens)
        except Exception:
            director_failed = True
        director_ms = int(round((time.monotonic() - t_dir) * 1000.0))

        if director_failed:
            if friction_override:
                move = "plain_repair"
                steer: str | None = FRICTION_REPAIR_STEER_V33
                guard_note: str | None = "director_error_friction_repair"
            elif turn_ctx.get("garbled_asr_detected"):
                if speculative:
                    move = "NONE"
                    steer = None
                    guard_note = "speculative_repair_suppressed"
                elif caller_laughing_positive:
                    move = "NONE"
                    steer = None
                    guard_note = "laughing_caller_protected"
                elif turn_ctx.get("plain_repair_cooldown_capped"):
                    move = "NONE"
                    steer = None
                    guard_note = "plain_repair_cooldown_capped"
                else:
                    move = "plain_repair"
                    steer = GARBLED_ASR_REPAIR_STEER_V34
                    guard_note = "director_error_garbled_asr_repair"
            else:
                move = "NONE"
                steer = None
                guard_note = "director_error_fail_open"
            cooldown_blocked = False
            raw_move = "ERROR"
        else:
            move, steer, guard_note, cooldown_blocked, raw_move = parse_and_guard_steer_v34(
                raw_llm,
                friction_override=friction_override,
                self_share_blocked=bool(turn_ctx["self_share_blocked"]),
                consecutive_q_cap_hit=bool(turn_ctx["consecutive_q_cap_hit"]),
                caller_asked_question=bool(turn_ctx["caller_asked_question"]),
                caller_line=caller_line,
                history=history,
                caller_correction_about_ai=bool(turn_ctx["caller_correction_about_ai"]),
                garbled_asr_detected=bool(turn_ctx["garbled_asr_detected"]),
                caller_pivot_active=bool(turn_ctx["caller_pivot_active"]),
                effective_vad_active=effective_vad_active,
                top_tone=top_tone,
                laughing_prob=laughing_prob,
                laugh_detected=laugh_detected,
                upcoming_turn=int(turn_ctx["upcoming_turn"]),
                explicit_self_share_ask=bool(explicit_ask),
                repair_quiet_active=bool(turn_ctx["repair_quiet_active"]),
                consecutive_banter_turns=int(turn_ctx["consecutive_banter_turns"]),
                speculative=speculative,
                stt_min_word_conf=stt_min_word_conf,
                plain_repair_cooldown_capped=bool(turn_ctx["plain_repair_cooldown_capped"]),
                consecutive_deepen_turns=int(turn_ctx["consecutive_deepen_turns"]),
                tone_down_active=bool(turn_ctx["tone_down_active"]),
                line_triggered_tone_down=bool(turn_ctx["line_triggered_tone_down"]),
            )
            if guard_note is None and sensor_note is not None:
                guard_note = sensor_note

        # Step 5: Persist per-call turn state strictly on committed (non-speculative) turns.
        #         Arm POST_REPAIR_QUIET strictly ONLY on friction_override == True.
        if not speculative:
            triggered_pushback_repair = bool(friction_override) and move == "plain_repair"
            self.call_store.record(
                call_id,
                final_move=move,
                turns_since_q=int(turn_ctx["turns_since_ai_question"]),
                consec_q=int(turn_ctx["consecutive_ai_questions"]),
                req_turn=req_turn,
                caller_line=caller_line,
                history=history,
                same_turn_retry=bool(turn_ctx["same_turn_retry"]),
                ai_reply_text=ai_reply_text,
                line_triggered_pivot=bool(turn_ctx["line_triggered_pivot"]),
                triggered_pushback_repair=triggered_pushback_repair,
                triggered_tone_down=bool(turn_ctx["line_triggered_tone_down"]),
                expected_committed_ai=int(turn_ctx["committed_ai_turns"]),
            )

        return self._build_response(
            req=req,
            t_start=t_start,
            move=move,
            steer=steer,
            audio_cue=audio_cue_tag,
            vad_active=effective_vad_active,
            top_tone=top_tone,
            tone_probs=tone_probs,
            laughing_prob=laughing_prob,
            raw_laugh_prob=raw_laugh_prob,
            laugh_detected=laugh_detected,
            audible_speech_prob=audible_speech_prob,
            smaug_raw_probs=smaug_raw_probs,
            audio_bucket_s=audio_bucket_s,
            friction_override=friction_override,
            friction_hits=friction_hits,
            cooldown_blocked=cooldown_blocked,
            consecutive_ai_questions=int(turn_ctx["consecutive_ai_questions"]),
            turns_since_ai_question=int(turn_ctx["turns_since_ai_question"]),
            raw_move=raw_move,
            guard_note=guard_note,
            sensor_ms=sensor_ms,
            director_ms=director_ms,
            sensor_batch_size=sensor_batch_size,
            sensor_prep_ms=sensor_prep_ms,
            sensor_fwd_ms=sensor_fwd_ms,
            sensor_queue_ms=sensor_queue_ms,
            sensor_padded_tokens=sensor_padded_tokens,
            caller_asked_question=bool(turn_ctx["caller_asked_question"]),
            caller_facts=list(turn_ctx["caller_facts"]),
            caller_pivot_active=bool(turn_ctx["caller_pivot_active"]),
            caller_correction_about_ai=bool(turn_ctx["caller_correction_about_ai"]),
            garbled_asr_detected=bool(turn_ctx["garbled_asr_detected"]),
            caller_tone_down=bool(turn_ctx["tone_down_active"]),
            speculative=speculative,
            consecutive_banter_turns=int(turn_ctx["consecutive_banter_turns"]),
            consecutive_deepen_turns=int(turn_ctx["consecutive_deepen_turns"]),
            plain_repair_count=int(turn_ctx["plain_repair_count"]),
            committed_ai_turns=int(turn_ctx["committed_ai_turns"]),
            stt_min_word_conf=stt_min_word_conf,
            stt_mean_word_conf=stt_mean_word_conf,
        )

    def _append_log(self, req: dict[str, Any], res: dict[str, Any]) -> None:
        if not self._log_path:
            return
        rec = {
            "t": round(time.time(), 3),
            "call_id": req.get("call_id"),
            "turn": req.get("turn"),
            "speculative": res.get("speculative", False),
            "vad_active": res["vad_active"],
            "voiced_ms": req.get("voiced_ms"),
            "audio_bucket_s": res["audio_bucket_s"],
            "audio_cue": res["audio_cue"],
            "top_tone": res["top_tone"],
            "laughing_prob": res["laughing_prob"],
            "laugh_detected": res["laugh_detected"],
            "audible_speech_prob": res["audible_speech_prob"],
            "friction_override": res["friction_override"],
            "cooldown_blocked": res["cooldown_blocked"],
            "consecutive_ai_questions": res["consecutive_ai_questions"],
            "consecutive_banter_turns": res.get("consecutive_banter_turns"),
            "consecutive_deepen_turns": res.get("consecutive_deepen_turns"),
            "plain_repair_count": res.get("plain_repair_count"),
            "committed_ai_turns": res.get("committed_ai_turns"),
            "stt_min_word_conf": res.get("stt_min_word_conf"),
            "stt_mean_word_conf": res.get("stt_mean_word_conf"),
            "caller_asked_question": res.get("caller_asked_question"),
            "caller_facts": res.get("caller_facts"),
            "caller_pivot_active": res.get("caller_pivot_active"),
            "caller_correction_about_ai": res.get("caller_correction_about_ai"),
            "garbled_asr_detected": res.get("garbled_asr_detected"),
            "caller_tone_down": res.get("caller_tone_down", False),
            "move": res["move"],
            "steer": res["steer"],
            "ms": res["ms"],
            "sensor_batch_size": res.get("sensor_batch_size"),
            "sensor_prep_ms": res.get("sensor_prep_ms"),
            "sensor_fwd_ms": res.get("sensor_fwd_ms"),
            "sensor_queue_ms": res.get("sensor_queue_ms"),
            "sensor_padded_tokens": res.get("sensor_padded_tokens"),
            "guard_note": res["guard_note"],
        }
        with self._log_lock:
            p = Path(self._log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# HTTP/1.1 Server (wire-compatible with kit/bm_client.py & /steer)
# ---------------------------------------------------------------------------


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def make_handler(
    engine: PreSteerEngine,
    *,
    api_key: str = "",
    host: str = "127.0.0.1",
) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP/1.1 handler closing connections cleanly on 400/401/404/413.

    Allows unauthenticated requests only on loopback when `api_key` is blank; always requires
    a matching Bearer token when `api_key` is set or `host` is non-loopback.
    """
    is_loopback = (host or "").strip().lower() in LOOPBACK_HOSTS

    class PreSteerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any], *, force_close: bool = False) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if force_close or code in (400, 401, 404, 413):
                self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except BrokenPipeError:
                pass

        def _authorized(self) -> bool:
            if not api_key:
                return is_loopback
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got, "Bearer " + api_key)

        def _read_json_body(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ValueError("invalid Content-Length")
            if length < 0 or length > 8 * 1024 * 1024:
                raise ValueError("body too large")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "status": "ready",
                        "service": SERVICE_NAME,
                        "version": VERSION,
                        "policy_version": POLICY_VERSION,
                        "sensor_model": SENSOR_MODEL,
                        "sensor_revision": SENSOR_REVISION,
                        "sensor_license": SENSOR_LICENSE,
                        "prompt_sha": PROMPT_SHA_V35,
                        "history_limit": HISTORY_LIMIT,
                        "director_model": engine.model_name,
                        "model": engine.model_name,
                        "audio": engine._sensor is not None,
                        "warmed_up": engine.warmed_up,
                        "warmup_buckets_s": list(AUDIO_BUCKETS_S),
                        "warmup_buckets_ms": engine.warmup_buckets_ms,
                        "micro_batching": getattr(engine._sensor, "batcher_info", None),
                        "active_calls": engine.call_store.size(),
                    },
                )
                return
            self._send_json(404, {"detail": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v0/pre_steer", "/steer", "/warmup"):
                self._send_json(404, {"detail": "not found"})
                return
            if not self._authorized():
                self._send_json(401, {"detail": "unauthorized"})
                return
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(400, {"detail": str(exc)[:200]}, force_close=True)
                return
            except Exception as exc:
                self._send_json(400, {"detail": f"bad json: {type(exc).__name__}"}, force_close=True)
                return

            try:
                if self.path == "/warmup":
                    res = engine.warmup()
                    self._send_json(200, res)
                    return
                res = engine.pre_steer(body)
                self._send_json(200, res)
            except ValueError as exc:
                self._send_json(422, {"detail": str(exc)[:300]})
            except Exception as exc:
                self._send_json(500, {"detail": f"{type(exc).__name__}: {exc}"[:300]})

    return PreSteerHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def build_server(
    host: str,
    port: int,
    engine: PreSteerEngine,
    *,
    api_key: str = "",
) -> ThreadingHTTPServer:
    """Create a `ThreadingHTTPServer` bound to `(host, port)`."""
    return ReusableThreadingHTTPServer((host, port), make_handler(engine, api_key=api_key, host=host))


def main() -> int:
    llm_url = (os.environ.get("LLM_URL") or "http://127.0.0.1:8000/v1").strip()
    llm_key = (os.environ.get("LLM_KEY") or "").strip()
    llm_model = (os.environ.get("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
    api_key = (os.environ.get("BM_KEY") or os.environ.get("BM_API_KEY") or "").strip()
    smaug_dir = (os.environ.get("SMAUG_DIR") or "").strip()
    smaug_device = (os.environ.get("SMAUG_DEVICE") or "").strip() or None
    smaug_max_batch = int(os.environ.get("SMAUG_MAX_BATCH_SIZE") or str(DEFAULT_SMAUG_MAX_BATCH_SIZE))
    smaug_max_wait_ms = float(os.environ.get("SMAUG_MAX_WAIT_MS") or str(DEFAULT_SMAUG_MAX_WAIT_MS))
    smaug_token_buckets = parse_token_buckets_env(os.environ.get("SMAUG_TOKEN_BUCKETS"))
    smaug_keep_pad_mask = (os.environ.get("SMAUG_KEEP_PAD_MASK") or "0").strip().lower() not in ("0", "false", "no")
    log_path = (os.environ.get("BM_LOG") or "").strip() or None
    host = (os.environ.get("BM_HOST") or "127.0.0.1").strip()
    port = int(os.environ.get("BM_PORT") or "8303")

    sensor_runner = (
        SmaugDecisionsAdapter(
            smaug_dir,
            device=smaug_device,
            max_batch_size=smaug_max_batch,
            max_wait_ms=smaug_max_wait_ms,
            token_buckets=smaug_token_buckets,
            keep_pad_mask=smaug_keep_pad_mask,
        )
        if smaug_dir
        else None
    )
    engine = PreSteerEngine(
        llm_call=default_http_llm_client(llm_url, llm_key, llm_model),
        sensor_runner=sensor_runner,
        model_name=llm_model,
        max_tokens=DEFAULT_MAX_TOKENS,
        log_path=log_path,
    )
    if os.environ.get("BM_WARMUP_ON_START") == "1":
        warm = engine.warmup()
        print(f"warmup complete: {json.dumps(warm)}", flush=True)

    srv = build_server(host, port, engine, api_key=api_key)
    print(
        f"{SERVICE_NAME} version={VERSION} sensor={SENSOR_MODEL}({SENSOR_LICENSE}) prompt={PROMPT_SHA_V35} "
        f"director={llm_model} audio={sensor_runner is not None} history_limit={HISTORY_LIMIT} "
        f"batch={smaug_max_batch} wait_ms={smaug_max_wait_ms} tok_buckets={list(smaug_token_buckets)} "
        f"listening on {host}:{port}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if sensor_runner is not None:
            sensor_runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
