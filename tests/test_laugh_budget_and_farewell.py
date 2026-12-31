"""Offline unit tests for calibrated LaughBudget, Early Farewell Guard, nudge() speech guard,
and Layer A agent wiring."""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from livekit.agents import Agent, inference, llm, stt

import agent
from kit.helpers import (
    GOODBYE,
    GOODBYE_CONFIRM,
    NEXT_WORD,
    FarewellGuard,
    LaughBudget,
    TtsSanitizer,
    config,
    is_ambiguous_early_farewell,
    is_caller_laugh_suppression,
    is_explicit_parting_wish,
    is_neutral_short_ack,
    nudge,
    sanitize_tts,
    turn_note,
)
from kit.turn_hold import LinguisticTurnDetector


# --- 1. Calibrated LaughBudget (12-16% target, max=3/300s, cooldown=3, Turn 0-1 block, neutral acks, persistent suppress) ---


def test_laugh_budget_blocks_turn_0_and_1_and_enforces_cooldown_3_and_max_3_per_300s():
    now = {"t": 0.0}
    budget = LaughBudget(clock=lambda: now["t"])
    assert budget.max_per_window == 3
    assert budget.window_s == 300.0
    assert budget.min_turn_gap == 3
    assert budget.min_turn_index == 2

    # Turn 0 (greeting) and Turn 1 (first reply): laughter blocked
    assert sanitize_tts("[laughter] Hey there!", keep_laughter=True, laugh_budget=budget) == "Hey there!"
    assert sanitize_tts("[laughter] Nice to meet you!", keep_laughter=True, laugh_budget=budget) == "Nice to meet you!"

    # Turn 2: first laugh allowed (max 1 per reply: second laugh in same reply stripped)
    budget.set_turn_context(caller_text="My cat jumped right into the flour bag today!")
    assert sanitize_tts("[laughter] Oh no, [laughter] really?", keep_laughter=True, laugh_budget=budget) == "[laughter] Oh no, really?"

    # Turns 3 and 4: cooldown=3 requires >= 2 laugh-free turns between laughs (indices 3 and 4 blocked)
    for _ in (3, 4):
        budget.set_turn_context(caller_text="And then he tracked white paw prints everywhere!")
        assert sanitize_tts("[laughter] That is wild.", keep_laughter=True, laugh_budget=budget) == "That is wild."

    # Turn 5 (gap = 5 - 2 = 3): second laugh allowed
    budget.set_turn_context(caller_text="He looked so proud of himself too!")
    assert sanitize_tts("[laughter] Classic cat.", keep_laughter=True, laugh_budget=budget) == "[laughter] Classic cat."

    # Turns 6, 7 blocked; Turn 8: third laugh allowed
    for _ in (6, 7):
        budget.set_turn_context(caller_text="I had to mop the kitchen twice.")
        assert sanitize_tts("[laughter] Oh man.", keep_laughter=True, laugh_budget=budget) == "Oh man."
    budget.set_turn_context(caller_text="Then he jumped right back on the counter!")
    assert sanitize_tts("[laughter] No way!", keep_laughter=True, laugh_budget=budget) == "[laughter] No way!"

    # Turns 9, 10, 11: window cap (3 / 300s) reached -> Turn 11 blocked even after cooldown!
    for _ in (9, 10, 11):
        budget.set_turn_context(caller_text="Best comedy show in town.")
        assert sanitize_tts("[laughter] Haha true.", keep_laughter=True, laugh_budget=budget) == "Haha true."

    # Advance clock past 300 s window -> next laugh unlocks cleanly
    now["t"] = 305.0
    budget.set_turn_context(caller_text="He finally fell asleep in the laundry basket.")
    assert sanitize_tts("[laughter] Earned a nap.", keep_laughter=True, laugh_budget=budget) == "[laughter] Earned a nap."


def test_laugh_budget_blocks_neutral_short_acks_and_setbacks():
    for ack in ("Right", "Right.", "Yeah", "That's fair.", "Fair enough", "Okay", "Makes sense", "Sure"):
        assert is_neutral_short_ack(ack) is True
    for rich in ("My dog just stole a whole pizza off the table!", "Wait, did that really happen?"):
        assert is_neutral_short_ack(rich) is False

    budget = LaughBudget(min_turn_index=0)
    # Neutral short ack blocks giggle
    assert budget.set_turn_context(caller_text="Right.") == "neutral_ack"
    assert sanitize_tts("[laughter] I'm a fast learner.", keep_laughter=True, laugh_budget=budget) == "I'm a fast learner."
    assert budget.set_turn_context(caller_text="That's fair.") == "neutral_ack"
    assert sanitize_tts("[laughter] Totally.", keep_laughter=True, laugh_budget=budget) == "Totally."

    # Setback blocks giggle
    assert budget.set_turn_context(caller_text="I got laid off this morning and I'm stressed.") == "bad_news"
    assert sanitize_tts("[laughter] I'm so sorry.", keep_laughter=True, laugh_budget=budget) == "I'm so sorry."

    # BM blocked moves & tones block giggle
    assert budget.set_turn_context(caller_text="Tell me more", move="plain_repair") == "move:plain_repair"
    assert sanitize_tts("[laughter] Got it.", keep_laughter=True, laugh_budget=budget) == "Got it."
    assert budget.set_turn_context(caller_text="Tell me more", top_tone="frustrated") == "tone:frustrated"
    assert sanitize_tts("[laughter] Got it.", keep_laughter=True, laugh_budget=budget) == "Got it."
    assert budget.set_turn_context(caller_text="Tell me more", friction_override=True) == "friction_override"
    assert sanitize_tts("[laughter] Got it.", keep_laughter=True, laugh_budget=budget) == "Got it."


def test_laugh_budget_persistent_caller_suppression():
    for phrase in (
        "Too much.",
        "That's too much",
        "Your voice sounds weird.",
        "Can you dial it back?",
        "You sound like a Valley girl",
        "Stop laughing so much",
        "Tone it down please",
    ):
        assert is_caller_laugh_suppression(phrase) is True
    for benign in (
        "Not too much. Just relaxing and thinking about dinner.",
        "too much, but oh, I don't know.",
    ):
        assert is_caller_laugh_suppression(benign) is False

    budget = LaughBudget(min_turn_index=0)
    assert budget.set_turn_context(caller_text="Too much.") == "caller_suppressed"
    assert budget.caller_suppressed is True
    assert sanitize_tts("[laughter] Got it, I'll dial it back.", keep_laughter=True, laugh_budget=budget) == "Got it, I'll dial it back."

    # Subsequent funny turns STILL suppress laughter persistently for the rest of the call
    assert budget.set_turn_context(caller_text="Anyway my dog ate my homework haha") == "caller_suppressed"
    assert sanitize_tts("[laughter] Oh really?", keep_laughter=True, laugh_budget=budget) == "Oh really?"


def test_laugh_budget_compatible_with_drama3_stage_tags_and_preserves_non_laugh_cues():
    budget = LaughBudget(min_turn_index=0, min_turn_gap=3)

    # First Drama 3 reply: keeps [chuckles] (1 laugh allowed), strips second [giggles], keeps non-laugh [sighs]
    budget.set_turn_context(caller_text="My roommate burnt water boiling pasta!")
    out1 = sanitize_tts("[chuckles] How do you even [giggles] do that? [sighs] Classic.", keep_stage_tags=True, laugh_budget=budget)
    assert out1 == "[chuckles] How do you even do that? [sighs] Classic."

    # Next turn (cooldown active): [laughs]/[chuckles]/[giggles] stripped, but [whispering] and [gasp] pass cleanly!
    budget.set_turn_context(caller_text="And then the smoke alarm went off!")
    out2 = sanitize_tts("[laughs] No! [gasp] [whispering] Did the neighbors hear?", keep_stage_tags=True, laugh_budget=budget)
    assert out2 == "No! [gasp] [whispering] Did the neighbors hear?"


def test_tts_sanitizer_char_by_char_matches_whole_string_with_laugh_budget():
    raw = "[laughter] Oh man, [laughter] that's wild!"
    b1 = LaughBudget(min_turn_index=0)
    b2 = LaughBudget(min_turn_index=0)
    whole = sanitize_tts(raw, keep_laughter=True, laugh_budget=b1)
    cleaner = TtsSanitizer(keep_laughter=True, laugh_budget=b2)
    streamed = "".join(cleaner.feed(ch) for ch in raw) + cleaner.flush()
    assert whole == streamed == "[laughter] Oh man, that's wild!"
    assert b1.turn_index == b2.turn_index == 1 and b1.last_turn_had_laugh is True


# --- 2. Early STT Farewell-Hallucination Guard ---


def test_early_farewell_guard_saves_short_early_hallucination_and_allows_confirmation():
    now = {"t": 0.0}
    guard = FarewellGuard(clock=lambda: now["t"])
    cfg = config({})

    # At 35 s, Turn 2: STT hallucinates "Bye bye." (<= 3 words, < 90s, < 4 turns) -> CONFIRM, do NOT end call!
    now["t"] = 35.0
    assert is_ambiguous_early_farewell("Bye bye.", caller_turns=2, elapsed_s=35.0) is True
    assert guard.should_end_call("Bye bye.", caller_turns=2) is False
    assert guard.pending_confirm_turn == 2

    # Caller clarifies "No, I asked what about you?" -> clears confirmation, continues normal conversation
    assert guard.evaluate("No, I asked what about you?", caller_turns=3) == "none"
    assert guard.pending_confirm_turn is None

    # Turn 2 in a fresh call where caller ACTUALLY wants to leave and confirms on next turn:
    guard2 = FarewellGuard(clock=lambda: now["t"])
    note1 = turn_note("Bye.", "room-2", cfg, farewell_guard=guard2, caller_turns=2, elapsed_s=35.0)
    assert note1 == GOODBYE_CONFIRM
    note2 = turn_note("Yeah, gotta run, bye.", "room-3", cfg, farewell_guard=guard2, caller_turns=3, elapsed_s=42.0)
    assert note2 == GOODBYE


def test_early_farewell_guard_allows_explicit_multiword_and_late_goodbyes_immediately():
    cfg = config({})
    # Explicit multi-word goodbye even at 30 s, Turn 2 -> allowed on first hit
    g1 = FarewellGuard(started_at=0.0, clock=lambda: 30.0)
    assert turn_note("Okay, I gotta go now, talk to you later.", "r-2", cfg, farewell_guard=g1, caller_turns=2) == GOODBYE

    # Explicit farewell phrase even at 3 words ("I gotta go") -> allowed on first hit
    g2 = FarewellGuard(started_at=0.0, clock=lambda: 30.0)
    assert g2.should_end_call("I gotta go.", caller_turns=2) is True

    # Late call (>= 90 s AND >= 4 turns): short "Bye." -> allowed immediately
    g3 = FarewellGuard(started_at=0.0, clock=lambda: 120.0)
    assert turn_note("Bye.", "r-5", cfg, farewell_guard=g3, caller_turns=5) == GOODBYE

    # Still early by turns (< 4 turns even at 100 s) OR by time (< 90 s even at 5 turns) -> guarded on hit 1
    assert is_ambiguous_early_farewell("Bye bye.", caller_turns=2, elapsed_s=100.0) is True
    assert is_ambiguous_early_farewell("Bye bye.", caller_turns=5, elapsed_s=50.0) is True


def test_early_farewell_guard_ignores_small_talk_good_day_questions():
    cfg = config({})
    # Interrogative / past-tense small talk MUST NOT match parting wishes or disable early-farewell confirmation
    for small_talk in (
        "Did you have a good day?",
        "Do you have a nice evening planned?",
        "Are you having a great day?",
        "Hope you had a lovely weekend.",
        "Have a good day?",
    ):
        assert is_explicit_parting_wish(small_talk) is False

    # Genuine declarative parting wishes ARE recognized
    for wish in ("Have a good day.", "Have a great night!", "Have a lovely evening."):
        assert is_explicit_parting_wish(wish) is True

    # "Did you have a good day?" followed by "Bye bye." at 41 s MUST still emit GOODBYE_CONFIRM!
    now = {"t": 15.0}
    guard = FarewellGuard(started_at=0.0, clock=lambda: now["t"])
    assert guard.evaluate("Did you have a good day?", caller_turns=1) == "none"
    assert guard.wind_down_seen is False
    now["t"] = 41.0
    assert turn_note("Bye bye.", "room-2", cfg, farewell_guard=guard, caller_turns=2) == GOODBYE_CONFIRM

    # By contrast, a genuine declarative parting wish followed by "Bye bye." allows immediate goodbye
    guard_real = FarewellGuard(started_at=0.0, clock=lambda: 41.0)
    assert guard_real.evaluate("Okay, have a good night.", caller_turns=1) == "none"
    assert guard_real.wind_down_seen is True
    assert turn_note("Bye bye.", "room-2", cfg, farewell_guard=guard_real, caller_turns=2) == GOODBYE


# --- 3. nudge() Active-Speech Guard & Layer A Agent Wiring ---


def test_nudge_blocked_while_caller_speaking_or_paused_speech_pending():
    class _FakeSession:
        def __init__(self, *, user_state="away", paused=None):
            self.user_state = user_state
            self._activity = SimpleNamespace(_paused_speech=paused)
            self.prompts = []

        def _is_closing(self):
            return False

        def generate_reply(self, instructions):
            self.prompts.append(instructions)
            return SimpleNamespace(add_done_callback=lambda cb: None)

        def reset_away_timer(self):
            pass

    # Caller speaking -> blocked
    s1 = _FakeSession(user_state="speaking")
    said1 = {"n": 0, "heard": True}
    assert nudge(s1, said1, logging.getLogger("t"), lambda: None) is None
    assert not s1.prompts and said1["n"] == 0

    # Paused speech handle pending -> blocked
    s2 = _FakeSession(user_state="away", paused=SimpleNamespace(handle=object()))
    said2 = {"n": 0, "heard": True}
    assert nudge(s2, said2, logging.getLogger("t"), lambda: None) is None
    assert not s2.prompts and said2["n"] == 0

    # Idle away -> fires normally
    s3 = _FakeSession(user_state="away", paused=None)
    said3 = {"n": 0, "heard": True}
    assert nudge(s3, said3, logging.getLogger("t"), lambda: None) == NEXT_WORD
    assert said3["n"] == 1


def test_layer_a_config_and_agent_wiring(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    cfg_default = config({})
    assert cfg_default["TURN_HOLD"] is True
    assert cfg_default["TURN_HOLD_MIN_S"] == 0.55
    assert cfg_default["TURN_HOLD_MAX_S"] == 1.50
    assert cfg_default["TURN_HOLD_THRESHOLD"] == 0.055
    assert cfg_default["STT_ENDPOINTING_MS"] == 150
    assert cfg_default["SILENCE_NUDGE_S"] == 12.0
    assert cfg_default["BACKGROUND_GATE"] is True
    assert cfg_default["BACKGROUND_GATE_MARGIN_DB"] == 6.0
    assert cfg_default["BACKGROUND_GATE_LISTEN_MARGIN_DB"] == 14.0
    assert cfg_default["WORDS_PAUSE"] is True
    assert cfg_default["LAUGH_BUDGET"] is True
    assert cfg_default["EARLY_FAREWELL_GUARD"] is True

    # Deepgram receives endpointing_ms=150 by default and honors override
    dg = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k"}))
    assert dg._opts.endpointing_ms == 150 and dg._opts.punctuate is True and dg._opts.interim_results is True
    dg400 = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k", "STT_ENDPOINTING_MS": "400"}))
    assert dg400._opts.endpointing_ms == 400

    # Validation bounds
    with pytest.raises(ValueError, match="STT_ENDPOINTING_MS"):
        config({"STT_ENDPOINTING_MS": "50"})
    with pytest.raises(ValueError, match="TURN_HOLD_MAX_S"):
        config({"TURN_HOLD_MIN_S": "2.0", "TURN_HOLD_MAX_S": "1.0"})

    # make_turn_handling builds dynamic LinguisticTurnDetector with preemptive_tts=False
    th = agent.make_turn_handling(cfg_default)
    assert isinstance(th["turn_detection"], LinguisticTurnDetector)
    assert isinstance(th["turn_detection"], inference.TurnDetector)
    assert th["endpointing"] == {"mode": "dynamic", "min_delay": 0.55, "max_delay": 1.50}
    assert th["preemptive_generation"]["preemptive_tts"] is False
    assert th["interruption"]["mode"] == "vad" and th["interruption"]["resume_false_interruption"] is True

    # TURN_HOLD=0 falls back cleanly to stock TurnDetector
    th_off = agent.make_turn_handling(config({"TURN_HOLD": "0"}))
    assert type(th_off["turn_detection"]) is inference.TurnDetector
    assert "endpointing" not in th_off


def test_call_stt_node_observes_transcripts_for_batch_and_streaming(monkeypatch):
    det = LinguisticTurnDetector(version="v1-mini", local_fallback=True, unlikely_threshold=0.055)

    async def fake_stt_node(self, audio, model_settings):
        yield SimpleNamespace(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SimpleNamespace(text="So I went to the", end_time=1.0, words=[])],
        )

    monkeypatch.setattr(Agent.default, "stt_node", staticmethod(fake_stt_node))
    call = agent.Call("room-1", "Persona", turn_detector=det, streaming_stt=False, cfg=config({}))

    async def run():
        out = []
        async for ev in call.stt_node([], SimpleNamespace()):
            out.append(ev)
        return out

    events = asyncio.run(run())
    assert len(events) == 1
    assert det.current_transcript == "So I went to the"
