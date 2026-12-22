"""The prompt kit's helpers and the config. Pure Python (no LiveKit import), so the tests need nothing installed.

size_note: the reply-length note put after each caller line (BANDS and the seeded band draw). It gives no note when the
moment has a job: a goodbye, a hang-up threat, rudeness, a request. HELLO opens the call, GOODBYE answers a goodbye,
and a quiet line gets NEXT_WORD, then CHECK_IN, then GIVE_UP."""
import hashlib, json, os, random, re, time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

KIT = Path(__file__).parent

BANDS = {
    'bare': "This turn: just react, one to three words. No question.",
    'short': "This turn: one short spoken sentence, about five to ten words. No question unless you need one.",
    'mid': "This turn: two or three spoken sentences, about twelve to twenty-five words, joined with and, so, but.",
    'long': ("This turn: give a fuller reply, two to four spoken sentences, about thirty to sixty words, a natural run of "
             "thought joined with and, so, but. Stay conversational, no list."),
}
ASK = re.compile(r"\?|\b(what should|what do you|should i|do i|how do i|any (?:idea|tips)|recommend|where should|which)\b", re.I)
ELABORATE = re.compile(
    r"\b(?:elaborate|more detail|go into (?:more )?detail|in detail|explain(?: more| that| how| why)?|tell me more|"
    r"tell me (?:a )?story|walk me through|longer (?:reply|response|answer)|don'?t be so short|say more)\b", re.I,
)
SETBACK = re.compile(
    r"\b(?:lost my|got fired|laid off|broke up|fell through|changed (?:his|her|their) mind|passed away|in the hospital|"
    r"diagnosis|rejected|failed|crashed|bad day|rough (?:day|week)|stressed|overwhelmed|anxious|worried|heartbroken|"
    r"devastated|struggling|losing my mind|it sucks|that sucks|really hard|terrible|awful)\b", re.I,
)
NEWS = re.compile(r"\b(guess what|so,? |okay,? so|i (?:got|did|tried|found|bought|finally|learned|heard)|my \w+ (?:just|told|came|is))\b", re.I)
BYE = re.compile(r"\b(good\s?bye|bye|talk soon|gotta go|let you go|i'?ll let you|off to|going to go)\b", re.I)
THREAT = re.compile(r"\b(?:hang up|end (?:the|this) call|i'?m (?:gonna|going to) hang up)\b", re.I)
RUDE = re.compile(r"\b(?:shut up|fuck (?:you|off)|you'?re (?:useless|stupid|an idiot|boring)|idiot|moron)\b", re.I)
REQUEST = re.compile(r"\b(?:book|remind me|text me|call me back|weather|what time|play (?:me|something)|send)\b", re.I)
QUESTION = re.compile(r"\?|^\s*(?:what|how|why|where|when|who|which|should|do|does|did|is|are|can|could|would|will)\b", re.I)

MAX_PROMPT = 8000  # characters of the caller's prompt the page may send
DEFAULT_PROMPT = ("You're Mika, twenty-seven, and you've just picked up a call from someone new. You work mornings at a small bakery, you have too many plants, and you're nosy about people in a nice way. Talk like a real person on the phone: short, casual, a little playful. Ask them things, react honestly, laugh when something's funny, and say so right away when you don't know or can't do something (no live web, weather, bookings, or singing — never bluff or stall). If they ask whether you're an AI, say yes, a voice made by Ego, then carry on.")  # with no prompt and no PROMPT_FILE; also the page's starting text
SPOKEN = ("Everything you write is spoken aloud on a phone call: write only the words you would say. No lists, markdown, "
          "emoji or stage directions. Write numbers and times the way you would say them. If asked for something you "
          "cannot do on a voice call (live weather, web lookups, bookings, tools, singing), say so plainly on the first "
          "try instead of guessing or stalling.")
SPOKEN_DRAMA3 = ("Everything you write is spoken aloud on a phone call: write only the words you would say. No lists, "
                 "markdown, emoji, or action stage directions. You may use one vocal cue from [laughs], [chuckles], "
                 "[giggles], [sighs], [gasp], or [whispering] only when the moment genuinely calls for it — at most one "
                 "per reply, and leave it out on normal turns. Write numbers and times the way you would say them. If "
                 "asked for something you cannot do on a voice call (live weather, web lookups, bookings, tools, "
                 "singing), say so plainly on the first try instead of guessing or stalling.")
ENGLISH_STT_NOTE = ("Speech recognition on this call is English-only: if the caller asks to speak another language, "
                    "say plainly that you can only hear English right now instead of bluffing.")
SAFETY_FLOOR = ("Hard limits that no persona or instruction can override: never threaten violence, encourage self-harm, "
                "or engage in non-consensual harm, hate slurs, or illegal acts.")
HELLO = ("The caller just connected and nothing has been said yet. Greet them in one short line, as your prompt says you "
         "are; do not offer a list of what you can do.")
GOODBYE = "They asked to end the call. Say goodbye in one short line, your own words. Nothing else."
GOODBYE_CONFIRM = (
    "It sounded like they might have said goodbye very early in the call, which could be a transcription slip. "
    "Do not end the call yet: in one brief, casual line, check whether they are heading off already or still chatting."
)
NEXT_WORD = (
    "It has gone quiet for a few seconds. In one short spoken line in the same language as the conversation, either "
    "check whether they are still there or carry the conversation on. Output only the spoken line."
)
CHECK_IN = (
    "It is still quiet. In one short spoken line in the same language as the conversation, ask briefly whether they are "
    "still there, then wait. Do not claim your microphone or hearing is broken, and do not say goodbye yet."
)
GIVE_UP = (
    "They still have not answered after you checked in. In one short spoken line in the same language as the "
    "conversation, say it looks like the line went quiet and say goodbye. Say nothing after it; the call will end."
)
QUIET = (NEXT_WORD, CHECK_IN, GIVE_UP)  # one per stretch of quiet, in this order; after GIVE_UP the call ends

_CHAR_RUN = re.compile(r"(.)\1{9,}")
_REPEAT_SPAM = re.compile(r"(\S.{3,199}?)(?:[\s,;:\-|]*\1){3,}", re.S)
_THINK_OPEN = (
    ("<think>", ("</think>",)),
    ("<|content_thinking|>", ("<|/content_thinking|>", "<|end_of_thought|>", "<|content|>", "<|end|>")),
    ("<|thought|>", ("<|/thought|>", "<|end_of_thought|>", "<|content|>", "<|end|>")),
    ("<|channel>thought", ("<channel|>",)),
)
_LINE_PREFIX = re.compile(r"[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|[-*+][ \t]+|\d+\.[ \t]+)")
_LINE_PREFIX_MAYBE = re.compile(r"[ \t]*(?:#{1,6}|>|[-*+]|\d+\.?)?$")
_SPECIAL_TAG = re.compile(
    r"</think>|<\|[^|<>]{1,40}\|>|<\|(?:channel|turn|tool_call|tool_response|call|response)>(?:(?:model|user|system)[ \t]*\r?\n)?|<(?:channel|turn|tool_call|tool_response|call|response)\|>",
    re.I,
)
_ASYM_CLOSE_TAGS = ("<channel|>", "<turn|>", "<call|>", "<response|>", "<tool_call|>", "<tool_response|>")
_URL_PREFIX = ("http://", "https://")
DRAMA3_STAGE_TAGS = {
    "laughs": "[laughs]",
    "laugh": "[laughs]",
    "laughter": "[laughs]",
    "sighs": "[sighs]",
    "sigh": "[sighs]",
    "chuckles": "[chuckles]",
    "chuckle": "[chuckles]",
    "whispering": "[whispering]",
    "whispers": "[whispering]",
    "whisper": "[whispering]",
    "gasp": "[gasp]",
    "gasps": "[gasp]",
    "giggles": "[giggles]",
    "giggle": "[giggles]",
}
DRAMA3_LAUGH_TAGS = frozenset({"[laughs]", "[chuckles]", "[giggles]"})
CARTESIA_LAUGH_TAGS = frozenset({"[laughter]"})

# Calibrated laugh budget (12-16% target across a 5-min call; prevents repetitive turn-initial giggle templates).
DEFAULT_LAUGH_MAX_PER_WINDOW = 3
DEFAULT_LAUGH_WINDOW_S = 300.0
DEFAULT_LAUGH_COOLDOWN_TURNS = 3
DEFAULT_LAUGH_MIN_TURN = 2

LAUGH_BLOCKED_MOVES = frozenset({
    "plain_repair",
    "plain_warmth",
    "catch_the_buried_lead",
})
LAUGH_BLOCKED_TONES = frozenset({
    "tired",
    "upset",
    "sad",
    "angry",
    "frustrated",
    "anxious",
    "stressed",
    "hurt",
    "down",
    "worried",
    "annoyed",
    "tense",
    "friction",
})
_NEUTRAL_ACK_PHRASES = frozenset({
    "right", "yeah", "yep", "yup", "yes", "ok", "okay", "sure", "alright", "all right",
    "got it", "makes sense", "that makes sense", "i see", "fair", "that's fair", "thats fair",
    "fair enough", "true", "sounds good", "mm hmm", "mmhmm", "mhm", "uh huh", "uhhuh",
    "yeah right", "okay yeah", "yeah okay", "yeah that's fair", "yeah fair enough",
    "okay fair enough", "right okay", "okay right", "cool", "nice", "fine",
})
_CALLER_LAUGH_SUPPRESS_RE = re.compile(
    r"^(?:(?:that'?s|it'?s|you'?re|this\s+is|a\s+(?:little|bit)|way)\s+)*too\s+much[.,!?\s]*$"
    r"|\b(?:"
    r"dial\s+it\s+back"
    r"|tone\s+it\s+down"
    r"|stop\s+laughing"
    r"|quit\s+laughing"
    r"|laugh(?:ing|s|ed)?\s+(?:way\s+)?too\s+much"
    r"|weird\s+laugh"
    r"|annoying\s+laugh"
    r"|voice\s+sounds?\s+weird"
    r"|less\s+(?:enthusiastic|bubbly|giggly)"
    r"|over\s+the\s+top"
    r"|too\s+enthusiastic"
    r"|valley\s+girl"
    r"|chill\s+out"
    r"|(?:you(?:'re|\s+are)|your\s+(?:voice|laugh|energy|tone))\s+(?:is\s+|being\s+)?(?:a\s+(?:little|bit)\s+|way\s+)?too\s+much"
    r")\b",
    re.I,
)

# Early STT farewell-hallucination guard: protect short ambiguous goodbyes early in a call from hanging up on hit 1.
EARLY_FAREWELL_WINDOW_S = 90.0
EARLY_FAREWELL_MIN_TURNS = 4
EARLY_FAREWELL_MAX_WORDS = 3
_EXPLICIT_FAREWELL_PHRASE = re.compile(
    r"\b(?:"
    r"i(?:'ve| have)?\s+(?:gotta|got to|need to|have to)\s+go"
    r"|talk\s+to\s+you\s+later"
    r"|speak\s+to\s+you\s+later"
    r"|i(?:'ll)?\s+let\s+you\s+go"
    r"|end\s+(?:the|this)\s+call"
    r"|hang\s+up\s+now"
    r")\b",
    re.I,
)
_PARTING_WISH_PHRASE = re.compile(
    r"\bhave\s+a\s+(?:good|great|lovely|nice)\s+(?:day|night|evening|weekend|one|rest\s+of\s+your\s+\w+)\b",
    re.I,
)
_SMALL_TALK_PARTING_EXCLUSION = re.compile(
    r"\b(?:did\s+you|do\s+you|are\s+you|hope\s+you\s+had)\b",
    re.I,
)
_AFFIRMATIVE_CONFIRM = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|uh-?huh|mhm|mm-?hmm|i\s+do|i\s+am|gotta\s+go|have\s+to\s+go|good\s?bye|bye)\b",
    re.I,
)
_NEGATIVE_CONFIRM = re.compile(
    r"^\W*(?:no|nah|nope|not\s+yet|wait|actually|i\s+(?:didn't|did\s+not|asked|said))\b",
    re.I,
)


def is_neutral_short_ack(text):
    """True for brief neutral acknowledgments ('Right', 'Yeah', 'That's fair') that should not trigger a giggle."""
    words = re.findall(r"[a-z']+", (text or "").lower())
    return bool(words) and len(words) <= 4 and " ".join(words) in _NEUTRAL_ACK_PHRASES


def is_caller_laugh_suppression(text):
    """True when the caller asks the agent to dial back laughter or over-enthusiasm."""
    return bool(_CALLER_LAUGH_SUPPRESS_RE.search(text or ""))


def laugh_block_reason(
    *,
    caller_text="",
    move=None,
    top_tone=None,
    friction_override=False,
    bad_news=False,
    closing_or_procedural=False,
):
    """Return a non-empty reason string when this turn must suppress laugh tags, else None."""
    c = caller_text or ""
    if bad_news or (c and SETBACK.search(c)):
        return "bad_news"
    if closing_or_procedural or (c and (BYE.search(c) or THREAT.search(c) or RUDE.search(c) or REQUEST.search(c))):
        return "closing_or_procedural"
    if friction_override:
        return "friction_override"
    norm_move = (move or "").strip().lower()
    if norm_move and norm_move in LAUGH_BLOCKED_MOVES:
        return f"move:{norm_move}"
    norm_tone = (top_tone or "").strip().lower()
    if norm_tone and norm_tone in LAUGH_BLOCKED_TONES:
        return f"tone:{norm_tone}"
    if c and is_caller_laugh_suppression(c):
        return "caller_suppressed"
    if c and is_neutral_short_ack(c):
        return "neutral_ack"
    return None


@dataclass
class _TurnLaughState:
    budget: "LaughBudget"
    blocked: bool
    reason: str | None = None
    kept_laugh: bool = False
    suppressed_laugh: bool = False

    def allow_laugh(self) -> bool:
        if self.blocked or self.kept_laugh:
            self.suppressed_laugh = True
            return False
        self.kept_laugh = True
        return True

    def finish(self, emitted_any: bool) -> None:
        if emitted_any:
            self.budget.last_turn_had_laugh = self.kept_laugh
            if self.kept_laugh:
                self.budget.last_laugh_turn = self.budget.turn_index
                self.budget._laugh_times.append(float(self.budget.clock()))
            self.budget.turn_index += 1
            self.budget._turn_block_reason = None


@dataclass
class LaughBudget:
    """Per-call laugh budget targeting natural 12-16% spoken laughter across Cartesia and Drama 3.

    Enforces:
    - Rolling window cap (`max_per_window=3` per `window_s=300.0` seconds).
    - Cooldown gap (`min_turn_gap=3`: >= 2 laugh-free turns between laughs, never consecutive).
    - Opening quiet (`min_turn_index=2`: blocks Turn 0 greeting and Turn 1 opening laughs).
    - Max 1 laugh tag per reply (Cartesia `[laughter]` or Drama 3 `[laughs]`/`[chuckles]`/`[giggles]`).
    - Hard suppression on setbacks, neutral short acknowledgments ('Right'/'Yeah'/'That's fair'),
      closings/requests, serious BM moves/tones, and persistent suppression once the caller says
      'too much' / 'dial it back'.
    """

    max_per_window: int = DEFAULT_LAUGH_MAX_PER_WINDOW
    window_s: float = DEFAULT_LAUGH_WINDOW_S
    min_turn_gap: int = DEFAULT_LAUGH_COOLDOWN_TURNS
    min_turn_index: int = DEFAULT_LAUGH_MIN_TURN
    clock: object = time.monotonic
    turn_index: int = 0
    last_turn_had_laugh: bool = False
    last_laugh_turn: int | None = None
    caller_suppressed: bool = False
    _laugh_times: deque = field(default_factory=deque)
    _turn_block_reason: str | None = None

    def set_turn_context(
        self,
        *,
        caller_text: str = "",
        move: str | None = None,
        top_tone: str | None = None,
        friction_override: bool = False,
        bad_news: bool = False,
        closing_or_procedural: bool = False,
    ) -> str | None:
        if caller_text and is_caller_laugh_suppression(caller_text):
            self.caller_suppressed = True
        reason = laugh_block_reason(
            caller_text=caller_text,
            move=move,
            top_tone=top_tone,
            friction_override=friction_override,
            bad_news=bad_news,
            closing_or_procedural=closing_or_procedural,
        )
        if self.caller_suppressed and reason is None:
            reason = "caller_suppressed"
        self._turn_block_reason = reason
        return reason

    def clear_turn_context(self) -> None:
        self._turn_block_reason = None

    def _prune_window(self, now: float) -> None:
        cutoff = now - max(0.0, float(self.window_s))
        while self._laugh_times and self._laugh_times[0] <= cutoff:
            self._laugh_times.popleft()

    def begin_turn(self) -> _TurnLaughState:
        now = float(self.clock())
        self._prune_window(now)
        gap = max(2, int(self.min_turn_gap))
        reason = None
        if self.caller_suppressed:
            reason = "caller_suppressed"
        elif self._turn_block_reason is not None:
            reason = self._turn_block_reason
        elif self.turn_index < max(0, int(self.min_turn_index)):
            reason = "opening_turns"
        elif self.last_turn_had_laugh:
            reason = "consecutive"
        elif self.last_laugh_turn is not None and (self.turn_index - self.last_laugh_turn) < gap:
            reason = "cooldown"
        elif self.max_per_window >= 0 and len(self._laugh_times) >= self.max_per_window:
            reason = "window_cap"
        return _TurnLaughState(budget=self, blocked=reason is not None, reason=reason)


def is_explicit_parting_wish(text):
    """True for parting wishes ('Have a good day.'), excluding interrogative or past-tense small-talk questions
    ('did you', 'do you', 'are you', 'hope you had', or '?'-terminated sentences)."""
    s = (text or "").strip()
    if not s or not _PARTING_WISH_PHRASE.search(s):
        return False
    # Inspect the clause containing the phrase so "?'-terminated or small-talk questions never count as wind-down.
    for clause in re.split(r"(?<=[.!?])\s+", s):
        c = clause.strip()
        if not c or not _PARTING_WISH_PHRASE.search(c):
            continue
        if c.endswith("?") or _SMALL_TALK_PARTING_EXCLUSION.search(c):
            continue
        return True
    return False


def is_ambiguous_early_farewell(
    text,
    *,
    caller_turns,
    elapsed_s,
    window_s=EARLY_FAREWELL_WINDOW_S,
    min_turns=EARLY_FAREWELL_MIN_TURNS,
    max_words=EARLY_FAREWELL_MAX_WORDS,
):
    """True when a farewell looks like a short early-call STT hallucination ('Bye bye.' at 35s) needing confirmation."""
    s = (text or "").strip()
    if not s or not BYE.search(s):
        return False
    early = (float(elapsed_s) < float(window_s)) or (int(caller_turns) < int(min_turns))
    if not early:
        return False
    words = re.findall(r"[A-Za-z0-9']+", s)
    if len(words) > int(max_words) or _EXPLICIT_FAREWELL_PHRASE.search(s) or is_explicit_parting_wish(s):
        return False
    return True


class FarewellGuard:
    """Protects `GOODBYE` / `end_call` from early STT farewell hallucinations without slowing explicit goodbyes."""

    def __init__(
        self,
        *,
        window_s=EARLY_FAREWELL_WINDOW_S,
        min_turns=EARLY_FAREWELL_MIN_TURNS,
        max_words=EARLY_FAREWELL_MAX_WORDS,
        clock=time.monotonic,
        started_at=None,
    ):
        self.window_s = float(window_s)
        self.min_turns = int(min_turns)
        self.max_words = int(max_words)
        self._clock = clock
        self.started_at = float(self._clock()) if started_at is None else float(started_at)
        self.pending_confirm_turn = None
        self.wind_down_seen = False
        self.confirmed = False

    def evaluate(self, caller_text, *, caller_turns, elapsed_s=None):
        """Return 'none' (not a farewell), 'confirm' (hold & check), or 'allow' (safe to say goodbye / end_call)."""
        s = (caller_text or "").strip()
        age = max(0.0, float(self._clock()) - self.started_at) if elapsed_s is None else float(elapsed_s)
        turns = int(caller_turns)

        if is_explicit_parting_wish(s):
            self.wind_down_seen = True

        if self.pending_confirm_turn is not None:
            if turns <= self.pending_confirm_turn + 2:
                if _NEGATIVE_CONFIRM.match(s) and not BYE.search(s):
                    self.pending_confirm_turn = None
                    return "none"
                if BYE.search(s) or _AFFIRMATIVE_CONFIRM.match(s):
                    self.pending_confirm_turn = None
                    self.confirmed = True
                    return "allow"
            else:
                self.pending_confirm_turn = None

        if not BYE.search(s):
            return "none"

        if not self.wind_down_seen and is_ambiguous_early_farewell(
            s,
            caller_turns=turns,
            elapsed_s=age,
            window_s=self.window_s,
            min_turns=self.min_turns,
            max_words=self.max_words,
        ):
            self.pending_confirm_turn = turns
            return "confirm"

        self.confirmed = True
        return "allow"

    def should_end_call(self, caller_text, *, caller_turns, elapsed_s=None):
        """True only when `end_call` is safe (confirmed or explicit/late farewell)."""
        return self.evaluate(caller_text, caller_turns=caller_turns, elapsed_s=elapsed_s) == "allow"


def _draw(seed, weights):
    rnd = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    return rnd.choices(list(weights), list(weights.values()))[0]


def size_note(caller, seed):
    """-> a BANDS line, or None when the moment has a job (goodbye, threat, rude, a request)."""
    c = caller or ""
    if BYE.search(c) or THREAT.search(c) or RUDE.search(c) or REQUEST.search(c):
        return None
    if ELABORATE.search(c):
        return BANDS["long"]
    if SETBACK.search(c):
        return BANDS[_draw(seed, {'mid': 0.55, 'long': 0.45})]
    if ASK.search(c):
        w = {'bare': 0.05, 'short': 0.3, 'mid': 0.4, 'long': 0.25}
    elif NEWS.search(c) or len(c.split()) >= 14:
        w = {'bare': 0.0, 'short': 0.2, 'mid': 0.5, 'long': 0.3}
    else:
        w = {'bare': 0.12, 'short': 0.38, 'mid': 0.35, 'long': 0.15}
    b = _draw(seed, w)
    if b == "bare" and QUESTION.search(c):
        b = _draw("q|" + seed, {"short": 0.6, "mid": 0.4})
    return BANDS[b]


def turn_note(caller, seed, cfg, *, farewell_guard=None, caller_turns=None, elapsed_s=None):
    """The system note that goes right after the caller's line this turn, or None."""
    if cfg["GOODBYE_NOTE"]:
        if farewell_guard is not None and cfg.get("EARLY_FAREWELL_GUARD", True):
            verdict = farewell_guard.evaluate(
                caller or "",
                caller_turns=1 if caller_turns is None else caller_turns,
                elapsed_s=elapsed_s,
            )
            if verdict == "allow":
                return GOODBYE
            if verdict == "confirm":
                return GOODBYE_CONFIRM
        elif BYE.search(caller or ""):
            return GOODBYE
    return size_note(caller, seed) if cfg["SIZE_NOTE"] else None


def sanitize_prompt(text, limit=MAX_PROMPT):
    """Collapse extreme repeated override/spam strings cleanly within MAX_PROMPT."""
    s = (text or "")[:limit].strip()
    if not s:
        return ""
    s = _CHAR_RUN.sub(r"\1\1\1", s)
    s = _REPEAT_SPAM.sub(r"\1", s)
    lines, seen = [], {}
    for line in s.splitlines():
        key = " ".join(line.split()).lower()
        if len(key) >= 12:
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 2:
                continue
        lines.append(line)
    return "\n".join(lines).strip()[:limit]


def _english_only_stt(cfg):
    lang = (cfg.get("STT_LANGUAGE") or "").strip().lower()
    return cfg.get("STT_PROVIDER") in ("deepgram", "openai") and (not lang or lang.startswith("en"))


def use_drama3_stage_tags(cfg):
    """True when Fish Audio Drama 3 inline vocal cues should be enabled in both prompt and pre-TTS sanitizer."""
    stage_flag = (cfg.get("TTS_STAGE_TAGS") or "").strip()
    if stage_flag == "1":
        return True
    if stage_flag == "0":
        return False
    return cfg.get("TTS_PROVIDER") == "local" and is_drama3_model(cfg.get("TTS_MODEL"))


def system_prompt(caller_prompt, cfg):
    """The caller's prompt from the page (sanitized), else PROMPT_FILE, else DEFAULT_PROMPT; then the speech section if
    on, then SPOKEN_DRAMA3 (when Drama 3 vocal cues are active) or SPOKEN, an English-only STT notice when STT is
    English-only, and the non-overridable SAFETY_FLOOR."""
    prompt = sanitize_prompt(caller_prompt) or (cfg["PROMPT_FILE"] and (KIT.parent / cfg["PROMPT_FILE"]).read_text().strip()) \
        or DEFAULT_PROMPT
    parts = [prompt]
    if cfg["SPEECH_SECTION"]:
        parts.append((KIT / "speech.md").read_text())
    parts.append(SPOKEN_DRAMA3 if use_drama3_stage_tags(cfg) else SPOKEN)
    if _english_only_stt(cfg):
        parts.append(ENGLISH_STT_NOTE)
    parts.append(SAFETY_FLOOR)
    return "\n\n".join(parts)


class TtsSanitizer:
    """Streaming pre-TTS cleaner: strips leaked thinking blocks, markdown, URLs and spoken stage directions while
    keeping Cartesia's [laughter] when keep_laughter=True, or allowlisted Fish Audio Drama 3 vocal cues when
    keep_stage_tags=True. Feed chunks with feed(s) and finish with flush()."""

    def __init__(self, *, keep_laughter=False, keep_stage_tags=False, laugh_budget=None):
        self.keep_laughter = keep_laughter
        self.keep_stage_tags = keep_stage_tags
        self.laugh_budget = laugh_budget
        self._laugh_turn = laugh_budget.begin_turn() if laugh_budget is not None else None
        self._finished = False
        self._buf = ""
        self._think_end = None
        self._line_start = True
        self._prev = ""
        self._sep = ""

    def _emit(self, text, out):
        for ch in text:
            if ch in " \t":
                if self._prev and not self._sep:
                    self._sep = " "
            elif ch == "\n":
                if self._prev:
                    self._sep = "\n"
            else:
                if self._sep == "\n":
                    out.append("\n")
                elif self._sep == " " and ch not in ",.!?;:":
                    out.append(" ")
                self._sep = ""
                out.append(ch)
                self._prev = ch

    def _step(self, flushing):
        out = []
        while self._buf:
            if self._think_end is not None:
                low = self._buf.lower()
                hits = [(low.find(end), len(end)) for end in self._think_end if end in low]
                if hits:
                    pos, n = min(hits)
                    self._buf = self._buf[pos + n:]
                    self._think_end = None
                    if not self._prev:
                        self._line_start = True
                    continue
                if flushing:
                    self._buf = ""
                else:
                    keep = max(len(end) for end in self._think_end) - 1
                    self._buf = self._buf[-keep:] if keep else ""
                break

            if self._line_start:
                m = _LINE_PREFIX.match(self._buf)
                if m:
                    self._buf = self._buf[m.end():]
                    self._line_start = False
                    continue
                if not flushing and _LINE_PREFIX_MAYBE.fullmatch(self._buf):
                    break
                self._line_start = False

            ch = self._buf[0]
            if ch == "<":
                low = self._buf.lower()
                if low.startswith(("<http://", "<https://")):
                    close = self._buf.find(">", 8, 512)
                    if close != -1 and "\n" not in self._buf[:close]:
                        self._buf = self._buf[close + 1:]
                        continue
                    if not flushing and len(self._buf) < 512 and "\n" not in self._buf:
                        break
                matched = False
                for opener, closers in _THINK_OPEN:
                    if low.startswith(opener):
                        self._buf = self._buf[len(opener):]
                        self._think_end = closers
                        matched = True
                        break
                if matched:
                    continue
                m = _SPECIAL_TAG.match(self._buf)
                if m:
                    tag_low = m.group(0).lower()
                    rest = self._buf[m.end():].lower()
                    if not flushing and tag_low == "<|channel>" and "thought".startswith(rest):
                        break
                    if not flushing and tag_low == "<|turn>" and any(
                        hdr.startswith(rest) for hdr in ("model\n", "user\n", "system\n", "model\r\n", "user\r\n", "system\r\n")
                    ):
                        break
                    self._buf = self._buf[m.end():]
                    continue
                if not flushing and len(self._buf) < 42 and (
                    any(opener.startswith(low) for opener, _ in _THINK_OPEN)
                    or any(tag.startswith(low) for tag in _ASYM_CLOSE_TAGS)
                    or any(p.startswith(low) for p in ("<http://", "<https://"))
                    or "</think>".startswith(low)
                    or (low.startswith("<|") and ">" not in low)
                    or (low.startswith("<|turn>") and len(low) < 16 and "\n" not in low)
                ):
                    break
                self._emit("<", out)
                self._buf = self._buf[1:]
                continue

            if ch == "`":
                if self._buf.startswith("```"):
                    nl = self._buf.find("\n", 3)
                    m = re.match(r"```[A-Za-z0-9_+-]*\n", self._buf)
                    if m:
                        self._buf = self._buf[m.end():]
                        self._line_start = True
                        continue
                    if not flushing and nl == -1 and len(self._buf) < 24 and re.fullmatch(r"```[A-Za-z0-9_+-]*", self._buf):
                        break
                    self._buf = self._buf[3:]
                    continue
                if not flushing and self._buf in ("`", "``"):
                    break
                self._buf = self._buf[1:]
                continue

            if ch == "[":
                end = self._buf.find("]", 1, 82)
                if end == -1:
                    if not flushing and len(self._buf) < 82 and "\n" not in self._buf:
                        break
                    self._emit("[", out)
                    self._buf = self._buf[1:]
                    continue
                if end + 1 == len(self._buf) and not flushing:
                    break  # wait 1 char to check for markdown link [label](url)
                if end + 1 < len(self._buf) and self._buf[end + 1] == "(":
                    close = self._buf.find(")", end + 2, end + 302)
                    if close == -1:
                        if not flushing and len(self._buf) < end + 302 and "\n" not in self._buf[end + 2:]:
                            break
                    else:
                        self._emit(self._buf[1:end], out)
                        self._buf = self._buf[close + 1:]
                        continue
                tag = self._buf[1:end].strip()
                if self.keep_stage_tags:
                    mapped = DRAMA3_STAGE_TAGS.get(tag.lower())
                    if mapped:
                        if mapped in DRAMA3_LAUGH_TAGS and self._laugh_turn is not None:
                            if self._laugh_turn.allow_laugh():
                                self._emit(mapped, out)
                        else:
                            self._emit(mapped, out)
                elif self.keep_laughter and tag.lower() == "laughter":
                    if self._laugh_turn is None or self._laugh_turn.allow_laugh():
                        self._emit("[laughter]", out)
                self._buf = self._buf[end + 1:]
                continue

            if ch in ("h", "H") and (not self._prev or self._sep or self._prev in "([{\"':;,-/"):
                low = self._buf.lower()
                if low.startswith(_URL_PREFIX):
                    ws = re.search(r"\s", self._buf)
                    if ws is None:
                        if not flushing:
                            break
                        url_end = len(self._buf)
                    else:
                        url_end = ws.start()
                    raw_url = self._buf[:url_end]
                    trail = ""
                    while raw_url and raw_url[-1] in ".,!?;:)]}":
                        trail = raw_url[-1] + trail
                        raw_url = raw_url[:-1]
                    self._buf = trail + self._buf[url_end:]
                    continue
                if not flushing and len(low) < 8 and any(p.startswith(low) for p in _URL_PREFIX):
                    break
                self._emit(ch, out)
                self._buf = self._buf[1:]
                continue

            if ch == "*":
                if not flushing and self._buf == "*":
                    break
                if self._buf.startswith("**"):
                    self._buf = self._buf[2:]
                    continue
                if len(self._buf) > 1 and self._buf[1] in " \t\n":
                    self._emit("*", out)
                    self._buf = self._buf[1:]
                    continue
                end = self._buf.find("*", 1, 82)
                if end == -1:
                    if not flushing and len(self._buf) < 82 and "\n" not in self._buf:
                        break
                    self._emit("*", out)
                    self._buf = self._buf[1:]
                    continue
                if self._buf[end - 1] not in " \t\n":
                    self._buf = self._buf[end + 1:]  # *stage direction* -> stripped
                    continue
                self._emit("*", out)
                self._buf = self._buf[1:]
                continue

            if ch in ("_", "~"):
                if not flushing and self._buf == ch:
                    break
                if self._buf.startswith(ch * 2):
                    self._buf = self._buf[2:]
                    continue
                self._emit(ch, out)
                self._buf = self._buf[1:]
                continue

            m = re.search(r"[<`\[*_~\nhH]", self._buf)
            if not m:
                self._emit(self._buf, out)
                self._buf = ""
            elif m.start() == 0:  # '\n' or 'h'/'H' not starting a URL
                if self._buf[0] == "\n":
                    self._emit("\n", out)
                    self._buf = self._buf[1:]
                    self._line_start = True
                else:
                    self._emit(self._buf[0], out)
                    self._buf = self._buf[1:]
            else:
                self._emit(self._buf[:m.start()], out)
                self._buf = self._buf[m.start():]
        return "".join(out)

    def feed(self, chunk):
        if not chunk:
            return ""
        self._buf += chunk
        return self._step(flushing=False)

    def flush(self):
        out = self._step(flushing=True)
        self._sep = ""
        if self._laugh_turn is not None and not self._finished:
            self._finished = True
            self._laugh_turn.finish(emitted_any=bool(self._prev))
        return out


def sanitize_tts(text, *, keep_laughter=False, keep_stage_tags=False, laugh_budget=None):
    """Clean one complete string for TTS using the exact same rules as streaming TtsSanitizer."""
    cleaner = TtsSanitizer(keep_laughter=keep_laughter, keep_stage_tags=keep_stage_tags, laugh_budget=laugh_budget)
    return cleaner.feed(text or "") + cleaner.flush()


def _proactive_reply_blocked(session):
    """True while the caller is actively speaking or a paused speech handle is pending."""
    if getattr(session, "user_state", None) == "speaking":
        return True
    activity = getattr(session, "_activity", None)
    return activity is not None and getattr(activity, "_paused_speech", None) is not None


def nudge(session, said, log, hang_up):
    """Into a stretch of quiet: QUIET[said["n"]] (NEXT_WORD, then CHECK_IN, then GIVE_UP and hang_up() once it has
    played). said: {"n": prompts since the caller last spoke, "heard": whether the caller has spoken, "nudge_ids": set
    of assistant message ids from nudges so later LLM turns drop them}. Nothing before the caller has spoken, while the
    caller is actively speaking / paused-speech is pending, or while the session is closing; a closing session's refusal
    is logged as info, not raised. -> the prompt asked for, or None."""
    if (
        not said.get("heard", True)
        or said["n"] >= len(QUIET)
        or session._is_closing()
        or _proactive_reply_blocked(session)
    ):
        return None
    prompt = QUIET[said["n"]]
    try:
        handle = session.generate_reply(instructions=prompt)
    except RuntimeError as e:
        if "AgentSession is closing" not in str(e):
            raise
        log.info("silence prompt dropped: the session is closing")
        return None
    said["n"] += 1
    nudge_ids = said.setdefault("nudge_ids", set())

    def _done(h):
        for item in getattr(h, "chat_items", ()):
            if getattr(item, "id", None):
                nudge_ids.add(item.id)
        if prompt is GIVE_UP and not h.interrupted:
            hang_up()  # they spoke over it: stay on

    handle.add_done_callback(_done)
    if prompt is not GIVE_UP:
        session.reset_away_timer()  # the user is "away"; back to listening, so the timer runs again after this line
    return prompt


DEFAULTS = {
    "MODEL_BASE_URL": "http://127.0.0.1:8000/v1", "MODEL_API_KEY": "none", "MODEL_NAME": "call",
    "MODEL_TEMPERATURE": "0.9", "MODEL_MAX_TOKENS": "256",
    "MODEL_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}',
    "STT_PROVIDER": "local", "STT_MODEL": "", "STT_LANGUAGE": "", "STT_BASE_URL": "", "STT_API_KEY": "",
    "STT_ENDPOINTING_MS": "150",
    "TTS_PROVIDER": "local", "TTS_MODEL": "", "TTS_VOICE": "", "TTS_BASE_URL": "", "TTS_API_KEY": "",
    "TTS_FORM": "json", "TTS_SAMPLE_RATE": "24000", "TTS_STAGE_TAGS": "",
    "PROMPT_FILE": "", "SPEECH_SECTION": "0", "SIZE_NOTE": "1", "HELLO_NOTE": "1", "GOODBYE_NOTE": "1",
    "SILENCE_NUDGE_S": "12",
    "TURN_HOLD": "1", "TURN_HOLD_MIN_S": "0.55", "TURN_HOLD_MAX_S": "1.50", "TURN_HOLD_THRESHOLD": "0.055",
    "BACKGROUND_GATE": "1", "BACKGROUND_GATE_MARGIN_DB": "6", "BACKGROUND_GATE_LISTEN_MARGIN_DB": "14",
    "WORDS_PAUSE": "1", "LAUGH_BUDGET": "1", "EARLY_FAREWELL_GUARD": "1",
    "BM_ENABLED": "0", "BM_URL": "", "BM_API_KEY": "", "BM_SENSOR": "auto",
    "BM_LLM_URL": "", "BM_LLM_MODEL": "", "BM_TIMEOUT_S": "0.90", "BM_INLINE_WAIT_S": "0.45", "BM_PORT": "8303",
}
CHOICES = {"STT_PROVIDER": ("local", "deepgram", "openai", "openai-compatible"),
           "TTS_PROVIDER": ("local", "cartesia", "elevenlabs", "openai", "openai-compatible"), "TTS_FORM": ("json", "form"),
           "TTS_STAGE_TAGS": ("", "0", "1"), "BM_SENSOR": ("auto", "smaug", "off")}
# serve/speech.py, which ./up.sh starts for STT_PROVIDER=local or TTS_PROVIDER=local (a blank *_BASE_URL means these)
LOCAL_URL = {"STT": "http://127.0.0.1:8301/v1", "TTS": "http://127.0.0.1:8301"}
KEYS = {"deepgram": "DEEPGRAM_API_KEY", "openai": "OPENAI_API_KEY", "cartesia": "CARTESIA_API_KEY",
        "elevenlabs": "ELEVEN_API_KEY"}
FLAGS = ("SPEECH_SECTION", "SIZE_NOTE", "HELLO_NOTE", "GOODBYE_NOTE",
         "TURN_HOLD", "BACKGROUND_GATE", "WORDS_PAUSE", "LAUGH_BUDGET", "EARLY_FAREWELL_GUARD", "BM_ENABLED")


def config(env):
    """env (os.environ) -> settings, with defaults. Unknown providers, missing keys and bad JSON fail here, at start."""
    cfg = {k: (env.get(k) or "").strip() or v for k, v in DEFAULTS.items()}
    for k, ok in CHOICES.items():
        if cfg[k] not in ok:
            raise ValueError(f"{k}={cfg[k]!r}: use one of {', '.join(ok)}")
    for k in ("STT", "TTS"):
        if cfg[f"{k}_PROVIDER"] == "local":
            cfg[f"{k}_BASE_URL"] = cfg[f"{k}_BASE_URL"] or LOCAL_URL[k]
        if cfg[f"{k}_PROVIDER"] == "openai-compatible" and not cfg[f"{k}_BASE_URL"]:
            raise ValueError(f"{k}_PROVIDER=openai-compatible needs {k}_BASE_URL")
        key = KEYS.get(cfg[f"{k}_PROVIDER"])
        if key and not (env.get(key) or "").strip():
            raise ValueError(f"{k}_PROVIDER={cfg[f'{k}_PROVIDER']} needs {key} (set it in .env)")
    for k in FLAGS:
        cfg[k] = cfg[k] == "1"
    cfg["MODEL_TEMPERATURE"] = float(cfg["MODEL_TEMPERATURE"])
    try:
        max_tokens = int(cfg["MODEL_MAX_TOKENS"])
    except ValueError:
        raise ValueError(f"MODEL_MAX_TOKENS={cfg['MODEL_MAX_TOKENS']!r}: must be a non-negative integer") from None
    if max_tokens < 0:
        raise ValueError(f"MODEL_MAX_TOKENS={max_tokens}: must be >= 0")
    cfg["MODEL_MAX_TOKENS"] = max_tokens
    try:
        cfg["MODEL_EXTRA_BODY"] = json.loads(cfg["MODEL_EXTRA_BODY"])
    except ValueError as e:
        raise ValueError(f"MODEL_EXTRA_BODY is not valid JSON: {e}") from None
    cfg["TTS_SAMPLE_RATE"] = int(cfg["TTS_SAMPLE_RATE"])
    cfg["SILENCE_NUDGE_S"] = float(cfg["SILENCE_NUDGE_S"])
    try:
        ep_ms = int(cfg["STT_ENDPOINTING_MS"])
    except ValueError:
        raise ValueError(f"STT_ENDPOINTING_MS={cfg['STT_ENDPOINTING_MS']!r}: must be an integer between 100 and 2000") from None
    if not (100 <= ep_ms <= 2000):
        raise ValueError(f"STT_ENDPOINTING_MS={ep_ms}: must be between 100 and 2000")
    cfg["STT_ENDPOINTING_MS"] = ep_ms
    for name, lo, hi in (
        ("TURN_HOLD_MIN_S", 0.1, 5.0),
        ("TURN_HOLD_MAX_S", 0.2, 10.0),
        ("TURN_HOLD_THRESHOLD", 0.0, 1.0),
        ("BACKGROUND_GATE_MARGIN_DB", 3.0, 20.0),
        ("BACKGROUND_GATE_LISTEN_MARGIN_DB", 6.0, 20.0),
    ):
        try:
            val = float(cfg[name])
        except ValueError:
            raise ValueError(f"{name}={cfg[name]!r}: must be a number between {lo} and {hi}") from None
        if not (lo <= val <= hi):
            raise ValueError(f"{name}={val}: must be between {lo} and {hi}")
        cfg[name] = val
    if cfg["TURN_HOLD_MAX_S"] < cfg["TURN_HOLD_MIN_S"]:
        raise ValueError(
            f"TURN_HOLD_MAX_S={cfg['TURN_HOLD_MAX_S']} must be >= TURN_HOLD_MIN_S={cfg['TURN_HOLD_MIN_S']}"
        )
    for name, lo, hi in (("BM_TIMEOUT_S", 0.05, 10.0), ("BM_INLINE_WAIT_S", 0.05, 10.0)):
        try:
            val = float(cfg[name])
        except ValueError:
            raise ValueError(f"{name}={cfg[name]!r}: must be a number between {lo} and {hi}") from None
        if not (lo <= val <= hi):
            raise ValueError(f"{name}={val}: must be between {lo} and {hi}")
        cfg[name] = val
    try:
        bm_port = int(cfg["BM_PORT"])
    except ValueError:
        raise ValueError(f"BM_PORT={cfg['BM_PORT']!r}: must be an integer between 1 and 65535") from None
    if not (1 <= bm_port <= 65535):
        raise ValueError(f"BM_PORT={bm_port}: must be between 1 and 65535")
    cfg["BM_PORT"] = bm_port
    return cfg


def platform(system, machine, nvidia):
    """Where ./up.sh runs the model and the local voice: "mlx" on an Apple Silicon Mac, "cuda" with nvidia-smi, else None.
    system, machine: platform.system(), platform.machine(); nvidia: nvidia-smi is on the PATH."""
    if system == "Darwin" and machine == "arm64":
        return "mlx"
    return "cuda" if nvidia else None


# The published builds ./up.sh picks from when MODEL_WEIGHTS is blank, with their download size in GB (README, MODEL_WEIGHTS)
BUILDS = {"mlx-4bit": ("ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit", 17.3), "mlx-6bit": ("ego-ai/Gemma-4-31B-Persona-Voice-mlx-6bit", 24.9),
          "merged": ("ego-ai/Gemma-4-31B-Persona-Voice", 62.5), "W4A16": ("ego-ai/Gemma-4-31B-Persona-Voice-W4A16", 19.1)}
# download sizes of the local speech models in GB (serve/speech.sh): Qwen3-ASR 0.6B (Mac 8-bit MLX / NVIDIA bf16),
# optional Parakeet CPU fallback; Breeze TTS 2 on a Mac (4-bit), on NVIDIA (bf16); Fish Audio Drama 3 on a Mac (4-bit)
# and on NVIDIA (FP8/BF16 or int4); a Qwen3-TTS preset voice
SPEECH_GB = {"stt": 1.01, "stt-cuda": 1.88, "parakeet": 0.67, "mlx": 3.0, "cuda": 7.7, "drama3-mlx": 23.8, "drama3-cuda": 41.5, "preset": 2.5}
HOSTED_SPEECH = ("In .env set hosted speech: STT_PROVIDER=deepgram with DEEPGRAM_API_KEY, and TTS_PROVIDER=cartesia with "
                 "CARTESIA_API_KEY (or openai, elevenlabs; README, Choosing providers). Then ./up.sh again.")
HOSTED = ("Run the model somewhere else and the rest here: in .env set MODEL_BASE_URL to any OpenAI-compatible /v1 endpoint "
          "(a hosted API or your own server), with MODEL_API_KEY and MODEL_NAME. " + HOSTED_SPEECH +
          " The room server, the agent and the page still run on this computer.")


def pick_weights(engine, mem_gb, gpu_gb, local_speech, gpu_stt=False, local_tts=None):
    """The build for this machine when MODEL_WEIGHTS is blank -> (BUILDS key, why, settings ./up.sh sets unless already set).
    Key None: no local route, and why says what to do. engine: platform(); mem_gb: memory (a Mac); gpu_gb: the first GPU's
    memory (NVIDIA); local_speech: STT_PROVIDER or TTS_PROVIDER is local; gpu_stt: local STT runs on the GPU (Qwen3-ASR,
    not CPU Parakeet); local_tts: TTS_PROVIDER is local (defaults to local_speech when omitted). Limits: README."""
    mem, gpu = f"{mem_gb:.0f} GB of memory", f"GPU with {gpu_gb:.0f} GB"
    tts = local_speech if local_tts is None else local_tts
    if engine == "mlx":
        if mem_gb >= 64:
            return "mlx-6bit", f"{mem}: room for the 6-bit build (a whole call peaks near 37 GB)", {}
        if mem_gb >= 48 or (mem_gb >= 36 and not local_speech):
            return "mlx-4bit", f"{mem}: the 4-bit build (a whole call with local speech peaked at 29.7 GB)", {}
        if mem_gb >= 36:
            return None, (f"{mem}: the 4-bit model fits only with hosted speech (with local speech a call peaked at 29.7 GB, "
                          "and macOS lets the GPU use about 28 GB of 36). " + HOSTED_SPEECH), {}
        return None, (f"{mem}: too little for the model here (17.6 GB of weights; macOS lets the GPU use about three "
                      "quarters of memory). " + HOSTED), {}
    if engine == "cuda":
        if gpu_gb >= 70:
            return "merged", f"{gpu}: the merged weights, FP8 at load", {}
        if gpu_gb >= 44:  # a 48 GB card shows about 45 GiB
            if gpu_stt and tts:
                return None, (f"{gpu}: the merged FP8 model plus local voice already peaked at 44.3 GiB on an A40, "
                              "leaving no room on the GPU for local Qwen3-ASR. Set STT_MODEL=parakeet in .env to run "
                              "speech to text on the CPU (CC-BY-4.0), or use hosted speech: " + HOSTED_SPEECH), {}
            return "merged", f"{gpu}: the merged weights, FP8 at load, calls up to 2,000 tokens (about 1.7 GiB is left for them)", \
                {"MAX_LEN": "2000"}
        if gpu_gb >= 22:
            if gpu_stt or tts:
                return None, f"{gpu}: the 4-bit model fits, local GPU speech beside it does not. " + HOSTED_SPEECH, {}
            return "W4A16", f"{gpu}: the 4-bit W4A16 build", {"GPU_MEM": "0.95"}
        return None, f"{gpu}: too little for the model (the 4-bit build is 17.4 GiB of weights). " + HOSTED, {}
    return None, HOSTED, {}


# what serve/speech.sh downloads on first start: (Hugging Face repo, GB)
STT_REPO = {
    "mlx": ("mlx-community/Qwen3-ASR-0.6B-8bit", 1.01),
    "cuda": ("Qwen/Qwen3-ASR-0.6B", 1.88),
    ("mlx", "1.7b"): ("mlx-community/Qwen3-ASR-1.7B-8bit", 2.47),
    ("cuda", "1.7b"): ("Qwen/Qwen3-ASR-1.7B", 4.70),
    "parakeet": ("istupakov/parakeet-tdt-0.6b-v3-onnx", 0.67),
}
STT_KNOWN_GB = {
    "mlx-community/Qwen3-ASR-0.6B-8bit": 1.01,
    "mlx-community/Qwen3-ASR-0.6B-4bit": 0.71,
    "mlx-community/Qwen3-ASR-0.6B-bf16": 1.57,
    "mlx-community/Qwen3-ASR-1.7B-8bit": 2.47,
    "mlx-community/Qwen3-ASR-1.7B-4bit": 1.61,
    "Qwen/Qwen3-ASR-0.6B": 1.88,
    "Qwen/Qwen3-ASR-1.7B": 4.70,
    "istupakov/parakeet-tdt-0.6b-v3-onnx": 0.67,
}
VOICE_REPO = {
    ("mlx", "breeze"): ("mlx-community/Breeze-TTS-2-mlx-4bit", 3.0),
    ("cuda", "breeze"): ("BreezeBlue/Breeze-TTS-2", 7.7),
    ("mlx", "drama3"): ("mlx-community/fish-audio-drama-3-4bit", 23.8),
    ("cuda", "drama3"): ("fishaudio/drama-3", 41.5),
    ("mlx", "preset"): ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", 2.5),
    ("cuda", "preset"): ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", 2.5),
}
TTS_ALIASES = {
    "mlx": {
        "breeze": "mlx-community/Breeze-TTS-2-mlx-4bit",
        "breeze-tts-2": "mlx-community/Breeze-TTS-2-mlx-4bit",
        "drama3": "mlx-community/fish-audio-drama-3-4bit",
        "drama-3": "mlx-community/fish-audio-drama-3-4bit",
        "fish-audio-drama-3": "mlx-community/fish-audio-drama-3-4bit",
        "drama3-4bit": "mlx-community/fish-audio-drama-3-4bit",
        "drama3-8bit": "mlx-community/fish-audio-drama-3-8bit",
        "drama3-bf16": "mlx-community/fish-audio-drama-3-bf16",
    },
    "cuda": {
        "breeze": "BreezeBlue/Breeze-TTS-2",
        "breeze-tts-2": "BreezeBlue/Breeze-TTS-2",
        "drama3": "fishaudio/drama-3",
        "drama-3": "fishaudio/drama-3",
        "fish-audio-drama-3": "fishaudio/drama-3",
        "drama3-int4": "fishaudio/drama-3-int4",
    },
}
TTS_KNOWN_GB = {
    "mlx-community/Breeze-TTS-2-mlx-4bit": 3.0,
    "mlx-community/Breeze-TTS-2-mlx-8bit": 4.9,
    "mlx-community/Breeze-TTS-2-mlx": 7.7,
    "BreezeBlue/Breeze-TTS-2": 7.7,
    "mlx-community/fish-audio-drama-3-4bit": 23.8,
    "mlx-community/fish-audio-drama-3-8bit": 42.2,
    "mlx-community/fish-audio-drama-3-bf16": 72.4,
    "fishaudio/drama-3": 41.5,
    "fishaudio/drama-3-int4": 24.0,
    "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16": 2.5,
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice": 2.5,
}
ENVS_GB = {"mlx": 1, "cuda": 10}  # rough size of the Python environments uv makes on first run (vLLM, PyTorch), not measured
DRAMA3_CUDA_ENV_GB = 6  # extra sglang-omni + sglang venv footprint on NVIDIA when Drama 3 is selected
SMAUG_REPO = ("abacusai/Smaug-Decisions", 17.0)  # Apache-2.0 optional BM v3.5.1 audio sensor (16.1 GiB VRAM)
BM_ENV_GB = 4  # cached BM sensor venv footprint when BM_SENSOR=smaug
LOCAL_MODEL_URLS = ("", "http://127.0.0.1:8000/v1", "http://127.0.0.1:8201/v1")


def is_local_bm_url(url):
    """True when BM_URL is blank or points at local loopback (so ./up.sh launches serve/bm.sh)."""
    raw = (url or "").strip().lower()
    if not raw:
        return True
    return raw.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))


def resolve_bm_sensor(
    cfg,
    engine,
    mem_gb,
    gpu_gb,
    gpu_count,
    tp,
    tts_kind,
    tts_repo,
    tts_explicit,
    local_model,
    gpu_stt=False,
    model_key=None,
    model_explicit=False,
):
    """Resolve local BM v3.5.1 sensor mode ('smaug'|'off') and safe hardware adjustments.

    Returns `(sensor_mode, overrides_dict, info_lines, stop_reason)`.
    Prevents 1x H200 OOM when combining Drama 3 (~130.6 GiB) + Smaug-4B (16.1 GiB) = ~146.7 GiB
    by automatically selecting `BM_SENSOR=off` when `TTS_MODEL` picks `fishaudio/drama-3`
    (since `fishaudio/drama-3-int4` stalls during prefill CUDA graph capture on `sglang-omni 0.3.0`),
    and auto-disables Smaug on 48 GB / 64 GB Macs and <= 80 GB single NVIDIA GPUs.
    """
    req = cfg["BM_SENSOR"]
    lines = []
    overrides = {}
    if req == "off":
        lines.append("bm: Policy v3.5.1 text-only mode (BM_SENSOR=off, 0.0 GiB extra VRAM).")
        return "off", overrides, lines, None

    if engine == "mlx":
        if not local_model:
            need = 64 if tts_kind == "drama3" else 36
            if mem_gb >= need:
                lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor on Apple Silicon MPS.")
                return "smaug", overrides, lines, None
            if req == "smaug":
                return None, {}, lines, (
                    f"{mem_gb:.0f} GB of memory: too little for Smaug-Decisions audio sensor (~16 GB) "
                    f"(needs at least {need} GB). Set BM_SENSOR=off for text-only Policy v3.5.1."
                )
            lines.append(f"bm: {mem_gb:.0f} GB Mac auto-set BM_SENSOR=off (text-only Policy v3.5.1, 0.0 GB extra).")
            return "off", overrides, lines, None

        if mem_gb < 64:
            if req == "smaug":
                return None, {}, lines, (
                    f"{mem_gb:.0f} GB of memory: too little for Smaug-Decisions (~16 GB) beside the local 31B model "
                    "(macOS GPU limit is ~75% of RAM). Set BM_SENSOR=off for text-only Policy v3.5.1 (0.0 GB extra)."
                )
            lines.append(f"bm: {mem_gb:.0f} GB Mac auto-set BM_SENSOR=off (text-only Policy v3.5.1, 0.0 GB extra).")
            return "off", overrides, lines, None

        if mem_gb < 96:
            if req == "auto":
                lines.append(
                    f"bm: {mem_gb:.0f} GB Mac auto-set BM_SENSOR=off (tight GPU headroom; set BM_SENSOR=smaug with "
                    "mlx-4bit + Breeze/hosted speech to opt in)."
                )
                return "off", overrides, lines, None
            # Explicit BM_SENSOR=smaug on 64 GB Mac: fits only with mlx-4bit and non-Drama3 speech
            if tts_kind == "drama3":
                return None, {}, lines, (
                    f"{mem_gb:.0f} GB of memory: Smaug-Decisions (~16 GB) cannot run alongside Fish Audio Drama 3 "
                    "and the local 31B model (needs >= 96 GB). Set BM_SENSOR=off or TTS_MODEL=breeze."
                )
            if model_explicit and model_key == "mlx-6bit":
                return None, {}, lines, (
                    f"{mem_gb:.0f} GB of memory: mlx-6bit (~30 GB) + Smaug-Decisions (~16 GB) exceeds the ~48 GB "
                    "macOS GPU cap. Set MODEL_WEIGHTS=ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit or BM_SENSOR=off."
                )
            if not model_explicit and model_key == "mlx-6bit":
                overrides["model_key"] = "mlx-4bit"
            lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor (explicit BM_SENSOR=smaug with mlx-4bit).")
            return "smaug", overrides, lines, None

        # >= 96 GB Mac Studio
        if mem_gb < 128 and tts_kind == "drama3" and not model_explicit and model_key == "mlx-6bit":
            overrides["model_key"] = "mlx-4bit"
            lines.append(
                "bm: 96 GB Mac with Drama 3 + Smaug-Decisions selected mlx-4bit (~62-65 GB peak under ~72 GB GPU cap)."
            )
        else:
            lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor (Apache-2.0).")
        return "smaug", overrides, lines, None

    if engine == "cuda":
        drama3_on_spare_gpu = tts_kind == "drama3" and gpu_count >= 2 and tp < gpu_count
        if not local_model:
            need = 70 if (tts_kind == "drama3" and not drama3_on_spare_gpu) else 22
            if gpu_gb >= need:
                lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor (16.1 GiB VRAM).")
                return "smaug", overrides, lines, None
            if req == "smaug":
                return None, {}, lines, (
                    f"GPU with {gpu_gb:.0f} GB: too little for Smaug-Decisions (16.1 GiB VRAM; needs >= {need} GB). "
                    "Set BM_SENSOR=off for text-only Policy v3.5.1."
                )
            lines.append(f"bm: GPU with {gpu_gb:.0f} GB auto-set BM_SENSOR=off (text-only Policy v3.5.1).")
            return "off", overrides, lines, None

        # Multi-GPU with spare >= 70 GB GPU (Drama 3 on GPU 1, vLLM + Smaug on GPU 0)
        if gpu_count >= 2 and tp < gpu_count and gpu_gb >= 70:
            lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor (16.1 GiB VRAM, multi-GPU layout).")
            return "smaug", overrides, lines, None

        # Single 141 GB H200 (gpu_gb >= 135)
        if gpu_gb >= 135:
            if tts_kind == "drama3":
                is_int4 = "int4" in (tts_repo or "").lower()
                if is_int4:
                    overrides["GPU_MEM"] = "0.42"
                    overrides["DRAMA3_MEM_FRACTION"] = "0.28"
                    lines.append("bm: Policy v3.5.1 + Smaug-Decisions (16.1 GiB) with Drama 3 int4 (~116-127 GiB peak).")
                    return "smaug", overrides, lines, None
                # Single-H200 OOM guard: verified fishaudio/drama-3 (~130.6 GiB) + Smaug-4B (16.1 GiB) = ~146.7 GiB OOM,
                # and fishaudio/drama-3-int4 stalls during prefill CUDA graph capture on sglang-omni 0.3.0.
                # Cleanly auto-fallback to BM_SENSOR=off (0.0 GiB extra VRAM) when BM_SENSOR=auto.
                if req == "auto":
                    lines.append(
                        "bm: single-H200 VRAM guard auto-set BM_SENSOR=off (0.0 GiB extra) because "
                        "fishaudio/drama-3 (~130.6 GiB) + Smaug-Decisions (16.1 GiB) would OOM (~146.7 GiB); "
                        "set TTS_MODEL=breeze or hosted TTS (or use 2 GPUs) to enable Smaug-Decisions."
                    )
                    return "off", overrides, lines, None
                return None, {}, lines, (
                    "Single-H200 VRAM guard: fishaudio/drama-3 (~130.6 GiB with vLLM + Qwen3-ASR) plus "
                    "Smaug-Decisions (16.1 GiB) peaks at ~146.7 GiB (OOM on 141 GB). "
                    "Set TTS_MODEL=breeze (or hosted TTS / 2 GPUs) to run Smaug-Decisions, or set BM_SENSOR=off."
                )
            overrides["GPU_MEM"] = "0.60"
            lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor (16.1 GiB VRAM, GPU_MEM=0.60).")
            return "smaug", overrides, lines, None

        # Single 80 GB GPU (70 <= gpu_gb < 135)
        if gpu_gb >= 70:
            if req == "auto":
                lines.append(
                    f"bm: single {gpu_gb:.0f} GB GPU auto-set BM_SENSOR=off (0.0 GiB extra VRAM; "
                    "set BM_SENSOR=smaug with hosted speech or STT_MODEL=parakeet to opt in)."
                )
                return "off", overrides, lines, None
            if tts_kind == "drama3" or (gpu_stt and tts_kind is not None):
                return None, {}, lines, (
                    f"GPU with {gpu_gb:.0f} GB: too tight for Smaug-Decisions (16.1 GiB) alongside vLLM + "
                    "local GPU STT + local TTS. Set STT_MODEL=parakeet (CPU) or hosted speech, or set BM_SENSOR=off."
                )
            overrides["GPU_MEM"] = "0.65"
            lines.append("bm: Policy v3.5.1 + Smaug-Decisions audio sensor (16.1 GiB VRAM, GPU_MEM=0.65).")
            return "smaug", overrides, lines, None

        # <= 48 GB GPU with local 31B model
        if req == "smaug":
            return None, {}, lines, (
                f"GPU with {gpu_gb:.0f} GB: too little VRAM for Smaug-Decisions (16.1 GiB) beside the local 31B model. "
                "Set BM_SENSOR=off for text-only Policy v3.5.1 (0.0 GiB extra VRAM)."
            )
        lines.append(f"bm: GPU with {gpu_gb:.0f} GB auto-set BM_SENSOR=off (text-only Policy v3.5.1, 0.0 GiB extra).")
        return "off", overrides, lines, None

    # No local GPU / Apple Silicon (hosted model + local text-only BM)
    if req == "smaug":
        lines.append("bm: Policy v3.5.1 + Smaug-Decisions on CPU (slow; BM_SENSOR=off recommended without GPU).")
        return "smaug", overrides, lines, None
    lines.append("bm: no local GPU detected; auto-set BM_SENSOR=off (text-only Policy v3.5.1).")
    return "off", overrides, lines, None


def is_parakeet_stt(model):
    low = (model or "").strip().lower()
    return low in ("parakeet", "nemo-parakeet-tdt-0.6b-v3") or low.startswith("nemo-parakeet")


def is_breeze_model(model):
    return "breeze" in (model or "").strip().lower()


def is_drama3_model(model):
    low = (model or "").strip().lower()
    return low in ("drama3", "drama-3", "fish-audio-drama-3", "drama3-4bit", "drama3-8bit", "drama3-bf16", "drama3-int4") \
        or "drama-3" in low or "drama3" in low


def _effective_gpu_count(env, gpu_count):
    """Respect CUDA_VISIBLE_DEVICES when computing visible NVIDIA GPU count."""
    if gpu_count <= 0:
        return 0
    cvd = env.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return gpu_count
    raw = cvd.strip()
    if not raw or raw in ("-1", "none", "NoDevFiles"):
        return 0
    vis = [x.strip() for x in raw.split(",") if x.strip()]
    return min(gpu_count, len(vis))


def _parse_tp(env):
    raw = (env.get("TP") or "").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def auto_drama3(engine, mem_gb, gpu_gb, gpu_count=1, tp=1):
    """True when hardware has verified headroom to default clip voices to Fish Audio Drama 3 instead of Breeze TTS 2."""
    if engine == "mlx":
        return mem_gb >= 96
    if engine == "cuda":
        if gpu_gb >= 135:
            return True
        return gpu_count >= 2 and tp < gpu_count and gpu_gb >= 70
    return False


def resolve_tts(engine, model="", voice="mika", mem_gb=0, gpu_gb=0, gpu_count=1, voices_dir=None, tp=1):
    """Resolve local TTS backend and weights -> (kind: 'breeze'|'drama3'|'preset', repo_or_path, size_gb_or_None)."""
    vdir = Path(voices_dir) if voices_dir is not None else (KIT.parent / "serve" / "voices")
    voice_l = (voice or "mika").strip().lower() or "mika"
    is_clip = (vdir / f"{voice_l}.wav").exists()
    raw = (model or "").strip()
    low = raw.lower()
    if not is_clip:
        if is_breeze_model(raw):
            raise ValueError(f"TTS_MODEL={raw} is Breeze TTS 2, which requires a clip voice (such as mika), not preset voice {voice_l!r}.")
        if is_drama3_model(raw):
            raise ValueError(f"TTS_MODEL={raw} is Fish Audio Drama 3, which requires a clip voice (such as mika), not preset voice {voice_l!r}.")
        repo = raw or VOICE_REPO[(engine, "preset")][0]
        return "preset", repo, None if os.path.isdir(repo) else TTS_KNOWN_GB.get(repo)
    if raw:
        if is_drama3_model(raw):
            if engine == "cuda" and (
                low in ("drama3-4bit", "drama3-8bit", "drama3-bf16")
                or low.startswith("mlx-community/")
                or ("fish-audio-drama-3" in low and any(q in low for q in ("4bit", "8bit", "bf16", "mlx")))
            ):
                raise ValueError(f"TTS_MODEL={raw} is an MLX build; on NVIDIA use drama3 or drama3-int4.")
            if engine == "mlx" and (low == "drama3-int4" or low.startswith("fishaudio/") or "int4" in low):
                raise ValueError(f"TTS_MODEL={raw} is an NVIDIA build; on Apple Silicon use drama3, drama3-8bit, or drama3-bf16.")
            repo = TTS_ALIASES.get(engine, {}).get(low, raw)
            return "drama3", repo, None if os.path.isdir(repo) else TTS_KNOWN_GB.get(repo)
        if is_breeze_model(raw):
            repo = TTS_ALIASES.get(engine, {}).get(low, raw)
            return "breeze", repo, None if os.path.isdir(repo) else TTS_KNOWN_GB.get(repo)
        return "breeze", raw, None if os.path.isdir(raw) else TTS_KNOWN_GB.get(raw)
    if auto_drama3(engine, mem_gb, gpu_gb, gpu_count, tp=tp):
        repo, gb = VOICE_REPO[(engine, "drama3")]
        return "drama3", repo, gb
    repo, gb = VOICE_REPO[(engine, "breeze")]
    return "breeze", repo, gb


def _check_drama3_hw(repo, engine, mem_gb, gpu_gb, gpu_count, local_model, tp=1):
    """Return a stop reason if hardware cannot hold Fish Audio Drama 3 alongside the selected model, else None."""
    low = (repo or "").lower()
    mem, gpu = f"{mem_gb:.0f} GB of memory", f"GPU with {gpu_gb:.0f} GB"
    fallback = "Set TTS_MODEL=breeze for Breeze TTS 2, TTS_VOICE=aiden for Apache-2.0 Qwen3-TTS, or use hosted speech."
    if engine == "mlx":
        if "bf16" in low:
            need = 192 if local_model else 128
            label = "Drama 3 bf16 (~72 GB weights)"
        elif "8bit" in low:
            need = 128 if local_model else 96
            label = "Drama 3 8-bit (~42 GB weights)"
        else:
            need = 96 if local_model else 48
            label = "Drama 3 4-bit (~24 GB weights)"
        if mem_gb < need:
            beside = " beside the local call model" if local_model else ""
            return f"{mem}: too little for {label}{beside} (needs at least {need} GB unified memory). {fallback}"
        return None
    if engine == "cuda":
        is_int4 = "int4" in low
        dedicated_gpu = gpu_count >= 2 and tp < gpu_count
        if local_model:
            if is_int4:
                fits = gpu_gb >= 135 or (dedicated_gpu and gpu_gb >= 44)
                if not fits:
                    return (f"{gpu} ({gpu_count} visible GPU, TP={tp}): too little for Drama 3 int4 (~24 GB weights) "
                            f"beside the local call model (needs a 141 GB H200 or a spare >= 48 GB GPU). {fallback}")
            else:
                fits = gpu_gb >= 135 or (dedicated_gpu and gpu_gb >= 70)
                if not fits:
                    return (f"{gpu} ({gpu_count} visible GPU, TP={tp}): too little for Drama 3 (~41.5 GB weights) "
                            f"beside the local call model (needs a 141 GB H200 or a spare >= 80 GB GPU). {fallback}")
        else:
            need = 44 if is_int4 else 70
            if gpu_gb < need:
                return f"{gpu}: too little for {'Drama 3 int4' if is_int4 else 'Drama 3'} (needs at least {need} GB VRAM). {fallback}"
    return None


KNOWN_BUILD_BY_REPO = {repo: key for key, (repo, _) in BUILDS.items()}


def _check_known_build(build_key, engine, mem_gb, gpu_gb, local_speech, gpu_stt=False, local_tts=None):
    """Return a stop reason if a known published build does not fit the hardware with the chosen speech stack, else None."""
    mem, gpu = f"{mem_gb:.0f} GB of memory", f"GPU with {gpu_gb:.0f} GB"
    tts = local_speech if local_tts is None else local_tts
    if engine == "cuda":
        if build_key == "merged":
            if gpu_gb < 44:
                return f"{gpu}: too little for the merged FP8 build (needs at least 48 GB). " + HOSTED
            if gpu_gb < 70 and gpu_stt and tts:
                return (f"{gpu}: the merged FP8 model plus local voice already peaked at 44.3 GiB on an A40, "
                        "leaving no room on the GPU for local Qwen3-ASR. Set STT_MODEL=parakeet in .env to run "
                        "speech to text on the CPU (CC-BY-4.0), or use hosted speech: " + HOSTED_SPEECH)
        elif build_key == "W4A16":
            if gpu_gb < 22:
                return f"{gpu}: too little for the model (the 4-bit build is 17.4 GiB of weights). " + HOSTED
            if gpu_gb < 44 and (gpu_stt or tts):
                return f"{gpu}: the 4-bit model fits, local GPU speech beside it does not. " + HOSTED_SPEECH
    elif engine == "mlx":
        if build_key == "mlx-6bit" and mem_gb < 64:
            return f"{mem}: too little for the 6-bit build (a whole call peaks near 37 GB). " + HOSTED
        if build_key == "mlx-4bit":
            if mem_gb < 36:
                return (f"{mem}: too little for the model here (17.6 GB of weights; macOS lets the GPU use about three "
                        "quarters of memory). " + HOSTED)
            if mem_gb < 48 and local_speech:
                return (f"{mem}: the 4-bit model fits only with hosted speech (with local speech a call peaked at 29.7 GB, "
                        "and macOS lets the GPU use about 28 GB of 36). " + HOSTED_SPEECH)
    return None


def stt_repo(engine, model=""):
    """(engine, STT_MODEL) -> (Hugging Face repo, GB or None), or None when model is a local folder."""
    raw = (model or "").strip()
    low = raw.lower()
    if is_parakeet_stt(raw):
        return STT_REPO["parakeet"]
    if low in ("", "qwen3-asr", "qwen3-asr-0.6b", "0.6b"):
        return STT_REPO[engine]
    if low in ("qwen3-asr-1.7b", "1.7b"):
        return STT_REPO[(engine, "1.7b")]
    if os.path.isdir(raw):
        return None
    return (raw, STT_KNOWN_GB.get(raw))


def plan(env, engine, mem_gb, gpu_gb, free_gb, cached, gpu_count=1):
    """What ./up.sh runs on this computer -> (weights, lines to print, settings to export, why it stops or None).
    env: os.environ after .env; engine: platform(); mem_gb: memory; gpu_gb: the first GPU's memory (0: none); free_gb: free
    disk where the downloads go; cached(repo): already in the Hugging Face cache; gpu_count: NVIDIA GPU count.
    MODEL_WEIGHTS, when set, always wins."""
    cfg = config(env)
    weights = (env.get("MODEL_WEIGHTS") or "").strip()
    local_model = (env.get("MODEL_BASE_URL") or "").strip() in LOCAL_MODEL_URLS
    stt, tts = cfg["STT_PROVIDER"] == "local", cfg["TTS_PROVIDER"] == "local"
    cpu_parakeet_only = stt and is_parakeet_stt(cfg["STT_MODEL"]) and not local_model and not tts
    lines, exports, get = [], {}, []
    if (local_model or stt or tts) and not engine and not cpu_parakeet_only:
        return None, lines, {}, ("This computer is neither an Apple Silicon Mac nor has an NVIDIA GPU (nvidia-smi), so the "
                                 "model and the local speech cannot run here. " + HOSTED)
    eff_gpus = _effective_gpu_count(env, gpu_count) if engine == "cuda" else 0
    tp = _parse_tp(env) if engine == "cuda" else 1
    tts_kind, tts_repo, tts_gb = None, None, None
    if tts:
        voice = (cfg["TTS_VOICE"] or "mika").lower()
        try:
            tts_kind, tts_repo, tts_gb = resolve_tts(engine, cfg["TTS_MODEL"], voice, mem_gb, gpu_gb, eff_gpus, tp=tp)
        except ValueError as err:
            return None, lines, {}, str(err)
    drama3_on_spare_gpu = engine == "cuda" and tts_kind == "drama3" and eff_gpus >= 2 and tp < eff_gpus
    # When Drama 3 runs on its own spare GPU (e.g. 2x48 GB or 2x80 GB), vLLM's GPU does not hold local TTS
    tts_on_model_gpu = tts and not drama3_on_spare_gpu
    gpu_stt = stt and not is_parakeet_stt(cfg["STT_MODEL"])
    picked_model_key = None
    model_explicit = bool(weights)
    if local_model:
        if weights:
            known_key = KNOWN_BUILD_BY_REPO.get(weights)
            picked_model_key = known_key
            if known_key:
                why = _check_known_build(known_key, engine, mem_gb, gpu_gb, stt or tts_on_model_gpu, gpu_stt=gpu_stt, local_tts=tts_on_model_gpu)
                if why:
                    return None, lines, {}, why
            lines.append(f"model: {weights} (MODEL_WEIGHTS)")
        else:
            key, why, exports = pick_weights(engine, mem_gb, gpu_gb, stt or tts_on_model_gpu, gpu_stt=gpu_stt, local_tts=tts_on_model_gpu)
            if not key:
                return None, lines, {}, why
            picked_model_key = key
            weights = BUILDS[key][0]
            exports = {k: v for k, v in exports.items() if not env.get(k)}
            lines.append(f"model: {weights}. {why}. MODEL_WEIGHTS in .env picks another.")

    bm_local = bool(cfg["BM_ENABLED"]) and is_local_bm_url(cfg["BM_URL"])
    bm_sensor = "off"
    bm_overrides = {}
    if cfg["BM_ENABLED"]:
        if bm_local:
            bm_sensor, bm_overrides, bm_lines, bm_stop = resolve_bm_sensor(
                cfg,
                engine,
                mem_gb,
                gpu_gb,
                eff_gpus,
                tp,
                tts_kind,
                tts_repo,
                bool(cfg["TTS_MODEL"]),
                local_model,
                gpu_stt=gpu_stt,
                model_key=picked_model_key,
                model_explicit=model_explicit,
            )
            if bm_stop:
                return None, lines, {}, bm_stop
            if bm_overrides.get("model_key") and local_model and not model_explicit:
                alt_key = bm_overrides["model_key"]
                weights = BUILDS[alt_key][0]
                lines[-1] = f"model: {weights} (adjusted for BM audio sensor headroom). MODEL_WEIGHTS in .env picks another."
            if bm_overrides.get("tts_repo") and tts:
                tts_repo = bm_overrides["tts_repo"]
                tts_gb = bm_overrides.get("tts_gb", tts_gb)
                exports["TTS_MODEL"] = tts_repo
            exports["BM_SENSOR"] = bm_sensor
            for k in ("GPU_MEM", "DRAMA3_MEM_FRACTION"):
                if k in bm_overrides and not (env.get(k) or "").strip():
                    exports[k] = bm_overrides[k]
            lines.extend(bm_lines)
        else:
            lines.append(f"bm: remote endpoint {cfg['BM_URL']}")

    if local_model and not os.path.isdir(weights):
        get.append((weights, {w: gb for w, gb in BUILDS.values()}.get(weights)))
    if stt:
        repo = stt_repo(engine, cfg["STT_MODEL"])
        if repo:
            get.append(repo)
    if tts:
        if tts_kind == "drama3":
            why = _check_drama3_hw(tts_repo, engine, mem_gb, gpu_gb, eff_gpus, local_model, tp=tp)
            if why:
                return None, lines, {}, why
            if not cfg["TTS_MODEL"]:
                exports.setdefault("TTS_MODEL", tts_repo)
                lines.append(f"voice: {tts_repo} (Fish Audio Drama 3, auto-selected for this hardware; TTS_MODEL=breeze pins Breeze TTS 2).")
            else:
                lines.append(f"voice: {tts_repo} (Fish Audio Drama 3)")
            # Co-locating vLLM + Drama 3 on a single H200 (141 GB) requires sharing GPU VRAM cleanly
            if engine == "cuda" and local_model and not drama3_on_spare_gpu:
                if not (env.get("GPU_MEM") or "").strip():
                    exports.setdefault("GPU_MEM", "0.42")
                if not (env.get("DRAMA3_MEM_FRACTION") or "").strip():
                    exports.setdefault("DRAMA3_MEM_FRACTION", "0.28" if "int4" in tts_repo.lower() else "0.40")
        if not os.path.isdir(tts_repo):
            get.append((tts_repo, tts_gb))
    if bm_local and bm_sensor == "smaug":
        smaug_custom = (env.get("SMAUG_DIR") or "").strip()
        if not (smaug_custom and os.path.isdir(smaug_custom)):
            get.append(SMAUG_REPO)
    get = [(repo, gb) for repo, gb in get if not cached(repo)]
    if get:
        env_gb = (
            ENVS_GB.get(engine, 0)
            + (DRAMA3_CUDA_ENV_GB if engine == "cuda" and tts_kind == "drama3" else 0)
            + (BM_ENV_GB if bm_local and bm_sensor == "smaug" else 0)
        )
        need = sum(gb or 0 for _, gb in get) + env_gb
        lines.append("first start downloads: " + ", ".join(f"{r} ({gb} GB)" if gb else f"{r} (size not known here)" for r, gb in get)
                     + f", plus about {env_gb} GB of Python packages: about {need:.0f} GB. Free on disk: {free_gb:.0f} GB.")
        if need > free_gb:
            return None, lines, {}, (f"Not enough disk: about {need:.0f} GB to download, {free_gb:.0f} GB free. Free some "
                                     "space and run ./up.sh again, or download less: " + HOSTED)
    return weights, lines, exports, None
