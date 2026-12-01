"""The prompt kit's helpers and the config. Pure Python (no LiveKit import), so the tests need nothing installed.

size_note: the reply-length note put after each caller line (BANDS and the seeded band draw). It gives no note when the
moment has a job: a goodbye, a hang-up threat, rudeness, a request. HELLO opens the call, GOODBYE answers a goodbye,
BAD_NEWS is one sentence added to the size note, NUDGE is said into a quiet line."""
import hashlib, json, random, re
from pathlib import Path

KIT = Path(__file__).parent

BANDS = {
    'bare': "This turn: just react, one to three words, the way a friend does on the phone. No question.",
    'short': "This turn: one short spoken sentence, about five to ten words, your own reaction or take. No question unless you need one.",
    'mid': "This turn: two or three spoken sentences, about twelve to twenty-five words, joined with and, so, but; your own take first.",
    'long': ("This turn: they asked for it, so give it: thirty to forty spoken words, a little run of thought, joined with and, so, but, "
             "the way people talk when they get going. One point, no list."),
}
ASK = re.compile(r"\?|\b(what should|what do you|should i|do i|how do i|any (?:idea|tips)|recommend|where should|which)\b", re.I)
NEWS = re.compile(r"\b(guess what|so,? |okay,? so|i (?:got|did|tried|found|bought|finally)|my \w+ (?:just|told|came|is))\b", re.I)
BYE = re.compile(r"\b(bye|talk soon|gotta go|let you go|i'?ll let you|off to|going to go)\b", re.I)
THREAT = re.compile(r"\b(?:hang up|end (?:the|this) call|i'?m (?:gonna|going to) hang up)\b", re.I)
RUDE = re.compile(r"\b(?:shut up|fuck (?:you|off)|you'?re (?:useless|stupid|an idiot|boring)|idiot|moron)\b", re.I)
REQUEST = re.compile(r"\b(?:book|remind me|text me|call me back|weather|what time|play (?:me|something)|send)\b", re.I)
QUESTION = re.compile(r"\?|^\s*(?:what|how|why|where|when|who|which|should|do|does|did|is|are|can|could|would|will)\b", re.I)

HELLO = ("Open the call as yourself in one or two short spoken lines. They just rang you; nothing has been said yet. "
         "A hello, not an interview and not an offer of help. Do not ask how they are. No swearing in the hello. "
         "Do not start with 'Mm', 'Hm', 'Ah', 'Well', 'So' or 'Right'.")
GOODBYE = "They asked to end the call. Say goodbye in one short line, your own words. Nothing else."
BAD_NEWS = "If they just told you something that went wrong for them: no laugh this turn, be on their side first."
NUDGE = ("It has gone quiet. In one short sentence, in your own voice, ask whether they are there and say you cannot hear "
         "them, like \"hey, are you there? I can't hear you.\" Then listen. Do not say goodbye yet.")


def _draw(seed, weights):
    rnd = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    return rnd.choices(list(weights), list(weights.values()))[0]


def size_note(caller, seed):
    """-> a BANDS line, or None when the moment has a job (goodbye, threat, rude, a request)."""
    c = caller or ""
    if BYE.search(c) or THREAT.search(c) or RUDE.search(c) or REQUEST.search(c):
        return None
    if ASK.search(c):
        w = {'bare': 0.05, 'short': 0.3, 'mid': 0.4, 'long': 0.25}
    elif NEWS.search(c) or len(c.split()) >= 14:
        w = {'bare': 0.15, 'short': 0.35, 'mid': 0.35, 'long': 0.15}
    else:
        w = {'bare': 0.12, 'short': 0.38, 'mid': 0.35, 'long': 0.15}
    b = _draw(seed, w)
    if b == "bare" and QUESTION.search(c):
        b = _draw("q|" + seed, {"short": 0.6, "mid": 0.4})
    return BANDS[b]


def turn_note(caller, seed, cfg):
    """The system note that goes right after the caller's line this turn, or None."""
    if cfg["GOODBYE_NOTE"] and BYE.search(caller or ""):
        return GOODBYE
    note = size_note(caller, seed) if cfg["SIZE_NOTE"] else None
    if note and cfg["BAD_NEWS_NOTE"]:
        note += " " + BAD_NEWS
    return note


def system_prompt(cfg):
    text = (KIT.parent / cfg["CHARACTER_FILE"]).read_text()
    return text + ("\n\n" + (KIT / "speech.md").read_text() if cfg["SPEECH_SECTION"] else "")


def nudge(session, said, cfg, log):
    """Ask for one short nudge into the quiet, at most SILENCE_NUDGE_MAX times. said: {"n": nudges since they last spoke}.
    Never while the session is closing (the caller hung up); a closing session's refusal is logged as info, not raised."""
    if said["n"] >= cfg["SILENCE_NUDGE_MAX"] or session._is_closing():
        return False
    try:
        session.generate_reply(instructions=NUDGE)
    except RuntimeError as e:
        if "AgentSession is closing" not in str(e):
            raise
        log.info("silence nudge dropped: the session is closing")
        return False
    said["n"] += 1
    session.reset_away_timer()  # the user is "away"; back to listening, so the timer runs again after the nudge
    return True


DEFAULTS = {
    "MODEL_BASE_URL": "http://127.0.0.1:8000/v1", "MODEL_API_KEY": "none", "MODEL_NAME": "call",
    "MODEL_TEMPERATURE": "0.9", "MODEL_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}',
    "STT_PROVIDER": "deepgram", "STT_MODEL": "", "STT_BASE_URL": "", "STT_API_KEY": "",
    "TTS_PROVIDER": "cartesia", "TTS_MODEL": "", "TTS_VOICE": "", "TTS_BASE_URL": "", "TTS_API_KEY": "",
    "TTS_FORM": "json", "TTS_SAMPLE_RATE": "24000",
    "CHARACTER_FILE": "kit/character.md", "SPEECH_SECTION": "1", "SIZE_NOTE": "1", "HELLO_NOTE": "1",
    "GOODBYE_NOTE": "1", "BAD_NEWS_NOTE": "0", "SILENCE_NUDGE_S": "8", "SILENCE_NUDGE_MAX": "2",
}
CHOICES = {"STT_PROVIDER": ("deepgram", "openai", "openai-compatible"),
           "TTS_PROVIDER": ("cartesia", "elevenlabs", "openai", "openai-compatible"), "TTS_FORM": ("json", "form")}
KEYS = {"deepgram": "DEEPGRAM_API_KEY", "openai": "OPENAI_API_KEY", "cartesia": "CARTESIA_API_KEY",
        "elevenlabs": "ELEVEN_API_KEY"}
FLAGS = ("SPEECH_SECTION", "SIZE_NOTE", "HELLO_NOTE", "GOODBYE_NOTE", "BAD_NEWS_NOTE")


def config(env):
    """env (os.environ) -> settings, with defaults. Unknown providers, missing keys and bad JSON fail here, at start."""
    cfg = {k: (env.get(k) or "").strip() or v for k, v in DEFAULTS.items()}
    for k, ok in CHOICES.items():
        if cfg[k] not in ok:
            raise ValueError(f"{k}={cfg[k]!r}: use one of {', '.join(ok)}")
    for k in ("STT", "TTS"):
        if cfg[f"{k}_PROVIDER"] == "openai-compatible" and not cfg[f"{k}_BASE_URL"]:
            raise ValueError(f"{k}_PROVIDER=openai-compatible needs {k}_BASE_URL")
        key = KEYS.get(cfg[f"{k}_PROVIDER"])
        if key and not (env.get(key) or "").strip():
            raise ValueError(f"{k}_PROVIDER={cfg[f'{k}_PROVIDER']} needs {key} (set it in .env)")
    for k in FLAGS:
        cfg[k] = cfg[k] == "1"
    cfg["MODEL_TEMPERATURE"] = float(cfg["MODEL_TEMPERATURE"])
    try:
        cfg["MODEL_EXTRA_BODY"] = json.loads(cfg["MODEL_EXTRA_BODY"])
    except ValueError as e:
        raise ValueError(f"MODEL_EXTRA_BODY is not valid JSON: {e}") from None
    cfg["TTS_SAMPLE_RATE"] = int(cfg["TTS_SAMPLE_RATE"])
    cfg["SILENCE_NUDGE_S"] = float(cfg["SILENCE_NUDGE_S"])
    cfg["SILENCE_NUDGE_MAX"] = int(cfg["SILENCE_NUDGE_MAX"])
    return cfg
