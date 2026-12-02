"""The prompt kit's helpers and the config. Pure Python (no LiveKit import), so the tests need nothing installed.

size_note: the reply-length note put after each caller line (BANDS and the seeded band draw). It gives no note when the
moment has a job: a goodbye, a hang-up threat, rudeness, a request. HELLO opens the call, GOODBYE answers a goodbye,
and a quiet line gets NEXT_WORD, then CHECK_IN, then GIVE_UP."""
import hashlib, json, random, re
from pathlib import Path

KIT = Path(__file__).parent

BANDS = {
    'bare': "This turn: just react, one to three words. No question.",
    'short': "This turn: one short spoken sentence, about five to ten words. No question unless you need one.",
    'mid': "This turn: two or three spoken sentences, about twelve to twenty-five words, joined with and, so, but.",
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

MAX_PROMPT = 8000  # characters of the caller's prompt the page may send
NEUTRAL_PROMPT = "You are a helpful voice assistant on a phone call."
SPOKEN = ("Everything you write is spoken aloud on a phone call: write only the words you would say. No lists, markdown, "
          "emoji or stage directions. Write numbers and times the way you would say them.")
HELLO = ("The caller just connected and nothing has been said yet. Greet them in one short line, as your prompt says you "
         "are; do not offer a list of what you can do.")
GOODBYE = "They asked to end the call. Say goodbye in one short line, your own words. Nothing else."
NEXT_WORD = (
    "It has gone quiet for a few seconds since your last line. Read the conversation and decide whose word is next. "
    "If they asked you for something you cannot do, say so in one short sentence. If you asked them something and "
    "they have not answered, it is theirs: check, in one short line in your own voice, that they are still with you. "
    "Otherwise carry the conversation on in one short line."
)
CHECK_IN = (
    "It has gone quiet. In one short sentence, in your own voice, ask whether they are there and say you cannot hear "
    "them, like \"hey, are you there? I can't hear you.\" Then listen. Do not say goodbye yet."
)
GIVE_UP = (
    "You asked whether they were there and heard nothing back. In one short sentence, in your own voice, say you are "
    "not hearing anything, they should call you back, and goodbye, like \"I'm not hearing anything, just call me back. "
    "Bye.\" Say nothing after it; the line will drop on its own."
)
QUIET = (NEXT_WORD, CHECK_IN, GIVE_UP)  # one per stretch of quiet, in this order; after GIVE_UP the call ends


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
    return size_note(caller, seed) if cfg["SIZE_NOTE"] else None


def system_prompt(caller_prompt, cfg):
    """The caller's prompt from the page, else PROMPT_FILE, else one neutral line; then the speech section if on,
    then SPOKEN, the one line every voice call needs."""
    prompt = caller_prompt.strip() or (cfg["PROMPT_FILE"] and (KIT.parent / cfg["PROMPT_FILE"]).read_text().strip()) \
        or NEUTRAL_PROMPT
    if cfg["SPEECH_SECTION"]:
        prompt += "\n\n" + (KIT / "speech.md").read_text()
    return prompt + "\n\n" + SPOKEN


def nudge(session, said, log, hang_up):
    """Into a stretch of quiet: QUIET[said["n"]] (NEXT_WORD, then CHECK_IN, then GIVE_UP and hang_up() once it has
    played). said: {"n": prompts since the caller last spoke}. Nothing while the session is closing (the caller hung
    up); a closing session's refusal is logged as info, not raised. -> the prompt asked for, or None."""
    if said["n"] >= len(QUIET) or session._is_closing():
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
    if prompt is GIVE_UP:
        handle.add_done_callback(lambda h: None if h.interrupted else hang_up())  # they spoke over it: stay on
    else:
        session.reset_away_timer()  # the user is "away"; back to listening, so the timer runs again after this line
    return prompt


DEFAULTS = {
    "MODEL_BASE_URL": "http://127.0.0.1:8000/v1", "MODEL_API_KEY": "none", "MODEL_NAME": "call",
    "MODEL_TEMPERATURE": "0.9", "MODEL_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}',
    "STT_PROVIDER": "local", "STT_MODEL": "", "STT_BASE_URL": "", "STT_API_KEY": "",
    "TTS_PROVIDER": "local", "TTS_MODEL": "", "TTS_VOICE": "", "TTS_BASE_URL": "", "TTS_API_KEY": "",
    "TTS_FORM": "json", "TTS_SAMPLE_RATE": "24000",
    "PROMPT_FILE": "", "SPEECH_SECTION": "0", "SIZE_NOTE": "1", "HELLO_NOTE": "1", "GOODBYE_NOTE": "1",
    "SILENCE_NUDGE_S": "8",
}
CHOICES = {"STT_PROVIDER": ("local", "deepgram", "openai", "openai-compatible"),
           "TTS_PROVIDER": ("local", "cartesia", "elevenlabs", "openai", "openai-compatible"), "TTS_FORM": ("json", "form")}
# serve/speech.py, which ./up.sh starts for STT_PROVIDER=local or TTS_PROVIDER=local (a blank *_BASE_URL means these)
LOCAL_URL = {"STT": "http://127.0.0.1:8301/v1", "TTS": "http://127.0.0.1:8301"}
KEYS = {"deepgram": "DEEPGRAM_API_KEY", "openai": "OPENAI_API_KEY", "cartesia": "CARTESIA_API_KEY",
        "elevenlabs": "ELEVEN_API_KEY"}
FLAGS = ("SPEECH_SECTION", "SIZE_NOTE", "HELLO_NOTE", "GOODBYE_NOTE")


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
        cfg["MODEL_EXTRA_BODY"] = json.loads(cfg["MODEL_EXTRA_BODY"])
    except ValueError as e:
        raise ValueError(f"MODEL_EXTRA_BODY is not valid JSON: {e}") from None
    cfg["TTS_SAMPLE_RATE"] = int(cfg["TTS_SAMPLE_RATE"])
    cfg["SILENCE_NUDGE_S"] = float(cfg["SILENCE_NUDGE_S"])
    return cfg


def platform(system, machine, nvidia):
    """Where ./up.sh runs the model and the local voice: "mlx" on an Apple Silicon Mac, "cuda" with nvidia-smi, else None.
    system, machine: platform.system(), platform.machine(); nvidia: nvidia-smi is on the PATH."""
    if system == "Darwin" and machine == "arm64":
        return "mlx"
    return "cuda" if nvidia else None
