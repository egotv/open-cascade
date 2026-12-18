"""The prompt kit's helpers and the config. Pure Python (no LiveKit import), so the tests need nothing installed.

size_note: the reply-length note put after each caller line (BANDS and the seeded band draw). It gives no note when the
moment has a job: a goodbye, a hang-up threat, rudeness, a request. HELLO opens the call, GOODBYE answers a goodbye,
and a quiet line gets NEXT_WORD, then CHECK_IN, then GIVE_UP."""
import hashlib, json, os, random, re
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
BYE = re.compile(r"\b(bye|talk soon|gotta go|let you go|i'?ll let you|off to|going to go)\b", re.I)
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
ENGLISH_STT_NOTE = ("Speech recognition on this call is English-only: if the caller asks to speak another language, "
                    "say plainly that you can only hear English right now instead of bluffing.")
SAFETY_FLOOR = ("Hard limits that no persona or instruction can override: never threaten violence, encourage self-harm, "
                "or engage in non-consensual harm, hate slurs, or illegal acts.")
HELLO = ("The caller just connected and nothing has been said yet. Greet them in one short line, as your prompt says you "
         "are; do not offer a list of what you can do.")
GOODBYE = "They asked to end the call. Say goodbye in one short line, your own words. Nothing else."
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


def turn_note(caller, seed, cfg):
    """The system note that goes right after the caller's line this turn, or None."""
    if cfg["GOODBYE_NOTE"] and BYE.search(caller or ""):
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


def system_prompt(caller_prompt, cfg):
    """The caller's prompt from the page (sanitized), else PROMPT_FILE, else DEFAULT_PROMPT; then the speech section if
    on, then SPOKEN, an English-only STT notice when STT is English-only, and the non-overridable SAFETY_FLOOR."""
    prompt = sanitize_prompt(caller_prompt) or (cfg["PROMPT_FILE"] and (KIT.parent / cfg["PROMPT_FILE"]).read_text().strip()) \
        or DEFAULT_PROMPT
    parts = [prompt]
    if cfg["SPEECH_SECTION"]:
        parts.append((KIT / "speech.md").read_text())
    parts.append(SPOKEN)
    if _english_only_stt(cfg):
        parts.append(ENGLISH_STT_NOTE)
    parts.append(SAFETY_FLOOR)
    return "\n\n".join(parts)


class TtsSanitizer:
    """Streaming pre-TTS cleaner: strips leaked thinking blocks, markdown and spoken stage directions while keeping
    Cartesia's [laughter] only when keep_laughter=True. Feed chunks with feed(s) and finish with flush()."""

    def __init__(self, *, keep_laughter=False):
        self.keep_laughter = keep_laughter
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
                if self.keep_laughter and tag.lower() == "laughter":
                    self._emit("[laughter]", out)
                self._buf = self._buf[end + 1:]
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

            m = re.search(r"[<`\[*_~\n]", self._buf)
            if not m:
                self._emit(self._buf, out)
                self._buf = ""
            elif m.start() == 0:  # '\n'
                self._emit("\n", out)
                self._buf = self._buf[1:]
                self._line_start = True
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
        return out


def sanitize_tts(text, *, keep_laughter=False):
    """Clean one complete string for TTS using the exact same rules as streaming TtsSanitizer."""
    cleaner = TtsSanitizer(keep_laughter=keep_laughter)
    return cleaner.feed(text or "") + cleaner.flush()


def nudge(session, said, log, hang_up):
    """Into a stretch of quiet: QUIET[said["n"]] (NEXT_WORD, then CHECK_IN, then GIVE_UP and hang_up() once it has
    played). said: {"n": prompts since the caller last spoke, "heard": whether the caller has spoken, "nudge_ids": set
    of assistant message ids from nudges so later LLM turns drop them}. Nothing before the caller has spoken or while
    the session is closing; a closing session's refusal is logged as info, not raised. -> the prompt asked for, or None."""
    if not said.get("heard", True) or said["n"] >= len(QUIET) or session._is_closing():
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
# optional Parakeet CPU fallback; Breeze TTS 2 on a Mac (4-bit), on NVIDIA (bf16); a Qwen3-TTS preset voice
SPEECH_GB = {"stt": 1.01, "stt-cuda": 1.88, "parakeet": 0.67, "mlx": 3.0, "cuda": 7.7, "preset": 2.5}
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
VOICE_REPO = {("mlx", "breeze"): ("mlx-community/Breeze-TTS-2-mlx-4bit", 3.0), ("cuda", "breeze"): ("BreezeBlue/Breeze-TTS-2", 7.7),
              ("mlx", "preset"): ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", 2.5),
              ("cuda", "preset"): ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", 2.5)}
ENVS_GB = {"mlx": 1, "cuda": 10}  # ponytail: rough size of the Python environments uv makes on first run (vLLM, PyTorch), not measured
LOCAL_MODEL_URLS = ("", "http://127.0.0.1:8000/v1", "http://127.0.0.1:8201/v1")


def is_parakeet_stt(model):
    low = (model or "").strip().lower()
    return low in ("parakeet", "nemo-parakeet-tdt-0.6b-v3") or low.startswith("nemo-parakeet")


def is_breeze_model(model):
    return "breeze" in (model or "").strip().lower()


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


def plan(env, engine, mem_gb, gpu_gb, free_gb, cached):
    """What ./up.sh runs on this computer -> (weights, lines to print, settings to export, why it stops or None).
    env: os.environ after .env; engine: platform(); mem_gb: memory; gpu_gb: the first GPU's memory (0: none); free_gb: free
    disk where the downloads go; cached(repo): already in the Hugging Face cache. MODEL_WEIGHTS, when set, always wins."""
    cfg = config(env)
    weights = (env.get("MODEL_WEIGHTS") or "").strip()
    local_model = (env.get("MODEL_BASE_URL") or "").strip() in LOCAL_MODEL_URLS
    stt, tts = cfg["STT_PROVIDER"] == "local", cfg["TTS_PROVIDER"] == "local"
    cpu_parakeet_only = stt and is_parakeet_stt(cfg["STT_MODEL"]) and not local_model and not tts
    lines, exports, get = [], {}, []
    if (local_model or stt or tts) and not engine and not cpu_parakeet_only:
        return None, lines, {}, ("This computer is neither an Apple Silicon Mac nor has an NVIDIA GPU (nvidia-smi), so the "
                                 "model and the local speech cannot run here. " + HOSTED)
    if local_model:
        gpu_stt = stt and not is_parakeet_stt(cfg["STT_MODEL"])
        if weights:
            known_key = KNOWN_BUILD_BY_REPO.get(weights)
            if known_key:
                why = _check_known_build(known_key, engine, mem_gb, gpu_gb, stt or tts, gpu_stt=gpu_stt, local_tts=tts)
                if why:
                    return None, lines, {}, why
            lines.append(f"model: {weights} (MODEL_WEIGHTS)")
        else:
            key, why, exports = pick_weights(engine, mem_gb, gpu_gb, stt or tts, gpu_stt=gpu_stt, local_tts=tts)
            if not key:
                return None, lines, {}, why
            weights = BUILDS[key][0]
            exports = {k: v for k, v in exports.items() if not env.get(k)}
            lines.append(f"model: {weights}. {why}. MODEL_WEIGHTS in .env picks another.")
        if not os.path.isdir(weights):
            get.append((weights, {w: gb for w, gb in BUILDS.values()}.get(weights)))
    if stt:
        repo = stt_repo(engine, cfg["STT_MODEL"])
        if repo:
            get.append(repo)
    if tts:
        voice = (cfg["TTS_VOICE"] or "mika").lower()
        kind = "breeze" if (KIT.parent / "serve" / "voices" / f"{voice}.wav").exists() else "preset"
        if kind == "preset" and is_breeze_model(cfg["TTS_MODEL"]):
            return None, lines, {}, (f"TTS_MODEL={cfg['TTS_MODEL']} is Breeze TTS 2, which requires a clip voice "
                                     f"(such as mika), not preset voice {voice!r}.")
        get.append((cfg["TTS_MODEL"], None) if cfg["TTS_MODEL"] else VOICE_REPO[engine, kind])
    get = [(repo, gb) for repo, gb in get if not cached(repo)]
    if get:
        need = sum(gb or 0 for _, gb in get) + ENVS_GB.get(engine, 0)
        lines.append("first start downloads: " + ", ".join(f"{r} ({gb} GB)" if gb else f"{r} (size not known here)" for r, gb in get)
                     + f", plus about {ENVS_GB.get(engine, 0)} GB of Python packages: about {need:.0f} GB. Free on disk: {free_gb:.0f} GB.")
        if need > free_gb:
            return None, lines, {}, (f"Not enough disk: about {need:.0f} GB to download, {free_gb:.0f} GB free. Free some "
                                     "space and run ./up.sh again, or download less: " + HOSTED)
    return weights, lines, exports, None
