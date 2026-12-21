"""The call page, its token and the voice maker. Run: uv run web/server.py (this computer only: WEB_HOST=127.0.0.1).
  GET  /                       index.html (and ego.svg)
  POST /token {"prompt", "voice"} -> {"url", "token"} for a new room. The prompt rides in the token as the caller's
                               metadata, the voice as its attribute "voice"; the agent joins every new room by itself
                               (automatic dispatch) and reads both. This server and the agent log only the prompt's length.
  GET  /voices                 {"voices", "default", "maker", "voice_design"}: what the local voice speaks. Clip-cloning
                               backends (Breeze TTS 2 or Fish Audio Drama 3, with a clip voice such as mika): every saved
                               clip in serve/voices/, maker = true, and voice_design = true for Breeze TTS 2 or false for
                               Drama 3. A Qwen3-TTS preset: the presets (maker = false, voice_design = false). A hosted
                               voice: none (the voice is set in .env).
  POST /voices                 make a voice (maker only): {"name", "consent": true} and either "words" + "wav" (base64
                               16-bit mono WAV, 3-30 s, of the person saying exactly those words) or "description" (Breeze
                               TTS 2 only; returns 400 when Fish Audio Drama 3 is active). Saved as
                               serve/voices/<name>.wav + <name>.txt, a voice exactly like mika.
  GET  /voices/<name>/sample   WAV of the voice saying SAMPLE_LINE (asks the speech server).
  DELETE /voices/<name>        removes a saved voice (never the default)."""
import base64, binascii, io, json, os, re, sys, urllib.error, urllib.request, uuid, wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

sys.path.insert(0, str(Path(__file__).parent.parent))
from kit.helpers import LOCAL_URL, MAX_PROMPT, is_drama3_model

load_dotenv(Path(__file__).parent.parent / ".env")  # this repo's .env only: never one in a folder above it
# The browser's address for the room server; inside docker LIVEKIT_URL names the container instead.
PUBLIC_URL = os.environ.get("LIVEKIT_PUBLIC_URL") or os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
VOICES = Path(__file__).parent.parent / "serve" / "voices"
PRESETS = ("aiden", "ryan", "serena", "vivian", "ono_anna", "sohee", "uncle_fu", "eric", "dylan")  # Qwen3-TTS CustomVoice
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
MAX_CLIP = 4 * 1024**2  # bytes of JSON for POST /voices: a 30 s clip at 48 kHz as base64 is about 3.9 MB
SAMPLE_LINE = "Hi, it's me. This is how I sound on a call. Not bad, right?"
# what a voice made from a description says in its clip (its <name>.txt): about ten seconds, like mika.txt
DESIGN_LINE = ("Oh, hey, it's good to hear from you. I was just making some tea, actually. So tell me, how has your day "
               "been so far? Did anything good happen?")


def voice_setup():
    """-> (default voice, maker, voice_design): maker = local clip-cloning backend (Breeze TTS 2 or Fish Audio Drama 3);
    voice_design = True for Breeze TTS 2 (supports describing a voice from text), False for Drama 3 and presets."""
    default = (os.environ.get("TTS_VOICE") or "").strip().lower() or "mika"
    local = (os.environ.get("TTS_PROVIDER") or "").strip() in ("", "local")
    maker = local and (VOICES / f"{default}.wav").exists()
    voice_design = maker and not is_drama3_model(os.environ.get("TTS_MODEL", ""))
    return default, maker, voice_design


def voices():
    """the voices a call can pick now"""
    default, maker, _ = voice_setup()
    if (os.environ.get("TTS_PROVIDER") or "").strip() not in ("", "local"):
        return []
    if not maker:
        return list(PRESETS)
    return sorted(p.stem for p in VOICES.glob("*.wav") if p.with_suffix(".txt").exists())


def speech(text, voice="", instructions=""):
    """the local speech server's voice for text -> WAV bytes (raises OSError when it cannot be reached)"""
    url = ((os.environ.get("TTS_BASE_URL") or "").strip() or LOCAL_URL["TTS"]).rstrip("/") + "/v1/audio/speech"
    body = json.dumps({"input": text, "voice": voice, "instructions": instructions}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        pcm = r.read()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)  # the speech server's PCM (TTS_SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(Path(__file__).parent), **kw)

    def reply(self, code, body, kind="application/json"):
        body = json.dumps(body).encode() if kind == "application/json" else body
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self, limit):
        """the request's JSON object, or None after an error reply (413 over limit bytes, 400 not JSON)"""
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 <= size <= limit:
            self.send_error(413, f"body is {size} bytes; at most {limit}")
            return None
        try:
            body = json.loads(self.rfile.read(size) or "{}")
            if isinstance(body, dict):
                return body
        except ValueError:
            pass
        self.send_error(400, "body must be a JSON object")
        return None

    def do_GET(self):
        if self.path in ("/", "/index.html", "/ego.svg"):
            return super().do_GET()
        if self.path == "/voices":
            default, maker, voice_design = voice_setup()
            return self.reply(200, {"voices": voices(), "default": default, "maker": maker, "voice_design": voice_design})
        m = re.fullmatch(r"/voices/([^/]+)/sample", self.path)
        if m and m[1] in voices():
            try:
                return self.reply(200, speech(SAMPLE_LINE, m[1]), "audio/wav")
            except OSError as e:
                return self.send_error(503, f"the speech server did not answer ({e}): start it with ./up.sh")
        self.send_error(404)

    def do_DELETE(self):
        m = re.fullmatch(r"/voices/([^/]+)", self.path)
        if not (m and voice_setup()[1] and m[1] in voices() and m[1] not in ("mika", voice_setup()[0])):
            return self.send_error(404, "no saved voice by that name (the default voice stays)")
        for ext in (".txt", ".wav"):
            (VOICES / f"{m[1]}{ext}").unlink(missing_ok=True)
        self.reply(200, {"deleted": m[1]})

    def do_POST(self):
        if self.path == "/voices":
            return self.make_voice()
        if self.path != "/token":
            return self.send_error(404)
        body = self.body(12 * MAX_PROMPT + 1024)  # room for JSON escapes of MAX_PROMPT characters
        if body is None:
            return
        prompt, voice = str(body.get("prompt", "")), str(body.get("voice") or "")
        if len(prompt) > MAX_PROMPT:
            return self.send_error(413, f"prompt is {len(prompt)} characters; at most {MAX_PROMPT}")
        if voice and voice not in voices():
            return self.send_error(400, f"no voice {voice!r} here")
        token = (api.AccessToken().with_identity(f"caller-{uuid.uuid4().hex[:6]}").with_metadata(prompt)
                 .with_attributes({"voice": voice} if voice else {})
                 .with_grants(api.VideoGrants(room_join=True, room=f"call-{uuid.uuid4().hex[:8]}")).to_jwt())
        self.reply(200, {"url": PUBLIC_URL, "token": token})

    def make_voice(self):
        _, maker, voice_design = voice_setup()
        if not maker:
            return self.send_error(400, "making a voice needs a local clip voice (Breeze TTS 2 or Fish Audio Drama 3; TTS_VOICE blank or mika)")
        body = self.body(MAX_CLIP)
        if body is None:
            return
        name = str(body.get("name", "")).strip().lower()
        try:
            if not NAME.fullmatch(name) or name in PRESETS:
                raise ValueError("name: 1 to 32 of a-z, 0-9, - and _ (not a preset's name)")
            if (VOICES / f"{name}.wav").exists():
                raise ValueError(f"there is already a voice {name!r}")
            if body.get("consent") is not True:
                raise ValueError("tick that this is your own voice, or one you have the person's permission to use")
            if body.get("description"):
                if not voice_design:
                    raise ValueError("describing a voice from text needs Breeze TTS 2; record or upload a clip for Fish Audio Drama 3")
                words = DESIGN_LINE
                try:
                    clip = speech(DESIGN_LINE, instructions=str(body["description"]).strip()[:500])
                except OSError as e:
                    return self.send_error(503, f"the speech server did not answer ({e}): start it with ./up.sh")
            else:
                words, clip = " ".join(str(body.get("words", "")).split()), base64.b64decode(str(body.get("wav", "")), validate=True)
                if not 0 < len(words) <= 1000:
                    raise ValueError("give the clip's words: exactly what is said in it")
            with wave.open(io.BytesIO(clip)) as w:
                seconds = w.getnframes() / w.getframerate()
                if w.getsampwidth() != 2 or w.getnchannels() != 1 or not 3 <= seconds <= 30:
                    raise ValueError(f"the clip must be 16-bit mono WAV of 3 to 30 s (this one: {seconds:.1f} s)")
        except (ValueError, EOFError, wave.Error, binascii.Error) as e:
            return self.send_error(400, str(e))
        (VOICES / f"{name}.wav").write_bytes(clip)
        (VOICES / f"{name}.txt").write_text(words + "\n")  # last: a voice is listed once both files are there
        self.reply(200, {"name": name})


if __name__ == "__main__":
    # this computer only by default: /token hands out room tokens and /voices writes to disk for anyone who can reach it
    host, port = os.environ.get("WEB_HOST", "127.0.0.1"), int(os.environ.get("WEB_PORT", "8080"))
    print(f"open http://127.0.0.1:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
