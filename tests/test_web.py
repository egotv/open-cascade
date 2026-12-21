"""POST /token: the prompt goes into the caller's token as metadata, at most MAX_PROMPT characters (over -> 413)."""
import base64, json, os, sys, threading, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

os.environ.update(LIVEKIT_API_KEY="devkey", LIVEKIT_API_SECRET="a-test-secret-of-at-least-32-chars")
sys.path.insert(0, str(Path(__file__).parent.parent / "web"))
import server
from kit.helpers import MAX_PROMPT


@pytest.fixture(scope="module")
def post():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(body):
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/token", data=body, method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                claims = json.loads(r.read())["token"].split(".")[1]
                return 200, json.loads(base64.urlsafe_b64decode(claims + "=="))
        except urllib.error.HTTPError as e:
            return e.code, None
    yield post
    httpd.shutdown()


def test_prompt_rides_in_the_token(post):
    prompt = "You are a chef." + "x" * (MAX_PROMPT - 15)
    code, claims = post(json.dumps({"prompt": prompt}).encode())
    assert code == 200 and claims["metadata"] == prompt and claims["video"]["roomJoin"]


def test_too_long_or_bad_body(post):
    assert post(json.dumps({"prompt": "x" * (MAX_PROMPT + 1)}).encode())[0] == 413
    assert post(b"not json")[0] == 400
    assert post(b"")[0] == 200  # no prompt: the agent falls back to PROMPT_FILE or DEFAULT_PROMPT


def call(port, method, path, body=None):
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def site(monkeypatch, tmp_path):
    """the page server with serve/voices/ in tmp_path (mika in it), and a stand-in speech server: -> (port, asked)"""
    (tmp_path / "mika.wav").write_bytes(b"x"), (tmp_path / "mika.txt").write_text("words\n")
    monkeypatch.setattr(server, "VOICES", tmp_path)
    for k in ("TTS_PROVIDER", "TTS_VOICE", "TTS_MODEL"):
        monkeypatch.delenv(k, raising=False)
    asked = []
    monkeypatch.setattr(server, "speech", lambda text, voice="", instructions="": asked.append((text, voice, instructions)) or clip(10))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], asked
    httpd.shutdown()


def clip(seconds, rate=24000, channels=1):
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate) * channels)
    return buf.getvalue()


def test_the_page_and_its_logo_load_with_nothing_else_running(site):
    port, _ = site
    assert call(port, "GET", "/")[0] == 200 and b"Make a voice" in call(port, "GET", "/")[1]
    assert call(port, "GET", "/ego.svg")[0] == 200
    assert call(port, "GET", "/server.py")[0] == 404


def test_make_a_voice_from_a_clip_then_call_with_it(site, tmp_path):
    port, asked = site
    assert json.loads(call(port, "GET", "/voices")[1]) == {"voices": ["mika"], "default": "mika", "maker": True, "voice_design": True}
    wav = base64.b64encode(clip(10)).decode()
    good = {"name": "Caller-1", "consent": True, "words": " Hey,  it's me. ", "wav": wav}
    assert call(port, "POST", "/voices", {**good, "consent": False})[0] == 400  # no tick, no voice
    assert call(port, "POST", "/voices", good) == (200, b'{"name": "caller-1"}')
    assert (tmp_path / "caller-1.txt").read_text() == "Hey, it's me.\n" and (tmp_path / "caller-1.wav").read_bytes() == clip(10)
    assert json.loads(call(port, "GET", "/voices")[1])["voices"] == ["caller-1", "mika"]
    assert call(port, "POST", "/voices", good)[0] == 400  # the name is taken
    code, body = call(port, "GET", "/voices/caller-1/sample")
    assert code == 200 and body[:4] == b"RIFF" and asked[-1][1] == "caller-1"
    req = urllib.request.Request(f"http://127.0.0.1:{port}/token", json.dumps({"voice": "caller-1"}).encode(), method="POST")
    claims = json.loads(base64.urlsafe_b64decode(json.loads(urllib.request.urlopen(req).read())["token"].split(".")[1] + "=="))
    assert claims["attributes"] == {"voice": "caller-1"}
    assert call(port, "POST", "/token", {"voice": "nobody"})[0] == 400
    assert call(port, "DELETE", "/voices/mika")[0] == 404 and call(port, "DELETE", "/voices/caller-1")[0] == 200
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mika.txt", "mika.wav"]


def test_make_a_voice_from_a_description(site, tmp_path):
    port, asked = site
    assert call(port, "POST", "/voices", {"name": "old-man", "consent": True, "description": "a deep old man"})[0] == 200
    assert asked == [(server.DESIGN_LINE, "", "a deep old man")]
    assert (tmp_path / "old-man.txt").read_text() == server.DESIGN_LINE + "\n"


@pytest.mark.parametrize("body", [
    {"name": "../x", "consent": True, "words": "hi", "wav": base64.b64encode(clip(10)).decode()},  # a path
    {"name": "aiden", "consent": True, "words": "hi", "wav": base64.b64encode(clip(10)).decode()},  # a preset
    {"name": "a", "consent": True, "words": "", "wav": base64.b64encode(clip(10)).decode()},  # no words
    {"name": "a", "consent": True, "words": "hi", "wav": base64.b64encode(clip(2)).decode()},  # too short
    {"name": "a", "consent": True, "words": "hi", "wav": base64.b64encode(clip(31, 8000)).decode()},  # too long
    {"name": "a", "consent": True, "words": "hi", "wav": base64.b64encode(clip(10, channels=2)).decode()},  # stereo
    {"name": "a", "consent": True, "words": "hi", "wav": "not base64!"},
    {"name": "a", "consent": True, "words": "hi", "wav": base64.b64encode(b"RIFF not a wav").decode()},
])
def test_bad_voices_are_refused_and_nothing_is_written(site, tmp_path, body):
    assert call(site[0], "POST", "/voices", body)[0] == 400
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mika.txt", "mika.wav"]


def test_upload_size_cap_and_no_maker_without_breeze(site, monkeypatch, tmp_path):
    port, _ = site
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.putrequest("POST", "/voices"), c.putheader("Content-Length", str(server.MAX_CLIP + 1)), c.endheaders()
    assert c.getresponse().status == 413  # refused on the header, before the body is read
    monkeypatch.setenv("TTS_VOICE", "aiden")  # a Qwen3-TTS preset: no clips, no maker
    assert json.loads(call(port, "GET", "/voices")[1]) == {
        "voices": list(server.PRESETS), "default": "aiden", "maker": False, "voice_design": False,
    }
    assert call(port, "POST", "/voices", {"name": "a", "consent": True, "description": "x"})[0] == 400
    monkeypatch.setenv("TTS_PROVIDER", "cartesia")  # hosted: the voice is set in .env
    assert json.loads(call(port, "GET", "/voices")[1])["voices"] == []


def test_drama3_web_voices_disables_voice_design_but_keeps_clip_upload(site, monkeypatch, tmp_path):
    port, asked = site
    monkeypatch.setenv("TTS_MODEL", "mlx-community/fish-audio-drama-3-4bit")
    assert json.loads(call(port, "GET", "/voices")[1]) == {
        "voices": ["mika"], "default": "mika", "maker": True, "voice_design": False,
    }
    # Voice description is rejected with 400 under Drama 3 and nothing is written
    code, body = call(port, "POST", "/voices", {"name": "old-man", "consent": True, "description": "a deep old man"})
    assert code == 400 and b"Breeze TTS 2" in body
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mika.txt", "mika.wav"]
    # Uploading/recording a clip, hearing a sample, and deleting still work cleanly
    wav = base64.b64encode(clip(10)).decode()
    assert call(port, "POST", "/voices", {"name": "my-clip", "consent": True, "words": "Hello there.", "wav": wav}) == (200, b'{"name": "my-clip"}')
    sample_code, sample_wav = call(port, "GET", "/voices/my-clip/sample")
    assert sample_code == 200 and sample_wav[:4] == b"RIFF" and asked[-1][1] == "my-clip"
    assert call(port, "DELETE", "/voices/my-clip")[0] == 200


@pytest.mark.parametrize("module", ["server", "agent"])
def test_only_the_repos_own_env_is_read_never_a_parent_folders(tmp_path, module):
    """a .env in a folder above the repo (say, another project's keys) must never reach the page or the agent"""
    import shutil, subprocess
    repo = Path(__file__).parent.parent
    (tmp_path / ".env").write_text("LIVEKIT_URL=wss://parent-folder.example\n")
    copy = tmp_path / "open-cascade"
    shutil.copytree(repo / "web", copy / "web"), shutil.copytree(repo / "kit", copy / "kit"), shutil.copy(repo / "agent.py", copy)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LIVEKIT")}
    code = "import os, sys; sys.path.insert(0, 'web'); import %s; print(os.environ.get('LIVEKIT_URL'))" % module
    run = lambda: subprocess.run([sys.executable, "-c", code], cwd=copy, env=env, capture_output=True, text=True).stdout.split()[-1]
    assert run() == "None"  # the parent's .env is ignored
    (copy / ".env").write_text("LIVEKIT_URL=ws://127.0.0.1:7999\n")
    assert run() == "ws://127.0.0.1:7999"  # the repo's own .env is read


def test_index_html_aec_ux_and_default_prompt():
    from kit.helpers import DEFAULT_PROMPT
    html = (Path(__file__).parent.parent / "web" / "index.html").read_text()
    assert DEFAULT_PROMPT in html
    assert "echoCancellation: true" in html
    assert "noiseSuppression: true" in html
    assert "autoGainControl: true" in html
    assert "setMicrophoneEnabled(true, MIC_AUDIO)" in html
    assert 'id="voicehint"' in html and "setCallControls(true)" in html
    assert "Mic live" in html and "Requesting microphone" in html
    assert "r.voice_design" in html and 'data-mode="describe"' in html and "Built with Fish Audio" in html
    assert 'id="fishattr"' in html
