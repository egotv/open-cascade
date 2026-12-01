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
    assert post(b"")[0] == 200  # no prompt: the agent falls back to PROMPT_FILE or the neutral line
