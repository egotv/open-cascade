"""The call page and its token: GET / -> index.html, POST /token {"prompt"} -> {"url", "token"} for a new room.
The prompt rides in the token as the caller's metadata; the agent joins every new room by itself (automatic dispatch)
and reads it. This server and the agent log only the prompt's length. Run: uv run web/server.py"""
import json, os, sys, uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

sys.path.insert(0, str(Path(__file__).parent.parent))
from kit.helpers import MAX_PROMPT

load_dotenv()
# The browser's address for the room server; inside docker LIVEKIT_URL names the container instead.
PUBLIC_URL = os.environ.get("LIVEKIT_PUBLIC_URL") or os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(Path(__file__).parent), **kw)

    def do_GET(self):
        return super().do_GET() if self.path in ("/", "/index.html") else self.send_error(404)

    def do_POST(self):
        if self.path != "/token":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 <= size <= 12 * MAX_PROMPT + 1024:  # room for JSON escapes of MAX_PROMPT characters
                return self.send_error(413, f"body is {size} bytes")
            prompt = str(json.loads(self.rfile.read(size) or "{}").get("prompt", ""))
        except (ValueError, AttributeError):
            return self.send_error(400, "body must be JSON: {\"prompt\": \"...\"}")
        if len(prompt) > MAX_PROMPT:
            return self.send_error(413, f"prompt is {len(prompt)} characters; at most {MAX_PROMPT}")
        token = (api.AccessToken().with_identity(f"caller-{uuid.uuid4().hex[:6]}").with_metadata(prompt)
                 .with_grants(api.VideoGrants(room_join=True, room=f"call-{uuid.uuid4().hex[:8]}")).to_jwt())
        body = json.dumps({"url": PUBLIC_URL, "token": token}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    # this computer only by default: /token hands out room tokens to anyone who can reach it
    host, port = os.environ.get("WEB_HOST", "127.0.0.1"), int(os.environ.get("WEB_PORT", "8080"))
    print(f"open http://127.0.0.1:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
