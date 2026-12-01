"""The call page and its token: GET / -> index.html, GET /token -> {"url", "token"} for a new room.
The agent joins every new room by itself (automatic dispatch). Run: uv run web/server.py"""
import json, os, uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

load_dotenv()
# The browser's address for the room server; inside docker LIVEKIT_URL names the container instead.
PUBLIC_URL = os.environ.get("LIVEKIT_PUBLIC_URL") or os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(Path(__file__).parent), **kw)

    def do_GET(self):
        if self.path != "/token":
            return super().do_GET() if self.path in ("/", "/index.html") else self.send_error(404)
        room = f"call-{uuid.uuid4().hex[:8]}"
        token = (api.AccessToken().with_identity(f"caller-{uuid.uuid4().hex[:6]}")
                 .with_grants(api.VideoGrants(room_join=True, room=room)).to_jwt())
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
