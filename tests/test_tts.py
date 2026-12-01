"""The own-server TTS adapter against a local aiohttp server: a stall times out, 409 is retried, other 4xx are not."""
import asyncio, os
import pytest
from aiohttp import web

os.environ.update(DEEPGRAM_API_KEY="k", CARTESIA_API_KEY="k")
import agent
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, APITimeoutError, utils


async def speak(handler, monkeypatch, timeout_s=30):
    app = web.Application()
    app.router.add_post("/v1/audio/speech", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    monkeypatch.setattr(agent, "SENTENCE_TIMEOUT_S", timeout_s)
    utils.http_context._new_session_ctx()
    voice = agent.SpeechServer({**agent.CFG, "TTS_BASE_URL": f"http://127.0.0.1:{port}"})
    try:
        return await voice.synthesize("hi", conn_options=APIConnectOptions(max_retry=0)).collect()
    finally:
        await utils.http_context.http_session().close()
        await runner.cleanup()


def run(handler, monkeypatch, **kw):
    return asyncio.run(speak(handler, monkeypatch, **kw))


def reply(**kw):
    async def handler(request):
        return web.Response(**kw)
    return handler


def test_pcm_is_played(monkeypatch):
    frame = run(reply(body=b"\0\0" * 2400, content_type="audio/pcm"), monkeypatch)
    assert frame.samples_per_channel >= 2400


def test_stall_times_out(monkeypatch):
    async def stall(r):
        await asyncio.sleep(1)
    with pytest.raises(APITimeoutError):
        run(stall, monkeypatch, timeout_s=0.2)


def test_busy_is_retryable(monkeypatch):
    with pytest.raises(APIConnectionError) as e:
        run(reply(status=409, text="busy"), monkeypatch)
    assert e.value.retryable


def test_bad_request_is_not_retried(monkeypatch):
    with pytest.raises(APIStatusError) as e:
        run(reply(status=400, text="bad"), monkeypatch)
    assert not e.value.retryable
