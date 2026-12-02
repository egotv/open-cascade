"""serve/speech.py's HTTP side against the agent's own local STT and TTS clients, with stand-in models (no download)."""
import asyncio, os, sys
from pathlib import Path

from aiohttp import web

os.environ.update(STT_PROVIDER="local", TTS_PROVIDER="local")
sys.path.insert(0, str(Path(__file__).parent.parent / "serve"))
import agent, speech
from livekit import rtc
from livekit.agents import APIConnectOptions, utils


def test_agent_talks_to_the_local_speech_server():
    heard, said = [], []

    def transcribe(wav):
        heard.append(wav)
        return "hello there"

    def speak(text, voice):
        said.append((text, voice))
        yield b"\1\0" * 1200
        yield b"\2\0" * 1200

    async def run():
        runner = web.AppRunner(speech.app(transcribe, speak))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        utils.http_context._new_session_ctx()
        cfg = {**agent.CFG, "STT_BASE_URL": f"http://127.0.0.1:{port}/v1", "TTS_BASE_URL": f"http://127.0.0.1:{port}"}
        try:
            frame = rtc.AudioFrame(b"\0\0" * 1600, sample_rate=16000, num_channels=1, samples_per_channel=1600)
            event = await agent.make_stt(cfg).recognize([frame], conn_options=APIConnectOptions(max_retry=0))
            audio = await agent.make_tts(cfg).synthesize("Hi.", conn_options=APIConnectOptions(max_retry=0)).collect()
            return event.alternatives[0].text, audio
        finally:
            await utils.http_context.http_session().close()
            await runner.cleanup()

    text, audio = asyncio.run(run())
    assert text == "hello there" and heard[0][:4] == b"RIFF"
    assert said == [("Hi.", speech.VOICE)] and audio.samples_per_channel >= 2400


def test_wav_to_float():
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\x40\0\xc0" * 10)  # left +0.5, right -0.5: the mix is silence
    got = []
    speech_asr = type("A", (), {"recognize": lambda self, a, sample_rate: got.append((a, sample_rate)) or "x"})()
    sys.modules["onnx_asr"] = type(sys)("onnx_asr")
    sys.modules["onnx_asr"].load_model = lambda *a, **k: speech_asr
    try:
        assert speech.load_stt()(buf.getvalue()) == "x"
    finally:
        del sys.modules["onnx_asr"]
    audio, rate = got[0]
    assert rate == 16000 and len(audio) == 10 and abs(audio).max() == 0
    assert speech.pcm([1.5, -1.0, 0.0]) == b"\xff\x7f\x01\x80\0\0"
