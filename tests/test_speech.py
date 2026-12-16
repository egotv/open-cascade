"""serve/speech.py's HTTP side against the agent's own local STT and TTS clients, with stand-in models (no download)."""
import asyncio, os, sys
from pathlib import Path

import aiohttp, pytest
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

    def speak(text, voice, instructions):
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


def test_empty_result_is_asked_again_with_silence_around_it():
    """Parakeet gives "" for some cuts of one short word; the server asks again once with 0.25 s of silence each side"""
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\x40" * 1600)
    got = []
    answers = iter(["", "Hey."])
    speech_asr = type("A", (), {"recognize": lambda self, a, sample_rate: got.append(a) or next(answers)})()
    sys.modules["onnx_asr"] = type(sys)("onnx_asr")
    sys.modules["onnx_asr"].load_model = lambda *a, **k: speech_asr
    try:
        assert speech.load_stt()(buf.getvalue()) == "Hey."
    finally:
        del sys.modules["onnx_asr"]
    assert [len(a) for a in got] == [1600, 1600 + 2 * 4000]  # padded with 0.25 s of zeros each side
    assert abs(got[1][:4000]).max() == 0 and abs(got[1][-4000:]).max() == 0 and got[1][4000] == 0.5


def test_mika_loads_breeze_with_the_shipped_clip_and_a_preset_loads_customvoice(monkeypatch, tmp_path):
    """load_tts with stand-in MLX modules: mika -> Breeze TTS 2 (4-bit) cloning serve/voices/mika.*, 2 GiB cache cap,
    a warm-up; any other clip in voices/ per request, with no reload; a description -> Breeze's voice design (CFG 4);
    a voice with no clip -> ValueError (the 400); aiden -> the Qwen3-TTS CustomVoice preset, which refuses clips"""
    loaded, calls, limit = [], [], []
    model = type("M", (), {"generate": lambda self, **kw: calls.append(kw) or iter([type("R", (), {"audio": [0.5]})()])})()
    core, utils = type(sys)("mlx.core"), type(sys)("mlx_audio.tts.utils")
    core.set_cache_limit = limit.append
    utils.load_model = lambda name: loaded.append(name) or model
    for m in ("mlx", "mlx_audio", "mlx_audio.tts"):
        monkeypatch.setitem(sys.modules, m, type(sys)(m))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", utils)

    speak = speech.load_tts("mlx", "", "mika")
    assert loaded == [speech.BREEZE["mlx"]] == ["mlx-community/Breeze-TTS-2-mlx-4bit"] and limit == [2 * 1024**3]
    assert len(calls) == 1 and calls[0]["text"] == "Okay."  # the warm-up
    assert list(speak("Hi.", "Mika")) == [speech.pcm([0.5])]
    assert calls[1]["ref_audio"] == os.path.join(speech.VOICES, "mika.wav") and calls[1]["stream"]
    assert calls[1]["ref_text"] == open(os.path.join(speech.VOICES, "mika.txt")).read().strip() != ""
    shipped = speech.VOICES
    monkeypatch.setattr(speech, "VOICES", str(tmp_path))
    (tmp_path / "kris.wav").write_bytes(b"RIFF"), (tmp_path / "kris.txt").write_text("my words\n")
    assert list(speak("Hi.", "kris")) and calls[-1]["ref_audio"] == str(tmp_path / "kris.wav") and calls[-1]["ref_text"] == "my words"
    assert list(speak("Hi.", "", "a deep old man")) and calls[-1]["instruct"] == "a deep old man" and calls[-1]["cfg_scale"] == 4.0
    assert "ref_audio" not in calls[-1] and loaded == [speech.BREEZE["mlx"]]  # one model, loaded once
    for bad in ("aiden", "../kris"):
        with pytest.raises(ValueError, match="no clip"):
            next(speak("Hi.", bad))
    monkeypatch.setattr(speech, "VOICES", shipped)

    speak = speech.load_tts("mlx", "", "aiden")
    assert list(speak("Hi.", "aiden")) and loaded[-1] == speech.TTS["mlx"]
    assert calls[-1]["voice"] == "aiden" and "ref_audio" not in calls[-1]
    for voice, instructions in (("mika", ""), ("aiden", "a deep old man")):
        with pytest.raises(ValueError, match="clip voice"):
            next(speak("Hi.", voice, instructions))
    with pytest.raises(SystemExit, match="a name, not a path"):
        speech.load_tts("mlx", "", "../x")


@pytest.mark.parametrize("voice", [123, 0, False, [], {}])
def test_a_voice_that_is_not_a_string_is_a_400(voice):
    async def run():
        runner = web.AppRunner(speech.app(None, lambda text, voice, instructions: iter([b"\0\0"])))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as s:
                async with s.post(f"http://127.0.0.1:{port}/v1/audio/speech", json={"input": "Hi.", "voice": voice}) as r:
                    return r.status
        finally:
            await runner.cleanup()
    assert asyncio.run(run()) == 400


def test_stt_worker_is_not_blocked_by_in_flight_tts_and_tts_keeps_single_thread():
    """STT_WORKER and TTS_WORKER are independent single-thread pools: an active TTS call never stalls Parakeet STT,
    while TTS calls stay on one dedicated thread for MLX array thread affinity."""
    import threading

    tts_entered = threading.Event()
    release_tts = threading.Event()
    stt_threads, tts_threads = [], []

    def transcribe(wav):
        stt_threads.append(threading.get_ident())
        return "heard while speaking"

    def speak(text, voice, instructions):
        tts_threads.append(threading.get_ident())
        if text == "block":
            tts_entered.set()
            assert release_tts.wait(timeout=5.0)
        yield b"\1\0" * 600

    async def run():
        runner = web.AppRunner(speech.app(transcribe, speak))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as s:
                async def post_tts(text):
                    async with s.post(f"http://127.0.0.1:{port}/v1/audio/speech", json={"input": text, "voice": "mika"}) as r:
                        return r.status, await r.read()

                tts_task = asyncio.create_task(post_tts("block"))
                while not tts_entered.is_set():
                    await asyncio.sleep(0.01)

                # STT must finish while TTS is still blocked inside TTS_WORKER
                form = aiohttp.FormData()
                form.add_field("file", b"RIFF", filename="clip.wav", content_type="audio/wav")
                async with s.post(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=form) as r:
                    stt_status, stt_body = r.status, await r.json()

                release_tts.set()
                tts1 = await tts_task
                tts2 = await post_tts("second")
                return stt_status, stt_body, tts1, tts2
        finally:
            release_tts.set()
            await runner.cleanup()

    stt_status, stt_body, tts1, tts2 = asyncio.run(run())
    assert stt_status == 200 and stt_body == {"text": "heard while speaking"}
    assert tts1[0] == 200 and tts2[0] == 200
    assert len(tts_threads) == 2 and len(set(tts_threads)) == 1  # single TTS thread preserved
    assert stt_threads[0] != tts_threads[0]  # STT ran on its own worker thread
