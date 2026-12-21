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


def _wav(samples, rate=16000, channels=1, width=2):
    import io, wave
    import numpy as np
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(width), w.setframerate(rate)
        if width == 2:
            w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
        else:
            w.writeframes(bytes(samples))
    return buf.getvalue()


def test_agent_stt_language_passthrough():
    """STT_LANGUAGE flows from .env/cfg -> agent.make_stt -> multipart `language` field on /v1/audio/transcriptions."""
    seen = []

    def transcribe(wav, language=None):
        seen.append(language)
        return f"ok:{language}"

    async def run():
        runner = web.AppRunner(speech.app(transcribe, None))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        frame = rtc.AudioFrame(b"\0\x20" * 1600, sample_rate=16000, num_channels=1, samples_per_channel=1600)
        out = []
        try:
            for stt_lang in ("", "auto", "es", "ja", "ar", "zh-HK", "zh_yue"):
                cfg = {**agent.CFG, "STT_PROVIDER": "local", "STT_LANGUAGE": stt_lang,
                       "STT_BASE_URL": f"http://127.0.0.1:{port}/v1"}
                client = agent.make_stt(cfg)
                try:
                    ev = await client.recognize([frame], conn_options=APIConnectOptions(max_retry=0))
                    out.append(ev.alternatives[0].text)
                finally:
                    await client.aclose()
        finally:
            await runner.cleanup()
        return out

    assert asyncio.run(run()) == ["ok:None", "ok:None", "ok:es", "ok:ja", "ok:ar", "ok:yue", "ok:yue"]
    assert seen == [None, None, "es", "ja", "ar", "yue", "yue"]
    assert speech.normalize_language(seen[-1]) == "Cantonese"


def test_wav_to_float_and_silence_gate(monkeypatch):
    """Stereo downmixes to mono float32; digital silence and low room noise return '' before calling ASR."""
    import numpy as np
    # Stereo non-silent: left +0.5 (16384), right +0.25 (8192) -> mono +0.375
    stereo_speech = _wav([16384, 8192] * 40, rate=16000, channels=2)
    # Stereo cancellation: left +0.5, right -0.5 -> mono 0.0 (silence)
    stereo_silent = _wav([16384, -16384] * 40, rate=16000, channels=2)
    zeros_2s = _wav(np.zeros(32000, dtype=np.int16), rate=16000, channels=1)
    rng = np.random.default_rng(7)
    room_noise = _wav((rng.normal(0.0, 10 ** (-55 / 20), size=32000) * 32767).astype(np.int16), rate=16000, channels=1)

    got = []
    speech_asr = type("A", (), {"recognize": lambda self, a, sample_rate: got.append((a, sample_rate)) or "x"})()
    mod = type(sys)("onnx_asr")
    mod.load_model = lambda *a, **k: speech_asr
    monkeypatch.setitem(sys.modules, "onnx_asr", mod)

    transcribe = speech.load_stt("cpu", "parakeet")
    assert transcribe(stereo_silent) == ""
    assert transcribe(zeros_2s) == ""
    assert transcribe(room_noise) == ""
    assert got == []  # ASR was never called for silence or low room noise

    assert transcribe(stereo_speech) == "x"
    audio, rate = got[0]
    assert rate == 16000 and len(audio) == 40 and abs(audio[0] - 0.375) < 1e-4
    assert speech.pcm([1.5, -1.0, 0.0]) == b"\xff\x7f\x01\x80\0\0"


def test_empty_result_is_asked_again_with_silence_around_it(monkeypatch):
    """Parakeet CPU fallback: an empty result on a short non-silent word is retried once with 0.25 s silence padding."""
    wav = _wav([16384] * 1600, rate=16000, channels=1)
    got = []
    answers = iter(["", "Hey."])
    speech_asr = type("A", (), {"recognize": lambda self, a, sample_rate: got.append(a) or next(answers)})()
    mod = type(sys)("onnx_asr")
    mod.load_model = lambda *a, **k: speech_asr
    monkeypatch.setitem(sys.modules, "onnx_asr", mod)

    assert speech.load_stt("mlx", "", "parakeet")(wav) == "Hey."
    assert [len(a) for a in got] == [1600, 1600 + 2 * 4000]  # padded with 0.25 s of zeros each side
    assert abs(got[1][:4000]).max() == 0 and abs(got[1][-4000:]).max() == 0 and got[1][4000] == 0.5


def test_qwen3_asr_mlx_loader_dispatch_language_resample_and_retry(monkeypatch):
    """load_stt('mlx', ...) loads Qwen3-ASR via mlx-audio, warms up, resamples non-16kHz, normalizes language, and gates silence."""
    loaded, calls, limits = [], [], []
    answers = iter(["", "Hola", "Hey.", "Resampled"])

    class FakeModel:
        def generate(self, audio, language=None):
            calls.append((len(audio), language))
            return type("Out", (), {"text": next(answers)})()

    core = type(sys)("mlx.core")
    core.set_cache_limit = limits.append
    stt_utils = type(sys)("mlx_audio.stt.utils")
    stt_utils.load_model = lambda name: loaded.append(name) or FakeModel()
    for m in ("mlx", "mlx_audio", "mlx_audio.stt"):
        monkeypatch.setitem(sys.modules, m, type(sys)(m))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", stt_utils)

    transcribe = speech.load_stt("mlx")
    assert loaded == ["mlx-community/Qwen3-ASR-0.6B-8bit"] and limits == [2 * 1024**3]
    assert calls == [(8000, None)]  # startup warmup

    # Silence returns "" without calling model.generate
    assert transcribe(_wav([0] * 16000)) == ""
    assert len(calls) == 1

    # Explicit ISO language code normalized to canonical Qwen3-ASR name
    assert transcribe(_wav([16384] * 1600), "es") == "Hola"
    assert calls[-1] == (1600, "Spanish")

    # Non-silent empty result retries once with 0.25 s zero padding each side
    answers = iter(["", "Hey."])
    assert transcribe(_wav([16384] * 1600), "auto") == "Hey."
    assert calls[-2:] == [(1600, None), (1600 + 2 * 4000, None)]

    # 24 kHz WAV is resampled to 16 kHz before calling MLX model
    answers = iter(["Resampled"])
    assert transcribe(_wav([16384] * 2400, rate=24000), "zh-HK") == "Resampled"
    assert calls[-1][0] == 1600 and calls[-1][1] == "Cantonese"

    # 1.7b alias resolves to 1.7B MLX repo
    answers = iter([""])
    speech.load_stt("mlx", "1.7b")
    assert loaded[-1] == "mlx-community/Qwen3-ASR-1.7B-8bit"


def test_qwen3_asr_cuda_loader_dispatch_and_language(monkeypatch):
    """load_stt('cuda', ...) loads Qwen3-ASR via qwen_asr.Qwen3ASRModel on cuda:0 in bfloat16."""
    loaded, calls = [], []
    answers = iter(["Bonjour", "", "Hey."])

    class FakeModel:
        def transcribe(self, audio_pair, language=None):
            audio, rate = audio_pair
            calls.append((len(audio), rate, language))
            return [type("R", (), {"text": next(answers)})()]

    class FakeQwen3ASRModel:
        @classmethod
        def from_pretrained(cls, model_id, **kw):
            loaded.append((model_id, kw))
            return FakeModel()

    fake_torch = type(sys)("torch")
    fake_torch.bfloat16 = "bf16"
    fake_qwen = type(sys)("qwen_asr")
    fake_qwen.Qwen3ASRModel = FakeQwen3ASRModel
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_qwen)

    transcribe = speech.load_stt("cuda")
    assert loaded == [("Qwen/Qwen3-ASR-0.6B", {"dtype": "bf16", "device_map": "cuda:0"})]

    assert transcribe(_wav([0] * 16000)) == ""
    assert calls == []

    assert transcribe(_wav([16384] * 1600, rate=24000), "fr-FR") == "Bonjour"
    assert calls[-1] == (1600, 24000, "French")

    # Short non-silent empty reply retries once padded
    assert transcribe(_wav([16384] * 1600, rate=16000), "auto") == "Hey."
    assert calls[-2:] == [(1600, 16000, None), (1600 + 2 * 4000, 16000, None)]

    speech.load_stt("cuda", "1.7b")
    assert loaded[-1][0] == "Qwen/Qwen3-ASR-1.7B"


@pytest.mark.parametrize("engine, name, backend, want", [
    ("mlx", "", None, ("qwen3-asr", "mlx-community/Qwen3-ASR-0.6B-8bit")),
    ("mlx", "0.6b", None, ("qwen3-asr", "mlx-community/Qwen3-ASR-0.6B-8bit")),
    ("mlx", "1.7b", None, ("qwen3-asr", "mlx-community/Qwen3-ASR-1.7B-8bit")),
    ("mlx", "mlx-community/Qwen3-ASR-0.6B-4bit", None, ("qwen3-asr", "mlx-community/Qwen3-ASR-0.6B-4bit")),
    ("cuda", "", None, ("qwen3-asr", "Qwen/Qwen3-ASR-0.6B")),
    ("cuda", "qwen3-asr-1.7b", None, ("qwen3-asr", "Qwen/Qwen3-ASR-1.7B")),
    ("mlx", "parakeet", None, ("parakeet", "nemo-parakeet-tdt-0.6b-v3")),
    ("cuda", "", "parakeet", ("parakeet", "nemo-parakeet-tdt-0.6b-v3")),
    ("cpu", "parakeet", None, ("parakeet", "nemo-parakeet-tdt-0.6b-v3")),
    ("cpu", "nemo-parakeet-tdt-0.6b-v3", None, ("parakeet", "nemo-parakeet-tdt-0.6b-v3")),
])
def test_resolve_stt(engine, name, backend, want):
    assert speech.resolve_stt(engine, name, backend) == want


def test_resolve_stt_rejects_qwen_on_cpu():
    with pytest.raises(ValueError, match="Parakeet CPU fallback"):
        speech.resolve_stt("cpu", "")


@pytest.mark.parametrize("raw, want", [
    (None, None), ("", None), ("auto", None), ("AUTO", None), ("multi", None),
    ("en", "English"), ("en-US", "English"), ("es", "Spanish"), ("es_MX", "Spanish"),
    ("fr", "French"), ("de", "German"), ("zh", "Chinese"), ("zh-CN", "Chinese"),
    ("zh-HK", "Cantonese"), ("zh-yue", "Cantonese"), ("yue", "Cantonese"),
    ("ja", "Japanese"), ("ar", "Arabic"), ("tr", "Turkish"), ("ru", "Russian"),
    ("spanish", "Spanish"), ("Japanese", "Japanese"),
])
def test_normalize_language(raw, want):
    assert speech.normalize_language(raw) == want


def test_stt_and_tts_workers_are_independent_and_bad_stt_returns_400():
    """Separate STT_WORKER & TTS_WORKER prevent in-flight TTS from blocking STT; missing file / bad WAV returns 400."""
    import threading
    tts_entered, release_tts = threading.Event(), threading.Event()
    stt_threads, tts_threads = [], []

    def transcribe(wav, language=None):
        stt_threads.append(threading.get_ident())
        if wav == b"bad":
            raise ValueError("send 16-bit WAV")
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

                form = aiohttp.FormData()
                form.add_field("file", b"RIFF", filename="clip.wav", content_type="audio/wav")
                async with s.post(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=form) as r:
                    stt_status, stt_body = r.status, await r.json()

                async with s.post(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data={}) as r:
                    missing_status = r.status

                bad_form = aiohttp.FormData()
                bad_form.add_field("file", b"bad", filename="bad.wav", content_type="audio/wav")
                async with s.post(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=bad_form) as r:
                    bad_status = r.status

                release_tts.set()
                tts1 = await tts_task
                tts2 = await post_tts("second")
                return stt_status, stt_body, missing_status, bad_status, tts1, tts2
        finally:
            release_tts.set()
            await runner.cleanup()

    stt_status, stt_body, missing_status, bad_status, tts1, tts2 = asyncio.run(run())
    assert stt_status == 200 and stt_body == {"text": "heard while speaking"}
    assert missing_status == 400 and bad_status == 400
    assert tts1[0] == 200 and tts2[0] == 200
    assert len(tts_threads) == 2 and len(set(tts_threads)) == 1
    assert stt_threads[0] != tts_threads[0]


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
    (tmp_path / "caller.wav").write_bytes(b"RIFF"), (tmp_path / "caller.txt").write_text("my words\n")
    assert list(speak("Hi.", "caller")) and calls[-1]["ref_audio"] == str(tmp_path / "caller.wav") and calls[-1]["ref_text"] == "my words"
    assert list(speak("Hi.", "", "a deep old man")) and calls[-1]["instruct"] == "a deep old man" and calls[-1]["cfg_scale"] == 4.0
    assert "ref_audio" not in calls[-1] and loaded == [speech.BREEZE["mlx"]]  # one model, loaded once
    for bad in ("aiden", "../caller"):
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


def test_real_decode_wav_and_malformed_uploads_return_400():
    """Real _decode_wav rejects non-WAV, truncated headers/frames, 8-bit WAV, zero rate, and string file fields with HTTP 400."""
    import struct
    # Build a valid stereo 16-bit WAV, then truncate its data chunk to 3 bytes (not divisible by 2 * 2 = 4)
    good_stereo = _wav([1000, -1000, 2000, -2000], rate=16000, channels=2)
    truncated_frames = good_stereo[:-5]
    # Build a WAV declaring 16 whole frames, then truncate whole frames off the tail (still divisible by sample width!)
    truncated_whole_frames = _wav([1000] * 16, rate=16000, channels=1)[:-8]
    # Build a zero-frame WAV (missing audio data)
    zero_frames_wav = _wav([], rate=16000, channels=1)
    # Build a WAV with a malformed extra RIFF subchunk before `data` (triggers wave/chunk RuntimeError or EOFError)
    malformed_extra_chunk = b"RIFF\x24\x00\x00\x00WAVEJUNK\x00\x00\x00\x80" + b"\x00" * 16
    # Build a valid WAV header with sample rate patched to 0
    good_mono = bytearray(_wav([1000] * 10, rate=16000, channels=1))
    struct.pack_into("<I", good_mono, 24, 0)  # SampleRate at byte offset 24
    zero_rate_wav = bytes(good_mono)
    eight_bit_wav = _wav(b"\x80" * 16, rate=16000, channels=1, width=1)

    def real_decoder_transcribe(wav_bytes, language=None):
        audio, rate = speech._decode_wav(wav_bytes)
        return f"decoded:{len(audio)}@{rate}"

    async def run():
        runner = web.AppRunner(speech.app(real_decoder_transcribe, None))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}/v1/audio/transcriptions"
        statuses = {}
        try:
            async with aiohttp.ClientSession() as s:
                for label, payload in (
                    ("non_wav", b"not a wav at all"),
                    ("empty", b""),
                    ("truncated_header", b"RIFF\x24\x00\x00\x00WAVEfmt "),
                    ("truncated_frames", truncated_frames),
                    ("truncated_whole_frames", truncated_whole_frames),
                    ("zero_frames", zero_frames_wav),
                    ("malformed_extra_chunk", malformed_extra_chunk),
                    ("eight_bit", eight_bit_wav),
                    ("zero_rate", zero_rate_wav),
                ):
                    form = aiohttp.FormData()
                    form.add_field("file", payload, filename="bad.wav", content_type="audio/wav")
                    async with s.post(url, data=form) as r:
                        statuses[label] = r.status
                # Plain string `file` field (no .file attribute) -> 400, not 500 AttributeError
                async with s.post(url, data={"file": "plain-string-not-file"}) as r:
                    statuses["string_file"] = r.status
                async with s.post(url, data={}) as r:
                    statuses["missing_file"] = r.status
                # Valid 16-bit WAV still returns 200
                ok_form = aiohttp.FormData()
                ok_form.add_field("file", _wav([1000] * 16, rate=16000), filename="ok.wav", content_type="audio/wav")
                async with s.post(url, data=ok_form) as r:
                    statuses["valid"] = (r.status, await r.json())
        finally:
            await runner.cleanup()
        return statuses

    statuses = asyncio.run(run())
    for k in ("non_wav", "empty", "truncated_header", "truncated_frames", "truncated_whole_frames",
              "zero_frames", "malformed_extra_chunk", "eight_bit", "zero_rate", "string_file", "missing_file"):
        assert statuses[k] == 400, f"{k} returned {statuses[k]}"
    assert statuses["valid"] == (200, {"text": "decoded:16@16000"})


def test_load_tts_rejects_breeze_weights_with_preset_voice():
    with pytest.raises(ValueError, match="Breeze TTS 2"):
        speech.load_tts("mlx", "mlx-community/Breeze-TTS-2-mlx-8bit", "aiden")


def test_locked_iter_releases_stream_lock_even_when_close_raises():
    import threading
    lock, stream_lock = threading.Lock(), threading.Lock()

    class BadCloseIter:
        def __iter__(self):
            return self
        def __next__(self):
            return 1
        def close(self):
            raise RuntimeError("cleanup boom")

    gen = speech._locked_iter(lambda: BadCloseIter(), lock, stream_lock)
    assert next(gen) == 1
    assert stream_lock.locked()
    with pytest.raises(RuntimeError, match="cleanup boom"):
        gen.close()
    assert not stream_lock.locked() and not lock.locked()


def test_cli_stt_backend_alone_enables_stt():
    """Passing --stt-backend parakeet without --stt implies --stt='' so /v1/audio/transcriptions is registered."""
    a = speech.parse_args(["--engine", "cpu", "--stt-backend", "parakeet"])
    assert a.stt == "" and a.stt_backend == "parakeet"
    assert speech.resolve_stt(a.engine, a.stt, a.stt_backend) == ("parakeet", speech.PARAKEET)
    a_tts_only = speech.parse_args(["--engine", "mlx", "--tts"])
    assert a_tts_only.stt is None and a_tts_only.tts == ""


def test_bind_transcribe_signatures():
    """_bind_transcribe handles positional, keyword-only language, *args, **kwargs, and 1-arg fakes without mishandling kw-only."""
    assert speech._bind_transcribe(lambda w: ("1arg", w))(b"x", "es") == ("1arg", b"x")
    assert speech._bind_transcribe(lambda w, language=None: ("pos_or_kw", w, language))(b"x", "es") == ("pos_or_kw", b"x", "es")
    assert speech._bind_transcribe(lambda w, *, language=None: ("kwonly", w, language))(b"x", "es") == ("kwonly", b"x", "es")
    assert speech._bind_transcribe(lambda w, lang: ("pos2", w, lang))(b"x", "es") == ("pos2", b"x", "es")
    assert speech._bind_transcribe(lambda *a: ("varpos", a))(b"x", "es") == ("varpos", (b"x", "es"))
    assert speech._bind_transcribe(lambda w, **kw: ("varkw", w, kw))(b"x", "es") == ("varkw", b"x", {"language": "es"})
    assert speech._bind_transcribe(lambda w, *, other=1: ("kwother", w, other))(b"x", "es") == ("kwother", b"x", 1)


def test_mlx_tts_streams_do_not_interleave_while_stt_runs_between_chunks(monkeypatch):
    """TTS_STREAM_LOCK serializes full MLX TTS streams (no chunk interleaving) while MLX_LOCK still lets STT run between chunks."""
    import threading
    events, events_lock = [], threading.Lock()
    a0_yielded, release_a = threading.Event(), threading.Event()

    def record(ev):
        with events_lock:
            events.append(ev)

    class FakeTTSModel:
        def generate(self, text, **kw):
            for i in range(3):
                record(f"{text}:{i}")
                yield type("R", (), {"audio": [0.25]})()

    class FakeSTTModel:
        def generate(self, audio, language=None):
            if np.any(audio):
                record("STT")
                return type("Out", (), {"text": "mid-stream"})
            return type("Out", (), {"text": ""})

    import numpy as np
    core = type(sys)("mlx.core")
    core.set_cache_limit = lambda n: None
    tts_utils = type(sys)("mlx_audio.tts.utils")
    tts_utils.load_model = lambda name: FakeTTSModel()
    stt_utils = type(sys)("mlx_audio.stt.utils")
    stt_utils.load_model = lambda name: FakeSTTModel()
    for m in ("mlx", "mlx_audio", "mlx_audio.tts", "mlx_audio.stt"):
        monkeypatch.setitem(sys.modules, m, type(sys)(m))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", tts_utils)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", stt_utils)

    speak = speech.load_tts("mlx", "", "aiden")
    transcribe = speech.load_stt("mlx")

    # 1) Direct multi-threaded test: Stream B cannot interleave Stream A, while STT slips between A:0 and A:1
    wav = _wav([16384] * 1600, rate=16000)

    def run_a():
        it = speak("A", "aiden")
        next(it)  # A:0
        a0_yielded.set()
        assert release_a.wait(timeout=5.0)
        list(it)  # A:1, A:2

    def run_b():
        assert a0_yielded.wait(timeout=5.0)
        list(speak("B", "aiden"))

    t_a = threading.Thread(target=run_a)
    t_b = threading.Thread(target=run_b)
    t_a.start()
    t_b.start()
    assert a0_yielded.wait(timeout=5.0)
    # Give Thread B a moment to hit TTS_STREAM_LOCK; STT must STILL complete immediately!
    import time
    time.sleep(0.05)
    assert transcribe(wav) == "mid-stream"
    release_a.set()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)
    assert not t_a.is_alive() and not t_b.is_alive()
    assert events == ["A:0", "STT", "A:1", "A:2", "B:0", "B:1", "B:2"]

    # 2) Early close (disconnect) releases TTS_STREAM_LOCK immediately so the next stream runs cleanly
    gen = speak("C", "aiden")
    next(gen)
    gen.close()
    assert not speech.TTS_STREAM_LOCK.locked()
    assert len(list(speak("D", "aiden"))) == 3

    # 3) Concurrent HTTP /v1/audio/speech + /v1/audio/transcriptions: no deadlock, no TTS interleaving
    events.clear()

    async def run_http():
        runner = web.AppRunner(speech.app(transcribe, speak))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as s:
                async def post_tts(label):
                    async with s.post(f"http://127.0.0.1:{port}/v1/audio/speech", json={"input": label, "voice": "aiden"}) as r:
                        return r.status, await r.read()

                async def post_stt():
                    form = aiohttp.FormData()
                    form.add_field("file", wav, filename="c.wav", content_type="audio/wav")
                    async with s.post(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=form) as r:
                        return r.status, await r.json()

                r1, r2, rs = await asyncio.gather(post_tts("X"), post_tts("Y"), post_stt())
                return r1, r2, rs
        finally:
            await runner.cleanup()

    r1, r2, rs = asyncio.run(run_http())
    assert r1[0] == 200 and r2[0] == 200 and rs == (200, {"text": "mid-stream"})
    tts_events = [e for e in events if e != "STT"]
    assert tts_events in (
        ["X:0", "X:1", "X:2", "Y:0", "Y:1", "Y:2"],
        ["Y:0", "Y:1", "Y:2", "X:0", "X:1", "X:2"],
    ), events


def test_drama3_mlx_loader_resamples_44100_to_24000_skips_empty_and_rejects_instructions(monkeypatch):
    """load_drama3('mlx', ...) loads via mlx-audio, passes first_chunk_frames=4, resamples 44.1 kHz -> 24 kHz,
    skips empty final chunks, and rejects voice-design instructions."""
    import numpy as np
    loaded, calls, limits = [], [], []

    class FakeDrama3Model:
        sample_rate = 44100

        def generate(self, **kw):
            calls.append(kw)
            # Yield one 0.1 s chunk at 44100 Hz (4410 samples) and one empty final chunk (like mlx_audio fish_drama3)
            tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(4410, dtype=np.float32) / 44100)).astype(np.float32)
            yield type("R", (), {"audio": tone, "sample_rate": 44100})()
            yield type("R", (), {"audio": np.zeros((0,), dtype=np.float32), "sample_rate": 44100})()

    core = type(sys)("mlx.core")
    core.set_cache_limit = limits.append
    tts_utils = type(sys)("mlx_audio.tts.utils")
    tts_utils.load_model = lambda name: loaded.append(name) or FakeDrama3Model()
    for m in ("mlx", "mlx_audio", "mlx_audio.tts"):
        monkeypatch.setitem(sys.modules, m, type(sys)(m))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", tts_utils)

    speak = speech.load_tts("mlx", "drama3", "mika")
    assert loaded == ["mlx-community/fish-audio-drama-3-4bit"]
    assert limits == [2 * 1024**3]
    assert len(calls) == 1 and calls[0]["text"] == "Okay." and calls[0]["stream"] is True and calls[0]["first_chunk_frames"] == 4

    chunks = list(speak("Hi [laughs]!", "mika"))
    assert len(chunks) >= 1  # empty final chunk skipped
    pcm_samples = np.frombuffer(b"".join(chunks), dtype=np.int16)
    # 4410 samples @ 44100 Hz (0.1 s) -> 2400 samples @ 24000 Hz
    assert abs(len(pcm_samples) - 2400) <= 2
    assert calls[-1]["ref_audio"] == os.path.join(speech.VOICES, "mika.wav")
    assert calls[-1]["ref_text"] == open(os.path.join(speech.VOICES, "mika.txt")).read().strip()

    with pytest.raises(ValueError, match="does not support voice design"):
        next(speak("Hi.", "mika", "a warm narrator"))

    with pytest.raises(ValueError, match="clip voice"):
        speech.load_tts("mlx", "drama3", "aiden")
    with pytest.raises(ValueError, match="NVIDIA build"):
        speech.resolve_drama3("mlx", "fishaudio/drama-3-int4")
    with pytest.raises(ValueError, match="MLX build"):
        speech.resolve_drama3("cuda", "mlx-community/fish-audio-drama-3-4bit")


def test_stream_resampler_matches_offline_with_zero_boundary_clicks_and_zero_drift():
    """Stateful _StreamResampler across arbitrary uneven chunk sizes matches offline polyphase filtering with zero clicks."""
    import numpy as np
    t = np.arange(44100, dtype=np.float32) / 44100.0  # 1.0 s @ 44.1 kHz
    sig = (0.7 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    # Feed uneven odd chunk sizes (4096, 137, 2003, 500, ...)
    rs = speech._StreamResampler(44100, 24000)
    sizes = [4096, 137, 2003, 500, 3111, 77, 8192, 999, 15000]
    pieces, pos = [], 0
    for sz in sizes:
        pieces.append(rs.push(sig[pos : pos + sz]))
        pos += sz
    pieces.append(rs.push(sig[pos:]))
    pieces.append(rs.flush())
    streamed = np.concatenate(pieces)
    assert len(streamed) == 24000  # exact zero sample-count drift
    # Compare against single-shot reference with identical filter
    ref_rs = speech._StreamResampler(44100, 24000)
    offline = np.concatenate([ref_rs.push(sig), ref_rs.flush()])
    assert len(offline) == 24000
    if speech._get_scipy_fir() is not None:
        assert float(np.max(np.abs(streamed - offline))) < 1e-5
        # Verify smooth 440 Hz sinusoid in interior (no clicks/steps at chunk boundaries)
        diff2 = np.diff(streamed[200:-200], n=2)
        expected_max = 0.7 * (2 * np.pi * 440.0 / 24000.0) ** 2
        assert float(np.max(np.abs(diff2))) < expected_max * 1.15


def test_drama3_cuda_proxy_streams_and_resamples_odd_chunks():
    """load_drama3('cuda', ...) proxies /v1/audio/speech to sglang-omni, sends model field, handles odd-byte
    streaming boundaries, resamples 44.1 kHz -> 24 kHz 16-bit mono PCM, and rejects voice-design instructions."""
    import numpy as np
    seen_payloads = []
    # 0.2 s sine wave at 44100 Hz -> 8820 int16 samples (17640 bytes)
    t = np.arange(8820, dtype=np.float32) / 44100.0
    raw_pcm = (np.sin(2 * np.pi * 440.0 * t) * 16000).astype(np.int16).tobytes()

    async def fake_sgl_omni(request):
        seen_payloads.append(await request.json())
        resp = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await resp.prepare(request)
        # Send odd-sized pieces to test carry-byte alignment
        await resp.write(raw_pcm[:4097])
        await resp.write(raw_pcm[4097:10001])
        await resp.write(raw_pcm[10001:])
        await resp.write_eof()
        return resp

    async def run():
        mock_app = web.Application()
        mock_app.router.add_post("/v1/audio/speech", fake_sgl_omni)
        runner = web.AppRunner(mock_app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            loop = asyncio.get_running_loop()
            speak = await loop.run_in_executor(None, speech.load_tts, "cuda", "drama3", "mika", f"http://127.0.0.1:{port}")
            chunks = await loop.run_in_executor(None, lambda: list(speak("Hello [laughs]!", "mika")))
            return speak, chunks
        finally:
            await runner.cleanup()

    speak, chunks = asyncio.run(run())
    assert len(seen_payloads) == 2  # warmup + actual line
    req = seen_payloads[-1]
    assert req["model"] == speech.DRAMA3["cuda"]
    assert req["input"] == "Hello [laughs]!"
    assert req["response_format"] == "pcm" and req["stream"] is True
    assert len(req["references"]) == 1 and req["references"][0]["audio_path"].endswith("mika.wav")
    assert req["references"][0]["text"] == open(os.path.join(speech.VOICES, "mika.txt")).read().strip()

    all_pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)
    # 0.2 s @ 24000 Hz = exact 4800 samples
    assert len(all_pcm) == 4800
    assert int(np.max(np.abs(all_pcm))) > 10000

    with pytest.raises(ValueError, match="does not support voice design"):
        next(speak("Hi.", "mika", "a calm voice"))


def test_drama3_cuda_proxy_preserves_retryable_status_and_bad_txt_returns_400(monkeypatch, tmp_path):
    """Upstream 408/409/429 are preserved for LiveKit retry; missing/empty/non-UTF-8 .txt returns HTTP 400 (not 500)."""
    (tmp_path / "mika.wav").write_bytes(b"RIFF")
    (tmp_path / "mika.txt").write_text("hello world\n", encoding="utf-8")
    (tmp_path / "notxt.wav").write_bytes(b"RIFF")
    (tmp_path / "emptytxt.wav").write_bytes(b"RIFF")
    (tmp_path / "emptytxt.txt").write_text("   \n", encoding="utf-8")
    (tmp_path / "badutf8.wav").write_bytes(b"RIFF")
    (tmp_path / "badutf8.txt").write_bytes(b"\xff\xfe\xfd")
    monkeypatch.setattr(speech, "VOICES", str(tmp_path))

    mode = ["ok"]

    async def fake_sgl_omni(request):
        if mode[0] == "409":
            return web.Response(status=409, text="busy")
        if mode[0] == "429":
            return web.Response(status=429, text="rate limited")
        if mode[0] == "408":
            return web.Response(status=408, text="timeout")
        if mode[0] == "sse":
            return web.Response(status=200, text="data: nope", content_type="text/event-stream")
        return web.Response(status=200, body=b"\0\0" * 1000, content_type="audio/pcm")

    async def run():
        up_app = web.Application()
        up_app.router.add_post("/v1/audio/speech", fake_sgl_omni)
        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        up_port = up_site._server.sockets[0].getsockname()[1]

        loop = asyncio.get_running_loop()
        speak = await loop.run_in_executor(None, speech.load_drama3, "cuda", "drama3", f"http://127.0.0.1:{up_port}")
        sp_runner = web.AppRunner(speech.app(None, speak))
        await sp_runner.setup()
        sp_site = web.TCPSite(sp_runner, "127.0.0.1", 0)
        await sp_site.start()
        sp_port = sp_site._server.sockets[0].getsockname()[1]
        out = {}
        try:
            async with aiohttp.ClientSession() as s:
                for v in ("notxt", "emptytxt", "badutf8"):
                    async with s.post(f"http://127.0.0.1:{sp_port}/v1/audio/speech", json={"input": "hi", "voice": v}) as r:
                        out[v] = r.status
                for m in ("409", "429", "408", "sse"):
                    mode[0] = m
                    async with s.post(f"http://127.0.0.1:{sp_port}/v1/audio/speech", json={"input": "hi", "voice": "mika"}) as r:
                        out[m] = r.status
        finally:
            await sp_runner.cleanup()
            await up_runner.cleanup()
        return out

    res = asyncio.run(run())
    assert res == {"notxt": 400, "emptytxt": 400, "badutf8": 400, "409": 409, "429": 429, "408": 408, "sse": 502}
