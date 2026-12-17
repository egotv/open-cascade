"""Local speech to text and voice on one port, for STT_PROVIDER=local and TTS_PROVIDER=local (./up.sh starts it).
  POST /v1/audio/transcriptions  OpenAI-style: multipart `file` (WAV) and optional `language` -> {"text": ...}.
                                 Default: Qwen3-ASR 0.6B (Apache-2.0, 52+ languages & dialects with auto language
                                 detection; 1.7B via `--stt 1.7b` or an explicit model id). mlx-audio on Apple Silicon
                                 (`mlx-community/Qwen3-ASR-0.6B-8bit`), qwen-asr on NVIDIA (`Qwen/Qwen3-ASR-0.6B`).
                                 Optional CPU-only fallback: Parakeet TDT 0.6B v3 int8 ONNX (`--stt parakeet` or
                                 `--stt-backend parakeet`, onnx-asr).
  POST /v1/audio/speech          OpenAI-style JSON {"input", "voice", "instructions"} -> raw 16-bit mono PCM at 24 kHz,
                                 streamed as made. Started with a voice that has a clip in voices/ (mika, the default):
                                 Breeze TTS 2 is loaded and clones whichever clip each request names (<name>.wav + its
                                 words in <name>.txt), so a clip saved later works with no restart; "instructions" instead
                                 makes a voice from those words (Breeze's voice design, no clip). mlx-audio on an Apple
                                 Silicon Mac, the maker's code (PyTorch) on NVIDIA. Research and non-commercial use only
                                 (the weights' licence). Started with any other voice: Qwen3-TTS CustomVoice, which speaks
                                 its presets (aiden, ryan, ...); mlx-audio or qwen-tts. One model is loaded.
  GET  /health                   200 once the models are loaded.
usage: python speech.py --engine mlx|cuda|cpu [--stt [WEIGHTS]] [--stt-backend qwen3-asr|parakeet]
                        [--tts [WEIGHTS]] [--voice mika] [--port 8301]      (run by speech.sh)
       Only the halves asked for are loaded."""
import argparse, asyncio, inspect, io, math, os, threading, wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web

STT = {"mlx": "mlx-community/Qwen3-ASR-0.6B-8bit", "cuda": "Qwen/Qwen3-ASR-0.6B"}
STT_ALIASES = {
    "mlx": {
        "qwen3-asr": "mlx-community/Qwen3-ASR-0.6B-8bit",
        "qwen3-asr-0.6b": "mlx-community/Qwen3-ASR-0.6B-8bit",
        "0.6b": "mlx-community/Qwen3-ASR-0.6B-8bit",
        "qwen3-asr-1.7b": "mlx-community/Qwen3-ASR-1.7B-8bit",
        "1.7b": "mlx-community/Qwen3-ASR-1.7B-8bit",
    },
    "cuda": {
        "qwen3-asr": "Qwen/Qwen3-ASR-0.6B",
        "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
        "0.6b": "Qwen/Qwen3-ASR-0.6B",
        "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
        "1.7b": "Qwen/Qwen3-ASR-1.7B",
    },
}
PARAKEET = "nemo-parakeet-tdt-0.6b-v3"
STT_RATE = 16000
SILENCE_RMS = 0.002   # ~ -54 dBFS: pure silence and low room noise return "" before calling ASR
SILENCE_PEAK = 0.01   # -40 dBFS peak guard so a short soft utterance inside longer silence is never dropped
# ISO 639 / BCP-47 primary subtags -> Qwen3-ASR canonical language names (both mlx-audio and qwen-asr accept these)
LANGUAGE_CODES = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "fa": "Persian", "fi": "Finnish", "fil": "Filipino", "fr": "French", "hi": "Hindi", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean", "mk": "Macedonian", "ms": "Malay",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sv": "Swedish",
    "th": "Thai", "tl": "Filipino", "tr": "Turkish", "vi": "Vietnamese", "yue": "Cantonese", "zh": "Chinese",
}
LANGUAGE_NAMES = {name.lower(): name for name in LANGUAGE_CODES.values()}
TTS = {"mlx": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", "cuda": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"}
# Breeze TTS 2 (BreezeBlue Research and Non-Commercial License 1.1). Mac: the 4-bit MLX port; its word errors on 8 test
# lines were no worse than bf16's (README, The local speech server)
BREEZE = {"mlx": "mlx-community/Breeze-TTS-2-mlx-4bit", "cuda": "BreezeBlue/Breeze-TTS-2"}
VOICES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")
VOICE = "mika"  # a clip in VOICES, or a CustomVoice speaker: aiden, ryan, serena, ... (TTS_VOICE in .env; speech.py --voice)
RATE = 24000  # Breeze TTS 2 and Qwen3-TTS speak at 24 kHz, the agent's TTS_SAMPLE_RATE default
# Separate single-thread pools keep each model on its own dedicated thread without local TTS stalling CPU Parakeet
# during eager turns or barge-in. When both STT and TTS run on MLX, MLX_LOCK serializes individual Metal calls
# (each STT request and each streamed TTS chunk) so Metal encoders never race and unified memory stays flat, while
# TTS_STREAM_LOCK serializes full MLX TTS stream lifetimes so concurrent TTS streams never interleave decoder state.
STT_WORKER = ThreadPoolExecutor(1, thread_name_prefix="stt")
TTS_WORKER = ThreadPoolExecutor(1, thread_name_prefix="tts")
MLX_LOCK = threading.Lock()
TTS_STREAM_LOCK = threading.Lock()


def pcm(audio):
    """float audio in [-1, 1] -> 16-bit PCM bytes"""
    return (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype(np.int16).tobytes()


def normalize_language(language):
    """Map an OpenAI / BCP-47 language hint or name to Qwen3-ASR's canonical name, or None for auto-detection."""
    if language is None:
        return None
    raw = str(language).strip()
    if not raw or raw.lower() in ("auto", "multi"):
        return None
    key = raw.lower().replace("_", "-")
    if key in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[key]
    subtags = key.split("-", 2)
    if subtags[:2] in (["zh", "yue"], ["zh", "hk"]):
        return "Cantonese"
    return LANGUAGE_CODES.get(subtags[0], raw)


def resolve_stt(engine, name="", backend=None):
    """(engine, model override, optional backend) -> ('qwen3-asr' | 'parakeet', model_id)."""
    raw = (name or "").strip()
    low = raw.lower()
    if backend not in (None, "qwen3-asr", "parakeet"):
        raise ValueError(f"Unknown STT backend {backend!r}: use qwen3-asr or parakeet")
    use_parakeet = backend == "parakeet" or low in ("parakeet", PARAKEET) or low.startswith("nemo-parakeet")
    if use_parakeet:
        return "parakeet", PARAKEET if low in ("", "parakeet") else raw
    if engine not in STT:
        raise ValueError(f"--engine {engine!r} supports Parakeet CPU fallback only: pass --stt parakeet")
    model_id = STT_ALIASES[engine].get(low, raw) if raw else STT[engine]
    return "qwen3-asr", model_id


def _decode_wav(wav_bytes):
    """16-bit PCM WAV bytes -> (mono float32 audio in [-1, 1], sample_rate)."""
    try:
        with wave.open(io.BytesIO(wav_bytes)) as w:
            rate, channels, width, nframes = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            frames = w.readframes(nframes)
    except (wave.Error, EOFError, ValueError, OSError, TypeError, RuntimeError):
        raise ValueError("send 16-bit WAV") from None
    expected_bytes = nframes * channels * width
    if width != 2 or rate <= 0 or channels < 1 or nframes <= 0 or len(frames) != expected_bytes:
        raise ValueError("send 16-bit WAV")
    audio = np.frombuffer(frames, np.int16).reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
    return audio, rate


def _is_silent(audio):
    """True when audio is empty or below the silence/room-noise RMS and peak floor."""
    if not len(audio):
        return True
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float32))))
    peak = float(np.max(np.abs(audio)))
    return rms < SILENCE_RMS and peak < SILENCE_PEAK


_RESAMPLE_POLY = None


def _get_resample_poly():
    global _RESAMPLE_POLY
    if _RESAMPLE_POLY is None:
        try:
            from scipy.signal import resample_poly
            _RESAMPLE_POLY = resample_poly
        except ImportError:
            _RESAMPLE_POLY = False
    return _RESAMPLE_POLY or None


def _resample(audio, src_rate, dst_rate=STT_RATE):
    """Resample 1D float32 audio to dst_rate (polyphase via scipy when installed, linear fallback otherwise)."""
    if src_rate == dst_rate or not len(audio):
        return audio
    fn = _get_resample_poly()
    if fn is not None:
        g = math.gcd(src_rate, dst_rate)
        return fn(audio, dst_rate // g, src_rate // g).astype(np.float32)
    n_out = max(1, int(round(len(audio) * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _locked_iter(gen, lock, stream_lock=None):
    """Yield items from a generator (or zero-arg factory), holding lock only across each step so MLX STT can slip
    between TTS chunks. When stream_lock is given, hold it for the whole stream lifetime so concurrent TTS streams
    never interleave stateful decoder state."""
    if stream_lock is not None:
        stream_lock.acquire()
    it = None
    try:
        try:
            with lock:
                it = iter(gen() if callable(gen) else gen)
            while True:
                with lock:
                    item = next(it, None)
                if item is None:
                    return
                yield item
        finally:
            if it is not None and hasattr(it, "close"):
                with lock:
                    it.close()
    finally:
        if stream_lock is not None:
            stream_lock.release()


def _load_parakeet(model_id):
    import onnx_asr, onnxruntime
    # onnxruntime starts one thread per core of the host, also in a container held to a few CPUs (cgroup quota), where
    # they fight over the quota: on a 96-core RunPod host with 7.65 CPUs, 1.8 s per 3 s line; with 8 threads, 0.3 s
    opts = onnxruntime.SessionOptions()
    try:  # cgroup v2, else v1
        try:
            quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        except OSError:
            quota, period = (open(f"/sys/fs/cgroup/cpu/cpu.cfs_{k}_us").read() for k in ("quota", "period"))
        if int(quota) > 0:  # v1 says -1 for no limit
            opts.intra_op_num_threads = max(1, round(int(quota) / int(period)))
    except (OSError, ValueError):  # no limit (v2 "max"), or not Linux: onnxruntime's default
        pass
    asr = onnx_asr.load_model(model_id, quantization="int8", providers=["CPUExecutionProvider"], sess_options=opts)

    def transcribe(wav_bytes, language=None):
        audio, rate = _decode_wav(wav_bytes)
        if _is_silent(audio):
            return ""
        # Parakeet returns nothing for some cuts of one short word ("Hey." in 1.4 s: 7 of 19 cuts empty, 10 Dec); the
        # same cut with 0.25 s of silence on each side: 0 of 19. So an empty result is asked again once, padded.
        pad = np.zeros(rate // 4, np.float32)
        return (asr.recognize(audio, sample_rate=rate)
                or asr.recognize(np.concatenate([pad, audio, pad]), sample_rate=rate) or "").strip()
    return transcribe


def load_stt(engine="mlx", name="", backend=None):
    """-> transcribe(wav_bytes, language=None): Qwen3-ASR (0.6B default, 1.7B optional; Apache-2.0, 52+ languages)
    on MLX or CUDA, or Parakeet TDT 0.6B v3 int8 ONNX on CPU when opted in via name='parakeet' / backend='parakeet'."""
    kind, model_id = resolve_stt(engine, name, backend)
    if kind == "parakeet":
        return _load_parakeet(model_id)
    if engine == "mlx":
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model
        mx.set_cache_limit(2 * 1024**3)
        _get_resample_poly()  # load scipy.signal once at startup, never on the first 24/48 kHz turn
        model = load_model(model_id)
        # Warm up Metal shaders once on load so the first caller turn is ~100 ms instead of compiling on the call.
        with MLX_LOCK:
            model.generate(np.zeros(STT_RATE // 2, np.float32), language=None)

        def transcribe(wav_bytes, language=None):
            audio, rate = _decode_wav(wav_bytes)
            if _is_silent(audio):
                return ""
            audio = _resample(audio, rate, STT_RATE)
            lang = normalize_language(language)
            with MLX_LOCK:
                res = model.generate(audio, language=lang)
                text = (getattr(res, "text", res) or "").strip()
                if not text:
                    pad = np.zeros(STT_RATE // 4, np.float32)
                    res = model.generate(np.concatenate([pad, audio, pad]), language=lang)
                    text = (getattr(res, "text", res) or "").strip()
            return text
        return transcribe

    import torch
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0")

    def transcribe(wav_bytes, language=None):
        audio, rate = _decode_wav(wav_bytes)
        if _is_silent(audio):
            return ""
        lang = normalize_language(language)
        out = model.transcribe((audio, rate), language=lang)
        text = (out[0].text if out else "").strip()
        if not text:
            pad = np.zeros(rate // 4, np.float32)
            out = model.transcribe((np.concatenate([pad, audio, pad]), rate), language=lang)
            text = (out[0].text if out else "").strip()
        return text
    return transcribe


def clip_of(voice):
    """voice name -> the path of its clip in VOICES without the extension, or ValueError (the 400) if there is none"""
    clip = os.path.join(VOICES, voice.lower())
    if os.path.basename(voice) != voice or not os.path.exists(clip + ".wav"):
        raise ValueError(f"Voice {voice!r}: no clip {voice.lower()}.wav in {VOICES}")
    return clip


def load_breeze(engine, name):
    """Breeze TTS 2 -> speak(text, voice, instructions): clones the voice's clip, read on every request; with
    instructions, a voice made from those words instead (the maker's CFG 4 for voice design)"""
    if engine == "mlx":
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        mx.set_cache_limit(2 * 1024**3)  # MLX keeps freed buffers for reuse; uncapped, one voice process grew past 100 GB
        model = load_model(name)

        def make(text, clip, ref_text, instructions):
            ref = {"instruct": instructions, "cfg_scale": 4.0} if instructions else {"ref_audio": clip + ".wav", "ref_text": ref_text}
            it = _locked_iter(
                lambda: model.generate(text=text, stream=True, streaming_interval=0.32, **ref),
                MLX_LOCK,
                TTS_STREAM_LOCK,
            )
            try:
                for r in it:
                    yield pcm(r.audio)
            finally:
                it.close()
    else:  # the maker's code (github.com/breezeblue-ai/breeze-tts, not on PyPI): speech.sh puts it on PYTHONPATH
        from pathlib import Path
        from huggingface_hub import snapshot_download
        from breeze_infer.runtime import load_runtime, update_generation_config_for_breeze
        from breeze_infer.templates import get_template, prepare_inputs, select_template_name
        from dataclasses import replace
        from models import fast_streaming
        from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
        from models.warmup_profile import load_warmup_profile
        folder = Path(name if os.path.isdir(name) else snapshot_download(name))
        tokenizer, model, codec = load_runtime(folder, device="cuda:0", attn_implementation="eager")
        update_generation_config_for_breeze(model)
        # as the maker's streaming API (breeze_infer/api.py) runs it: its limits and repetition penalty, plus two of its fast
        # stages (CUDA graphs for the backbone decode step and the depth decoder), warmed up from its own profile. Measured
        # on an A40: eager makes audio 2.3x slower than it plays (first audio 0.45 s); these two: real-time factor 0.6-0.8,
        # first audio 0.15-0.19 s, peak 8.25 GiB, 33 s more to start. All fast stages (--fast-all): 0.54, but 26.9 GiB.
        runtime = FastBreezeStreamingRuntime(model, codec, FastStreamingConfig(
            max_new_tokens=1500, max_seq_len=2048, repetition_penalty=1.1, fast_backbone_decode=True, fast_depth_decoder=True),
            tokenizer=tokenizer)
        profile = load_warmup_profile(Path(fast_streaming.__file__).parents[1] / "configs" / "fast.json")
        runtime.warmup_from_profile(replace(profile, codec_chunk_frames=runtime.codec_chunk_frames))
        assert runtime.sample_rate == RATE, runtime.sample_rate

        def make(text, clip, ref_text, instructions):  # the whole sentence goes in, the audio streams out
            request = {"id": "speech", "text": text, "speaker": "S0"}
            request.update({"instruction": instructions} if instructions else {"ref_audio_path": clip + ".wav", "ref_text": ref_text})
            inputs = prepare_inputs(tokenizer, codec, model, [request], get_template(select_template_name(request)),
                                    guidance_scale=4.0 if instructions else 1.0, guidance_scale_ref=None, guidance_scale_ins=None)
            for chunk in runtime.iter_audio_chunks(inputs):
                yield pcm(chunk.audio)

    def speak(text, voice, instructions=""):
        if instructions:
            yield from make(text, None, None, instructions)
            return
        clip = clip_of(voice)
        yield from make(text, clip, open(clip + ".txt").read().strip(), None)
    return speak


def load_tts(engine, name, voice):
    """-> speak(text, voice, instructions): an iterator of PCM chunks. Started with a voice that has a clip in VOICES:
    Breeze TTS 2, for every clip there; else Qwen3-TTS CustomVoice, for its presets"""
    if engine not in TTS:
        raise ValueError(f"--engine {engine!r} does not run local TTS: use mlx or cuda")
    if os.path.basename(voice) != voice:
        raise SystemExit(f"--voice {voice!r}: a name, not a path (a clip goes in {VOICES})")
    if os.path.exists(os.path.join(VOICES, voice.lower()) + ".wav"):
        speak = load_breeze(engine, name or BREEZE[engine])
        for _ in speak("Okay.", voice):  # warm-up: the first sentence is slow, and the first sentence is the hello
            pass
        return speak

    def preset(voice, instructions):
        if instructions:
            raise ValueError("A voice from a description needs Breeze TTS 2: start the server with a clip voice (mika)")
        if os.path.exists(os.path.join(VOICES, voice.lower()) + ".wav"):
            raise ValueError(f"Voice {voice!r} is a clip: start the server with a clip voice (mika) to speak it")
    name = name or TTS[engine]
    if "breeze" in name.lower():
        raise ValueError(f"TTS model {name!r} is Breeze TTS 2: start the server with a clip voice (mika), not preset {voice!r}")
    if engine == "mlx":
        from mlx_audio.tts.utils import load_model
        model = load_model(name)

        def speak(text, voice, instructions=""):
            preset(voice, instructions)
            it = _locked_iter(
                lambda: model.generate(text=text, voice=voice, lang_code="auto", stream=True, streaming_interval=0.32),
                MLX_LOCK,
                TTS_STREAM_LOCK,
            )
            try:
                for r in it:
                    yield pcm(r.audio)
            finally:
                it.close()
        return speak
    import torch
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained(name, device_map="cuda:0", dtype=torch.bfloat16)

    def speak(text, voice, instructions=""):  # qwen-tts makes the whole sentence at once
        preset(voice, instructions)
        wavs, rate = model.generate_custom_voice(text=text, speaker=voice, language="Auto")
        assert rate == RATE, rate
        yield pcm(wavs[0])
    return speak


def _bind_transcribe(transcribe):
    """Resolve transcribe's calling convention once at app startup so positional, keyword-only `language`,
    *args/**kwargs, and 1-arg test fakes all work cleanly without per-request introspection."""
    params = list(inspect.signature(transcribe).parameters.values())
    positional = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    lang_param = next((p for p in params if p.name == "language"), None)
    if lang_param is not None and lang_param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
        return lambda wav_bytes, language: transcribe(wav_bytes, language=language)
    if len(positional) >= 2 or has_var_pos:
        return lambda wav_bytes, language: transcribe(wav_bytes, language)
    if has_var_kw:
        return lambda wav_bytes, language: transcribe(wav_bytes, language=language)
    return lambda wav_bytes, language: transcribe(wav_bytes)


def app(transcribe, speak):
    run = asyncio.get_running_loop().run_in_executor
    call_transcribe = _bind_transcribe(transcribe) if transcribe else None
    tts_lock = asyncio.Lock()

    async def transcriptions(request):
        form = await request.post()
        file_field = form.get("file")
        file_obj = getattr(file_field, "file", None)
        if file_obj is None or not callable(getattr(file_obj, "read", None)):
            return web.Response(status=400, text="missing file field")
        lang_field = form.get("language")
        language = lang_field if isinstance(lang_field, str) else None
        try:
            text = await run(STT_WORKER, call_transcribe, file_obj.read(), language)
        except ValueError as e:
            return web.Response(status=400, text=str(e))
        return web.json_response({"text": text})

    async def speech(request):
        body = await request.json()
        voice, instructions = body.get("voice"), body.get("instructions")
        if not all(v is None or isinstance(v, str) for v in (voice, instructions)):
            return web.Response(status=400, text="voice and instructions must be strings")
        async with tts_lock:
            chunks = iter(speak(body["input"], voice or VOICE, instructions or ""))
            try:
                try:  # the first chunk before the 200: an unknown voice is an error the agent sees, not silence
                    chunk = await run(TTS_WORKER, next, chunks, None)
                except ValueError as e:
                    return web.Response(status=400, text=str(e))
                out = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
                await out.prepare(request)
                while chunk is not None:
                    await out.write(chunk)
                    chunk = await run(TTS_WORKER, next, chunks, None)
                await out.write_eof()
                return out
            finally:
                if hasattr(chunks, "close"):
                    await asyncio.shield(run(TTS_WORKER, chunks.close))

    async def health(request):
        return web.Response(text="ok")

    a = web.Application(client_max_size=64 * 1024**2)
    a.router.add_get("/health", health)
    if transcribe:
        a.router.add_post("/v1/audio/transcriptions", transcriptions)
    if speak:
        a.router.add_post("/v1/audio/speech", speech)
    return a


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=("mlx", "cuda", "cpu"), required=True)
    p.add_argument("--stt", nargs="?", const="",
                   help="STT weights or alias: blank/0.6b (Qwen3-ASR 0.6B default), 1.7b, HF id, or parakeet (CPU fallback)")
    p.add_argument("--stt-backend", choices=("qwen3-asr", "parakeet"), default=None,
                   help="explicit STT backend (default: parakeet when --stt is parakeet, else qwen3-asr)")
    p.add_argument("--tts", nargs="?", const="", help="voice weights: id or folder (blank: BREEZE for a voice in voices/, else TTS)")
    p.add_argument("--voice", default="", help=f"the voice served (blank: {VOICE})")
    p.add_argument("--port", type=int, default=8301)
    a = p.parse_args(argv)
    if a.stt is None and a.stt_backend is not None:
        a.stt = ""
    return a


async def main():
    global VOICE
    a = parse_args()
    VOICE = a.voice.strip() or VOICE
    loop = asyncio.get_running_loop()
    transcribe = a.stt is not None and await loop.run_in_executor(STT_WORKER, load_stt, a.engine, a.stt, a.stt_backend)
    speak = a.tts is not None and await loop.run_in_executor(TTS_WORKER, load_tts, a.engine, a.tts, VOICE)
    runner = web.AppRunner(app(transcribe, speak))
    await runner.setup()
    host = os.environ.get("HOST", "127.0.0.1")  # this computer only; docker sets 0.0.0.0 inside the container
    await web.TCPSite(runner, host, a.port).start()
    print(f"speech server on http://{host}:{a.port}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
