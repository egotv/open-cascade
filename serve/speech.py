"""Local speech to text and voice on one port, for STT_PROVIDER=local and TTS_PROVIDER=local (./up.sh starts it).
  POST /v1/audio/transcriptions  OpenAI-style: multipart `file` (WAV) and optional `language` -> {"text": ...}.
                                 Default: Qwen3-ASR 0.6B (Apache-2.0, 52+ languages & dialects with auto language
                                 detection; 1.7B via `--stt 1.7b` or an explicit model id). mlx-audio on Apple Silicon
                                 (`mlx-community/Qwen3-ASR-0.6B-8bit`), qwen-asr on NVIDIA (`Qwen/Qwen3-ASR-0.6B`).
                                 Optional CPU-only fallback: Parakeet TDT 0.6B v3 int8 ONNX (`--stt parakeet` or
                                 `--stt-backend parakeet`, onnx-asr).
  POST /v1/audio/speech          OpenAI-style JSON {"input", "voice", "instructions"} -> raw 16-bit mono PCM at 24 kHz,
                                 streamed as made. Started with a voice that has a clip in voices/ (mika, the default):
                                 Breeze TTS 2 (default) or Fish Audio Drama 3 (--tts drama3, FACL v1.0) clones whichever
                                 clip each request names (<name>.wav + its words in <name>.txt), so a clip saved later
                                 works with no restart. On Apple Silicon (mlx) Drama 3 runs via mlx-audio; on NVIDIA
                                 (cuda) speech.py proxies to an internal sglang-omni server (DRAMA3_URL, default
                                 127.0.0.1:8302) and resamples 44.1 kHz to 24 kHz with a stateful polyphase filter.
                                 "instructions" makes a voice from a description on Breeze TTS 2 (rejected with 400 on
                                 Drama 3). Started with any other voice: Qwen3-TTS CustomVoice (aiden, ryan, ...).
  GET  /health                   200 once the models are loaded.
usage: python speech.py --engine mlx|cuda|cpu [--stt [WEIGHTS]] [--stt-backend qwen3-asr|parakeet]
                        [--tts [WEIGHTS]] [--voice mika] [--drama3-url URL] [--port 8301]  (run by speech.sh)
       Only the halves asked for are loaded."""
import argparse, asyncio, inspect, io, json, math, os, threading, time, urllib.error, urllib.request, wave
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
# Fish Audio Drama 3 (FACL v1.0). Mac: 4-bit MLX via mlx-audio; NVIDIA: sglang-omni proxy on DRAMA3_URL (44.1 kHz -> 24 kHz)
DRAMA3 = {"mlx": "mlx-community/fish-audio-drama-3-4bit", "cuda": "fishaudio/drama-3"}
DRAMA3_ALIASES = {
    "mlx": {
        "drama3": "mlx-community/fish-audio-drama-3-4bit",
        "drama-3": "mlx-community/fish-audio-drama-3-4bit",
        "fish-audio-drama-3": "mlx-community/fish-audio-drama-3-4bit",
        "drama3-4bit": "mlx-community/fish-audio-drama-3-4bit",
        "drama3-8bit": "mlx-community/fish-audio-drama-3-8bit",
        "drama3-bf16": "mlx-community/fish-audio-drama-3-bf16",
    },
    "cuda": {
        "drama3": "fishaudio/drama-3",
        "drama-3": "fishaudio/drama-3",
        "fish-audio-drama-3": "fishaudio/drama-3",
        "drama3-int4": "fishaudio/drama-3-int4",
    },
}
DRAMA3_RATE = 44100
DRAMA3_URL = "http://127.0.0.1:8302"
DRAMA3_TIMEOUT_S = 45  # aligned with agent.py SENTENCE_TIMEOUT_S (30 s) + margin so a stall never wedges tts_lock
VOICES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")
VOICE = "mika"  # a clip in VOICES, or a CustomVoice speaker: aiden, ryan, serena, ... (TTS_VOICE in .env; speech.py --voice)
RATE = 24000  # Breeze TTS 2 and Qwen3-TTS speak at 24 kHz, the agent's TTS_SAMPLE_RATE default (Drama 3 resampled from 44.1 kHz)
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
_SCIPY_FIR = None


def _get_resample_poly():
    global _RESAMPLE_POLY
    if _RESAMPLE_POLY is None:
        try:
            from scipy.signal import resample_poly
            _RESAMPLE_POLY = resample_poly
        except ImportError:
            _RESAMPLE_POLY = False
    return _RESAMPLE_POLY or None


def _get_scipy_fir():
    global _SCIPY_FIR
    if _SCIPY_FIR is None:
        try:
            from scipy.signal import firwin, upfirdn
            _SCIPY_FIR = (firwin, upfirdn)
        except ImportError:
            _SCIPY_FIR = False
    return _SCIPY_FIR or None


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


class _StreamResampler:
    """Stateful click-free streaming polyphase resampler (overlap-save FIR via scipy.signal.upfirdn).
    Produces output bit-for-bit equivalent (within float32 tolerance) to offline polyphase resampling across
    arbitrary chunk boundaries, with zero boundary clicks and zero cumulative sample-count drift."""

    def __init__(self, src_rate, dst_rate=RATE):
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.g = math.gcd(self.src_rate, self.dst_rate)
        self.up = self.dst_rate // self.g
        self.down = self.src_rate // self.g
        self._fir = _get_scipy_fir() if self.src_rate != self.dst_rate else None
        if self._fir is not None:
            firwin, _ = self._fir
            max_rate = max(self.up, self.down)
            # Make half_len an exact multiple of down so decimation phase stays invariant on every down-aligned block
            self._d_half = (10 * max_rate + self.down - 1) // self.down
            self._half_len = self._d_half * self.down
            self._h = (firwin(2 * self._half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0)) * self.up).astype(np.float32)
            # Left overlap L (exact multiple of down) and right lookahead R covering half_len upsampled taps
            min_in = (self._half_len + self.up - 1) // self.up + 1
            self._q_hist = (min_in + self.down - 1) // self.down
            self._hist_len = self._q_hist * self.down
            self._lookahead = min_in
            self._hist = np.zeros(self._hist_len, dtype=np.float32)
            self._pending = np.zeros(0, dtype=np.float32)
        else:
            self._pending = np.zeros(0, dtype=np.float32)

    def push(self, chunk):
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if not len(audio):
            return np.zeros(0, dtype=np.float32)
        if self.src_rate == self.dst_rate:
            return audio
        if self._fir is None:
            return _resample(audio, self.src_rate, self.dst_rate)
        _, upfirdn = self._fir
        self._pending = np.concatenate([self._pending, audio]) if len(self._pending) else audio
        avail = len(self._pending) - self._lookahead
        if avail < self.down:
            return np.zeros(0, dtype=np.float32)
        n_blocks = avail // self.down
        consume = n_blocks * self.down
        window = np.concatenate([self._hist, self._pending[: consume + self._lookahead]])
        y = upfirdn(self._h, window, up=self.up, down=self.down)
        start = self._q_hist * self.up + self._d_half
        out = y[start : start + n_blocks * self.up].astype(np.float32)
        # Advance left history cleanly to the last _hist_len samples consumed
        if consume >= self._hist_len:
            self._hist = self._pending[consume - self._hist_len : consume].copy()
        else:
            self._hist = np.concatenate([self._hist[consume:], self._pending[:consume]]).copy()
        self._pending = self._pending[consume:].copy()
        return out

    def flush(self):
        if self.src_rate == self.dst_rate or not len(self._pending):
            self._pending = np.zeros(0, dtype=np.float32)
            return np.zeros(0, dtype=np.float32)
        if self._fir is None:
            out = _resample(self._pending, self.src_rate, self.dst_rate)
            self._pending = np.zeros(0, dtype=np.float32)
            return out
        _, upfirdn = self._fir
        rem = len(self._pending)
        want_out = (rem * self.up + self.down - 1) // self.down
        # Zero-pad right side to match offline upfirdn boundary
        window = np.concatenate([self._hist, self._pending, np.zeros(self._lookahead, dtype=np.float32)])
        y = upfirdn(self._h, window, up=self.up, down=self.down)
        start = self._q_hist * self.up + self._d_half
        out = y[start : start + want_out].astype(np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._hist = np.zeros(self._hist_len, dtype=np.float32)
        return out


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


class _UpstreamStatusError(Exception):
    """HTTP error from an internal upstream TTS backend (preserves retryable 408/409/429/5xx codes)."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = int(status)


def clip_of(voice):
    """voice name -> the path of its clip in VOICES without the extension, or ValueError (the 400) if missing"""
    clip = os.path.join(VOICES, voice.lower())
    if os.path.basename(voice) != voice or not os.path.exists(clip + ".wav"):
        raise ValueError(f"Voice {voice!r}: no clip {voice.lower()}.wav in {VOICES}")
    if not os.path.exists(clip + ".txt"):
        raise ValueError(f"Voice {voice!r}: missing transcript {voice.lower()}.txt in {VOICES}")
    return clip


def read_clip_text(clip, voice):
    """Read and validate <voice>.txt as non-empty UTF-8 text (raises ValueError -> HTTP 400 on bad/empty file)."""
    try:
        with open(clip + ".txt", encoding="utf-8") as f:
            text = f.read().strip()
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"Voice {voice!r}: unreadable transcript {os.path.basename(clip)}.txt ({e})") from None
    if not text:
        raise ValueError(f"Voice {voice!r}: empty transcript {os.path.basename(clip)}.txt")
    return text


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
        yield from make(text, clip, read_clip_text(clip, voice), None)
    return speak


def is_drama3_model(name):
    low = (name or "").strip().lower()
    return low in ("drama3", "drama-3", "fish-audio-drama-3", "drama3-4bit", "drama3-8bit", "drama3-bf16", "drama3-int4") \
        or "drama-3" in low or "drama3" in low


def resolve_drama3(engine, name=""):
    raw = (name or "").strip()
    low = raw.lower()
    if engine == "cuda" and (
        low in ("drama3-4bit", "drama3-8bit", "drama3-bf16")
        or low.startswith("mlx-community/")
        or "fish-audio-drama-3" in low and ("4bit" in low or "8bit" in low or "bf16" in low or "mlx" in low)
    ):
        raise ValueError(f"TTS model {raw!r} is an MLX build; on NVIDIA use drama3 or drama3-int4")
    if engine == "mlx" and (
        low == "drama3-int4"
        or low.startswith("fishaudio/")
        or "int4" in low
    ):
        raise ValueError(f"TTS model {raw!r} is an NVIDIA build; on Apple Silicon use drama3, drama3-8bit, or drama3-bf16")
    return DRAMA3_ALIASES.get(engine, {}).get(low, raw or DRAMA3[engine])


def load_drama3(engine, name, drama3_url=None):
    """Fish Audio Drama 3 -> speak(text, voice, instructions): clones the voice's clip from VOICES and streams
    24 kHz 16-bit mono PCM (stateful polyphase resample from 44.1 kHz). Rejects voice-design instructions."""
    model_id = resolve_drama3(engine, name)
    _get_scipy_fir()  # load scipy.signal at startup so the first streamed chunk never pays import cost

    if engine == "mlx":
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        mx.set_cache_limit(2 * 1024**3)
        model = load_model(model_id)
        default_sr = int(getattr(model, "sample_rate", DRAMA3_RATE) or DRAMA3_RATE)

        def make(text, clip, ref_text):
            it = _locked_iter(
                lambda: model.generate(
                    text=text,
                    ref_audio=clip + ".wav",
                    ref_text=ref_text,
                    stream=True,
                    first_chunk_frames=4,
                ),
                MLX_LOCK,
                TTS_STREAM_LOCK,
            )
            resampler = None
            try:
                for r in it:
                    audio = np.asarray(r.audio, dtype=np.float32).reshape(-1)
                    if not len(audio):
                        continue
                    sr = int(getattr(r, "sample_rate", default_sr) or default_sr)
                    if resampler is None or resampler.src_rate != sr:
                        if resampler is not None:
                            tail = resampler.flush()
                            if len(tail):
                                yield pcm(tail)
                        resampler = _StreamResampler(sr, RATE)
                    out = resampler.push(audio)
                    if len(out):
                        yield pcm(out)
                if resampler is not None:
                    tail = resampler.flush()
                    if len(tail):
                        yield pcm(tail)
            finally:
                it.close()
    else:
        base = (drama3_url or os.environ.get("DRAMA3_URL") or DRAMA3_URL).rstrip("/")
        wait_s = float(os.environ.get("DRAMA3_WAIT_HEALTH_S", "0") or 0)
        timeout_s = float(os.environ.get("DRAMA3_TIMEOUT_S", str(DRAMA3_TIMEOUT_S)) or DRAMA3_TIMEOUT_S)
        if wait_s > 0:
            deadline = time.monotonic() + wait_s
            ready = False
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                        if r.status == 200:
                            ready = True
                            break
                except OSError:
                    pass
                time.sleep(2)
            if not ready:
                raise RuntimeError(f"Drama 3 server at {base}/health not ready after {wait_s:.0f}s")

        def make(text, clip, ref_text):
            payload = {
                "model": model_id,
                "input": text,
                "references": [{"audio_path": os.path.abspath(clip + ".wav"), "text": ref_text}],
                "response_format": "pcm",
                "stream": True,
            }
            req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=timeout_s)
            except urllib.error.HTTPError as e:
                err = e.read().decode("utf-8", errors="replace")[:300]
                if e.code in (408, 409, 429) or e.code >= 500:
                    raise _UpstreamStatusError(e.code, f"Drama 3 server error ({e.code}): {err}") from None
                raise ValueError(f"Drama 3 server rejected request ({e.code}): {err}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise _UpstreamStatusError(502, f"Drama 3 server unreachable ({e})") from None
            with resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if any(bad in ctype for bad in ("text/", "application/json", "event-stream")):
                    body_preview = resp.read(300).decode("utf-8", errors="replace")
                    raise _UpstreamStatusError(502, f"Drama 3 server returned unexpected Content-Type {ctype!r}: {body_preview}")
                if "wav" in ctype:
                    wav_audio, wav_sr = _decode_wav(resp.read())
                    resampler = _StreamResampler(wav_sr, RATE)
                    out = resampler.push(wav_audio)
                    if len(out):
                        yield pcm(out)
                    tail = resampler.flush()
                    if len(tail):
                        yield pcm(tail)
                    return
                hdr_sr = resp.headers.get("X-Sample-Rate") or resp.headers.get("Sample-Rate")
                try:
                    src_rate = int(hdr_sr) if hdr_sr else DRAMA3_RATE
                except ValueError:
                    src_rate = DRAMA3_RATE
                resampler = _StreamResampler(src_rate, RATE)
                carry = b""
                while True:
                    raw = resp.read(8192)
                    if not raw:
                        break
                    buf = carry + raw
                    usable = len(buf) - (len(buf) % 2)
                    carry = buf[usable:]
                    if not usable:
                        continue
                    audio = np.frombuffer(buf[:usable], dtype=np.int16).astype(np.float32) / 32768.0
                    out = resampler.push(audio)
                    if len(out):
                        yield pcm(out)
                tail = resampler.flush()
                if len(tail):
                    yield pcm(tail)

    def speak(text, voice, instructions=""):
        if instructions:
            raise ValueError("Fish Audio Drama 3 clones voice clips and does not support voice design from a description")
        clip = clip_of(voice)
        yield from make(text, clip, read_clip_text(clip, voice))
    return speak


def load_tts(engine, name, voice, drama3_url=None):
    """-> speak(text, voice, instructions): an iterator of PCM chunks. Started with a voice that has a clip in VOICES:
    Breeze TTS 2 (default) or Fish Audio Drama 3 (when name selects Drama 3), for every clip there; else Qwen3-TTS
    CustomVoice, for its presets."""
    if engine not in TTS:
        raise ValueError(f"--engine {engine!r} does not run local TTS: use mlx or cuda")
    if os.path.basename(voice) != voice:
        raise SystemExit(f"--voice {voice!r}: a name, not a path (a clip goes in {VOICES})")
    raw_name = (name or "").strip()
    if os.path.exists(os.path.join(VOICES, voice.lower()) + ".wav"):
        if is_drama3_model(raw_name):
            speak = load_drama3(engine, raw_name, drama3_url=drama3_url)
        else:
            breeze_name = BREEZE[engine] if raw_name.lower() in ("", "breeze", "breeze-tts-2") else raw_name
            speak = load_breeze(engine, breeze_name)
        for _ in speak("Okay.", voice):  # warm-up: the first sentence is slow, and the first sentence is the hello
            pass
        return speak

    def preset(voice, instructions):
        if instructions:
            raise ValueError("A voice from a description needs Breeze TTS 2: start the server with a clip voice (mika)")
        if os.path.exists(os.path.join(VOICES, voice.lower()) + ".wav"):
            raise ValueError(f"Voice {voice!r} is a clip: start the server with a clip voice (mika) to speak it")
    if is_drama3_model(raw_name):
        raise ValueError(f"TTS model {raw_name!r} is Fish Audio Drama 3: start the server with a clip voice (mika), not preset {voice!r}")
    name = raw_name or TTS[engine]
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
                except _UpstreamStatusError as e:
                    return web.Response(status=e.status, text=str(e))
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
    p.add_argument("--tts", nargs="?", const="", help="voice weights or alias: blank/breeze, drama3, drama3-8bit, drama3-bf16, drama3-int4, or HF id/folder")
    p.add_argument("--voice", default="", help=f"the voice served (blank: {VOICE})")
    p.add_argument("--drama3-url", default="", help=f"internal sglang-omni Drama 3 URL on CUDA (default: {DRAMA3_URL})")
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
    speak = a.tts is not None and await loop.run_in_executor(TTS_WORKER, load_tts, a.engine, a.tts, VOICE, a.drama3_url or None)
    runner = web.AppRunner(app(transcribe, speak))
    await runner.setup()
    host = os.environ.get("HOST", "127.0.0.1")  # this computer only; docker sets 0.0.0.0 inside the container
    await web.TCPSite(runner, host, a.port).start()
    print(f"speech server on http://{host}:{a.port}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
