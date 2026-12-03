"""Local speech to text and voice on one port, for STT_PROVIDER=local and TTS_PROVIDER=local (./up.sh starts it).
  POST /v1/audio/transcriptions  OpenAI-style: multipart `file` (WAV) -> {"text": ...}. Parakeet TDT 0.6B v3, int8 ONNX, on
                                 the CPU on every platform (onnx-asr), so it takes no GPU memory.
  POST /v1/audio/speech          OpenAI-style JSON {"input", "voice"} -> raw 16-bit mono PCM at 24 kHz, streamed as made.
                                 Voice mika (the default), or any voice with a clip in voices/ (<name>.wav + its words in
                                 <name>.txt): Breeze TTS 2 clones it; mlx-audio on an Apple Silicon Mac, the maker's code
                                 (PyTorch) on NVIDIA. Research and non-commercial use only (the weights' licence).
                                 Any other voice: a Qwen3-TTS CustomVoice preset (aiden, ryan, ...); mlx-audio or qwen-tts.
                                 One model is loaded, for the voice given at start.
  GET  /health                   200 once the models are loaded.
usage: python speech.py --engine mlx|cuda [--stt] [--tts [WEIGHTS]] [--voice mika] [--port 8301]      (run by speech.sh)
       Only the halves asked for are loaded."""
import argparse, asyncio, io, os, wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web

STT = "nemo-parakeet-tdt-0.6b-v3"
TTS = {"mlx": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", "cuda": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"}
# Breeze TTS 2 (BreezeBlue Research and Non-Commercial License 1.1). Mac: the 4-bit MLX port; its word errors on 8 test
# lines were no worse than bf16's (README, The local speech server)
BREEZE = {"mlx": "mlx-community/Breeze-TTS-2-mlx-4bit", "cuda": "BreezeBlue/Breeze-TTS-2"}
VOICES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")
VOICE = "mika"  # a clip in VOICES, or a CustomVoice speaker: aiden, ryan, serena, ... (TTS_VOICE in .env; speech.py --voice)
RATE = 24000  # Breeze TTS 2 and Qwen3-TTS speak at 24 kHz, the agent's TTS_SAMPLE_RATE default
# every model call runs on this one thread: MLX arrays belong to the thread that made them, and one call at a time
# keeps memory flat. ponytail: a transcription waits for a sentence of speech in progress; one thread per model if that bites
WORKER = ThreadPoolExecutor(1)


def pcm(audio):
    """float audio in [-1, 1] -> 16-bit PCM bytes"""
    return (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype(np.int16).tobytes()


def load_stt():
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
    asr = onnx_asr.load_model(STT, quantization="int8", providers=["CPUExecutionProvider"], sess_options=opts)

    def transcribe(wav_bytes):
        with wave.open(io.BytesIO(wav_bytes)) as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("send 16-bit WAV")
        audio = np.frombuffer(frames, np.int16).reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
        return asr.recognize(audio, sample_rate=rate) if len(audio) else ""
    return transcribe


def load_breeze(engine, name, voice, clip):
    """Breeze TTS 2 cloning clip.wav (its words in clip.txt) -> speak(text, voice), for that one voice"""
    ref_text = open(clip + ".txt").read().strip()
    if engine == "mlx":
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        mx.set_cache_limit(2 * 1024**3)  # MLX keeps freed buffers for reuse; uncapped, one voice process grew past 100 GB
        model = load_model(name)

        def make(text):
            for r in model.generate(text=text, ref_audio=clip + ".wav", ref_text=ref_text, stream=True, streaming_interval=0.32):
                yield pcm(r.audio)
    else:  # the maker's code (github.com/breezeblue-ai/breeze-tts, not on PyPI): speech.sh puts it on PYTHONPATH
        from pathlib import Path
        from huggingface_hub import snapshot_download
        from breeze_infer.runtime import load_runtime, update_generation_config_for_breeze
        from breeze_infer.templates import get_template, prepare_inputs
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

        def make(text):  # the whole sentence goes in, the audio streams out
            request = {"id": "speech", "text": text, "speaker": "S0", "ref_audio_path": clip + ".wav", "ref_text": ref_text}
            inputs = prepare_inputs(tokenizer, codec, model, [request], get_template("ref_clone_tata"), guidance_scale=1.0,
                                    guidance_scale_ref=None, guidance_scale_ins=None)
            for chunk in runtime.iter_audio_chunks(inputs):
                yield pcm(chunk.audio)

    def speak(text, asked):
        if asked.lower() != voice.lower():
            raise ValueError(f"Voice {asked!r}: this server speaks {voice}. Set TTS_VOICE={asked} and restart it for another voice")
        yield from make(text)
    for _ in speak("Okay.", voice):  # warm-up: the first sentence is slow, and the first sentence is the hello
        pass
    return speak


def load_tts(engine, name, voice):
    """-> speak(text, voice): an iterator of PCM chunks. A voice with a clip in VOICES: Breeze TTS 2; else a preset"""
    if os.path.basename(voice) != voice:
        raise SystemExit(f"--voice {voice!r}: a name, not a path (a clip goes in {VOICES})")
    clip = os.path.join(VOICES, voice.lower())
    if os.path.exists(clip + ".wav"):
        return load_breeze(engine, name or BREEZE[engine], voice, clip)
    name = name or TTS[engine]
    if engine == "mlx":
        from mlx_audio.tts.utils import load_model
        model = load_model(name)

        def speak(text, voice):
            for r in model.generate(text=text, voice=voice, lang_code="auto", stream=True, streaming_interval=0.32):
                yield pcm(r.audio)
        return speak
    import torch
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained(name, device_map="cuda:0", dtype=torch.bfloat16)

    def speak(text, voice):  # qwen-tts makes the whole sentence at once
        wavs, rate = model.generate_custom_voice(text=text, speaker=voice, language="Auto")
        assert rate == RATE, rate
        yield pcm(wavs[0])
    return speak


def app(transcribe, speak):
    run = asyncio.get_running_loop().run_in_executor

    async def transcriptions(request):
        form = await request.post()
        text = await run(WORKER, transcribe, form["file"].file.read())
        return web.json_response({"text": text})

    async def speech(request):
        body = await request.json()
        voice = body.get("voice")
        if voice is not None and not isinstance(voice, str):
            return web.Response(status=400, text="voice must be a string")
        voice = voice or VOICE
        chunks = iter(speak(body["input"], voice))
        try:  # the first chunk before the 200: an unknown voice is an error the agent sees, not silence
            chunk = await run(WORKER, next, chunks, None)
        except ValueError as e:
            return web.Response(status=400, text=str(e))
        out = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await out.prepare(request)
        while chunk is not None:
            await out.write(chunk)
            chunk = await run(WORKER, next, chunks, None)
        await out.write_eof()
        return out

    async def health(request):
        return web.Response(text="ok")

    a = web.Application(client_max_size=64 * 1024**2)
    a.router.add_get("/health", health)
    if transcribe:
        a.router.add_post("/v1/audio/transcriptions", transcriptions)
    if speak:
        a.router.add_post("/v1/audio/speech", speech)
    return a


async def main():
    global VOICE
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=("mlx", "cuda"), required=True)
    p.add_argument("--stt", action="store_true", help=f"load {STT} (int8)")
    p.add_argument("--tts", nargs="?", const="", help="voice weights: id or folder (blank: BREEZE for a voice in voices/, else TTS)")
    p.add_argument("--voice", default="", help=f"the voice served (blank: {VOICE})")
    p.add_argument("--port", type=int, default=8301)
    a = p.parse_args()
    VOICE = a.voice.strip() or VOICE
    loop = asyncio.get_running_loop()
    transcribe = a.stt and await loop.run_in_executor(WORKER, load_stt)
    speak = a.tts is not None and await loop.run_in_executor(WORKER, load_tts, a.engine, a.tts, VOICE)
    runner = web.AppRunner(app(transcribe, speak))
    await runner.setup()
    host = os.environ.get("HOST", "127.0.0.1")  # this computer only; docker sets 0.0.0.0 inside the container
    await web.TCPSite(runner, host, a.port).start()
    print(f"speech server on http://{host}:{a.port}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
