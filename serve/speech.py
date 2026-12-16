"""Local speech to text and voice on one port, for STT_PROVIDER=local and TTS_PROVIDER=local (./up.sh starts it).
  POST /v1/audio/transcriptions  OpenAI-style: multipart `file` (WAV) -> {"text": ...}. Parakeet TDT 0.6B v3, int8 ONNX, on
                                 the CPU on every platform (onnx-asr), so it takes no GPU memory.
  POST /v1/audio/speech          OpenAI-style JSON {"input", "voice", "instructions"} -> raw 16-bit mono PCM at 24 kHz,
                                 streamed as made. Started with a voice that has a clip in voices/ (mika, the default):
                                 Breeze TTS 2 is loaded and clones whichever clip each request names (<name>.wav + its
                                 words in <name>.txt), so a clip saved later works with no restart; "instructions" instead
                                 makes a voice from those words (Breeze's voice design, no clip). mlx-audio on an Apple
                                 Silicon Mac, the maker's code (PyTorch) on NVIDIA. Research and non-commercial use only
                                 (the weights' licence). Started with any other voice: Qwen3-TTS CustomVoice, which speaks
                                 its presets (aiden, ryan, ...); mlx-audio or qwen-tts. One model is loaded.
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
# Parakeet runs on the CPU (ONNX) while local TTS runs on MLX/CUDA; separate single-thread pools keep MLX arrays
# on the thread that created them and memory flat, without local TTS blocking Parakeet during eager turns or barge-in.
STT_WORKER = ThreadPoolExecutor(1, thread_name_prefix="stt")
TTS_WORKER = ThreadPoolExecutor(1, thread_name_prefix="tts")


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
        if not len(audio):
            return ""
        # Parakeet returns nothing for some cuts of one short word ("Hey." in 1.4 s: 7 of 19 cuts empty, 10 Dec); the
        # same cut with 0.25 s of silence on each side: 0 of 19. So an empty result is asked again once, padded.
        pad = np.zeros(rate // 4, np.float32)
        return asr.recognize(audio, sample_rate=rate) or asr.recognize(np.concatenate([pad, audio, pad]), sample_rate=rate)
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
            for r in model.generate(text=text, stream=True, streaming_interval=0.32, **ref):
                yield pcm(r.audio)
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
    if engine == "mlx":
        from mlx_audio.tts.utils import load_model
        model = load_model(name)

        def speak(text, voice, instructions=""):
            preset(voice, instructions)
            for r in model.generate(text=text, voice=voice, lang_code="auto", stream=True, streaming_interval=0.32):
                yield pcm(r.audio)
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


def app(transcribe, speak):
    run = asyncio.get_running_loop().run_in_executor

    async def transcriptions(request):
        form = await request.post()
        text = await run(STT_WORKER, transcribe, form["file"].file.read())
        return web.json_response({"text": text})

    async def speech(request):
        body = await request.json()
        voice, instructions = body.get("voice"), body.get("instructions")
        if not all(v is None or isinstance(v, str) for v in (voice, instructions)):
            return web.Response(status=400, text="voice and instructions must be strings")
        chunks = iter(speak(body["input"], voice or VOICE, instructions or ""))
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
    transcribe = a.stt and await loop.run_in_executor(STT_WORKER, load_stt)
    speak = a.tts is not None and await loop.run_in_executor(TTS_WORKER, load_tts, a.engine, a.tts, VOICE)
    runner = web.AppRunner(app(transcribe, speak))
    await runner.setup()
    host = os.environ.get("HOST", "127.0.0.1")  # this computer only; docker sets 0.0.0.0 inside the container
    await web.TCPSite(runner, host, a.port).start()
    print(f"speech server on http://{host}:{a.port}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
