"""Local speech to text and voice on one port, for STT_PROVIDER=local and TTS_PROVIDER=local (./up.sh starts it).
  POST /v1/audio/transcriptions  OpenAI-style: multipart `file` (WAV) -> {"text": ...}. Parakeet TDT 0.6B v3, int8 ONNX, on
                                 the CPU on every platform (onnx-asr), so it takes no GPU memory.
  POST /v1/audio/speech          OpenAI-style JSON {"input", "voice"} -> raw 16-bit mono PCM at 24 kHz, streamed as made.
                                 Qwen3-TTS CustomVoice: mlx-audio on an Apple Silicon Mac, qwen-tts (PyTorch) on NVIDIA.
  GET  /health                   200 once the models are loaded.
usage: python speech.py --engine mlx|cuda [--stt] [--tts [WEIGHTS]] [--port 8301]      (run by speech.sh)
       Only the halves asked for are loaded. The voice is the request's `voice`, else VOICE."""
import argparse, asyncio, io, os, wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web

STT = "nemo-parakeet-tdt-0.6b-v3"
TTS = {"mlx": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", "cuda": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"}
VOICE = "aiden"  # a CustomVoice speaker: aiden, ryan, serena, vivian, ... (TTS_VOICE in .env)
RATE = 24000  # Qwen3-TTS speaks at 24 kHz, the agent's TTS_SAMPLE_RATE default
# every model call runs on this one thread: MLX arrays belong to the thread that made them, and one call at a time
# keeps memory flat. ponytail: a transcription waits for a sentence of speech in progress; one thread per model if that bites
WORKER = ThreadPoolExecutor(1)


def pcm(audio):
    """float audio in [-1, 1] -> 16-bit PCM bytes"""
    return (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype(np.int16).tobytes()


def load_stt():
    import onnx_asr
    asr = onnx_asr.load_model(STT, quantization="int8", providers=["CPUExecutionProvider"])

    def transcribe(wav_bytes):
        with wave.open(io.BytesIO(wav_bytes)) as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("send 16-bit WAV")
        audio = np.frombuffer(frames, np.int16).reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
        return asr.recognize(audio, sample_rate=rate) if len(audio) else ""
    return transcribe


def load_tts(engine, name):
    """-> speak(text, voice): an iterator of PCM chunks"""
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
        chunks = iter(speak(body["input"], body.get("voice") or VOICE))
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
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=("mlx", "cuda"), required=True)
    p.add_argument("--stt", action="store_true", help=f"load {STT} (int8)")
    p.add_argument("--tts", nargs="?", const="", help="Qwen3-TTS CustomVoice weights for this engine: id or folder (blank: TTS)")
    p.add_argument("--port", type=int, default=8301)
    a = p.parse_args()
    loop = asyncio.get_running_loop()
    transcribe = a.stt and await loop.run_in_executor(WORKER, load_stt)
    speak = a.tts is not None and await loop.run_in_executor(WORKER, load_tts, a.engine, a.tts or TTS[a.engine])
    runner = web.AppRunner(app(transcribe, speak))
    await runner.setup()
    host = os.environ.get("HOST", "127.0.0.1")  # this computer only; docker sets 0.0.0.0 inside the container
    await web.TCPSite(runner, host, a.port).start()
    print(f"speech server on http://{host}:{a.port}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
