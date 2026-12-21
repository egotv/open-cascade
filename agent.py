"""The voice agent: a LiveKit room -> VAD + turn detector + STT -> your model (any OpenAI-style /v1) -> TTS -> the room.
Run: `uv run agent.py dev` (or `start` in production). Every setting is in .env (see .env.example)."""
import asyncio
import logging
import os
from pathlib import Path

import aiohttp
from dotenv import load_dotenv
from livekit.agents import (DEFAULT_API_CONNECT_OPTIONS, Agent, AgentSession, APIConnectionError, APIStatusError, APITimeoutError,
                            JobContext, JobProcess, WorkerOptions, cli, inference, llm, tts, utils)
from livekit.plugins import cartesia, deepgram, elevenlabs, openai, silero

from kit.helpers import HELLO, MAX_PROMPT, TtsSanitizer, config, is_drama3_model, nudge, system_prompt, turn_note

load_dotenv(Path(__file__).parent / ".env")  # this repo's .env only: never one in a folder above it
CFG = config(os.environ)
log = logging.getLogger("open-cascade")
SENTENCE_TIMEOUT_S = 30  # your own TTS server: one sentence's audio within this, or the sentence fails


def _set(**kw):  # only the settings given in .env; the plugin's own default otherwise
    return {k: v for k, v in kw.items() if v}


def speech_request(cfg, text, timeout):
    """Add your own TTS here: the HTTP request for one sentence to a server at TTS_BASE_URL.
    TTS_FORM=json: OpenAI's /v1/audio/speech body, raw PCM back. TTS_FORM=form: multipart `text` and `voice`.
    The reply is played as WAV if the server says audio/wav, else as 16-bit mono PCM at TTS_SAMPLE_RATE."""
    url = cfg["TTS_BASE_URL"].rstrip("/") + "/v1/audio/speech"
    headers = {"Authorization": f"Bearer {cfg['TTS_API_KEY']}"} if cfg["TTS_API_KEY"] else {}
    if cfg["TTS_FORM"] == "form":
        body = aiohttp.FormData({"text": text, "voice": cfg["TTS_VOICE"]}, default_to_multipart=True)
        return utils.http_context.http_session().post(url, data=body, headers=headers, timeout=timeout)
    body = {"model": cfg["TTS_MODEL"], "input": text, "voice": cfg["TTS_VOICE"], "response_format": "pcm"}
    return utils.http_context.http_session().post(url, json=body, headers=headers, timeout=timeout)


class SpeechServer(tts.TTS):
    def __init__(self, cfg):
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=cfg["TTS_SAMPLE_RATE"], num_channels=1)
        self.cfg = cfg

    def synthesize(self, text, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return _Sentence(tts=self, input_text=text, conn_options=conn_options)


class _Sentence(tts.ChunkedStream):
    async def _run(self, out):
        timeout = aiohttp.ClientTimeout(total=SENTENCE_TIMEOUT_S, sock_connect=self._conn_options.timeout)
        try:
            async with speech_request(self._tts.cfg, self.input_text, timeout) as r:
                if r.status == 409:  # busy: retried, like a connection error
                    raise APIConnectionError(f"TTS server busy (409): {await r.text()}")
                if r.status >= 400:  # LiveKit retries 5xx, 408 and 429, never other 4xx
                    raise APIStatusError(await r.text(), status_code=r.status)
                out.initialize(request_id=utils.shortuuid(), sample_rate=self._tts.sample_rate, num_channels=1,
                               mime_type="audio/wav" if "wav" in r.content_type else "audio/pcm")
                async for chunk in r.content.iter_chunked(4096):
                    out.push(chunk)
                out.flush()
        except TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e


_CANTONESE_HINTS = {"zh-hk", "zh-yue", "zh-hant-hk", "yue", "cantonese"}


def _openai_stt_language(lang):
    """Map Cantonese hints to ISO 639-3 'yue' before livekit-plugins-openai strips regional subtags (zh-HK -> zh)."""
    key = lang.strip().lower().replace("_", "-")
    return "yue" if key in _CANTONESE_HINTS else lang


def make_stt(cfg):
    p, model, lang = cfg["STT_PROVIDER"], cfg["STT_MODEL"], cfg["STT_LANGUAGE"]
    low = lang.lower()
    if p == "deepgram":
        dg_lang = "multi" if low == "auto" else lang
        return deepgram.STT(**_set(model=model, language=dg_lang))
    oa_lang = _openai_stt_language(lang)
    if p == "openai":
        if low in ("auto", "multi"):
            return openai.STT(**_set(model=model), detect_language=True)
        return openai.STT(**_set(model=model, language=oa_lang))
    # local (serve/speech.py) or your own server; each turn's audio goes out when the voice detector says speech ended.
    # Local Qwen3-ASR defaults to auto language detection across 52+ languages when STT_LANGUAGE is blank or "auto".
    if p == "local":
        extra = {"detect_language": True} if low in ("", "auto", "multi") else {"language": oa_lang}
    else:
        extra = {"detect_language": True} if low in ("auto", "multi") else _set(language=oa_lang)
    return openai.STT(base_url=cfg["STT_BASE_URL"], api_key=cfg["STT_API_KEY"] or "none",
                      model=model or ("local" if p == "local" else "whisper-1"), use_realtime=False, **extra)


DEFAULT_STOP_STRINGS = ("<turn|>",)
GEMMA4_STOP_TOKEN_IDS = (1, 106)


def _llm_extra_body(cfg):
    """Merge MODEL_MAX_TOKENS fallback and clean Gemma-4 stop tokens without mutating cfg['MODEL_EXTRA_BODY']."""
    extra = dict(cfg["MODEL_EXTRA_BODY"])
    base_url = (cfg.get("MODEL_BASE_URL") or "").lower()
    is_openai_hosted = "api.openai.com" in base_url
    max_tokens = cfg["MODEL_MAX_TOKENS"]
    if max_tokens > 0 and not is_openai_hosted:
        extra.setdefault("max_tokens", max_tokens)
    extra.setdefault("stop", list(DEFAULT_STOP_STRINGS))
    if not is_openai_hosted and "chat_template_kwargs" in extra:
        extra.setdefault("stop_token_ids", list(GEMMA4_STOP_TOKEN_IDS))
    return extra


def make_llm(cfg):
    """Build the OpenAI-compatible LLM client with explicit MODEL_MAX_TOKENS cap and clean stop-token handling."""
    kwargs = {
        "model": cfg["MODEL_NAME"],
        "base_url": cfg["MODEL_BASE_URL"],
        "api_key": cfg["MODEL_API_KEY"],
        "temperature": cfg["MODEL_TEMPERATURE"],
        "extra_body": _llm_extra_body(cfg),
    }
    if cfg["MODEL_MAX_TOKENS"] > 0:
        kwargs["max_completion_tokens"] = cfg["MODEL_MAX_TOKENS"]
    return openai.LLM(**kwargs)


def make_tts(cfg):
    p, model, voice = cfg["TTS_PROVIDER"], cfg["TTS_MODEL"], cfg["TTS_VOICE"]
    if p == "cartesia":
        return cartesia.TTS(**_set(model=model, voice=voice))
    if p == "elevenlabs":
        return elevenlabs.TTS(**_set(model=model, voice_id=voice))
    if p == "openai":
        return openai.TTS(**_set(model=model, voice=voice))
    return SpeechServer(cfg)  # local (serve/speech.py) or openai-compatible


def make_tts_transforms(cfg):
    """Pre-TTS text transforms: strip thinking tags, markdown, URLs and spoken stage directions, keeping [laughter]
    for Cartesia or allowlisted vocal cues when local TTS is Fish Audio Drama 3 (or TTS_STAGE_TAGS=1)."""
    stage_flag = (cfg.get("TTS_STAGE_TAGS") or "").strip()
    if stage_flag == "1":
        keep_stage_tags = True
    elif stage_flag == "0":
        keep_stage_tags = False
    else:
        keep_stage_tags = cfg["TTS_PROVIDER"] == "local" and is_drama3_model(cfg["TTS_MODEL"])
    keep_laughter = cfg["TTS_PROVIDER"] == "cartesia" and not keep_stage_tags

    async def _clean(text):
        cleaner = TtsSanitizer(keep_laughter=keep_laughter, keep_stage_tags=keep_stage_tags)
        async for chunk in text:
            out = cleaner.feed(chunk)
            if out:
                yield out
        tail = cleaner.flush()
        if tail:
            yield tail

    return ["filter_emoji", _clean]


class Call(Agent):
    def __init__(self, room, prompt, nudge_ids=None):
        super().__init__(instructions=prompt)
        self.room = room
        self.nudge_ids = nudge_ids if nudge_ids is not None else set()

    async def llm_node(self, chat_ctx, tools, model_settings):
        """Drops prior silence-nudge replies and puts this turn's note right after the caller's line, on a copy:
        neither change stays in the history. No note when a system message already follows the line (hello, nudge)."""
        copied = False
        if self.nudge_ids:
            chat_ctx = chat_ctx.copy()
            chat_ctx.items[:] = [i for i in chat_ctx.items if getattr(i, "id", None) not in self.nudge_ids]
            copied = True
        items = chat_ctx.items
        users = [i for i, item in enumerate(items) if getattr(item, "role", None) == "user"]
        if users and not any(getattr(item, "role", None) == "system" for item in items[users[-1] + 1:]):
            note = turn_note(items[users[-1]].text_content, f"{self.room}-{len(users)}", CFG)
            if note:
                if not copied:
                    chat_ctx = chat_ctx.copy()
                chat_ctx.items.insert(users[-1] + 1, llm.ChatMessage(role="system", content=[note]))
        return Agent.default.llm_node(self, chat_ctx, tools, model_settings)


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    caller = await ctx.wait_for_participant()
    # the voice picked on the page rides in the caller's token (web/server.py checks it is one the voice server speaks)
    voice = caller.attributes.get("voice")
    session = AgentSession(
        stt=make_stt(CFG),
        llm=make_llm(CFG),
        tts=make_tts({**CFG, "TTS_VOICE": voice} if voice else CFG),
        tts_text_transforms=make_tts_transforms(CFG),
        vad=ctx.proc.userdata["vad"],
        # v1-mini: LiveKit's local end-of-turn model; without it, dev mode asks LiveKit Cloud's hosted one
        # interruption by VAD: the default "adaptive" detector is a LiveKit Cloud service, refused without Cloud keys
        turn_handling={"turn_detection": inference.TurnDetector(version="v1-mini"), "interruption": {"mode": "vad"}},
        # the caller counts as "away" after this much quiet on both sides: that is when a silence prompt is asked for
        user_away_timeout=CFG["SILENCE_NUDGE_S"] or None,
    )
    said = {"n": 0, "heard": False, "nudge_ids": set()}

    @session.on("user_input_transcribed")
    def _on_transcript(ev):
        if getattr(ev, "is_final", False) and (getattr(ev, "transcript", "") or "").strip():
            said["heard"] = True
            said["n"] = 0

    @session.on("user_state_changed")
    def _on_user(ev):
        if ev.new_state == "speaking":
            said["n"] = 0
        elif ev.new_state == "away":
            # 1 s after the goodbye has played, so its tail reaches the caller; deleting the room ends the call on the page too
            nudge(session, said, log, hang_up=lambda: asyncio.get_running_loop().call_later(1.0, ctx.delete_room))

    prompt = system_prompt(caller.metadata[:MAX_PROMPT], CFG)  # the page's prompt rides in the caller's token
    log.info("prompt: %d characters (%d from the caller); voice %s", len(prompt), len(caller.metadata), voice or "default")
    await session.start(agent=Call(ctx.room.name, prompt, said["nudge_ids"]), room=ctx.room)
    if CFG["HELLO_NOTE"]:
        session.generate_reply(instructions=HELLO)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
