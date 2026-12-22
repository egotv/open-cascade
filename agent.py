"""The voice agent: a LiveKit room -> VAD + turn detector + STT -> your model (any OpenAI-style /v1) -> TTS -> the room.
Run: `uv run agent.py dev` (or `start` in production). Every setting is in .env (see .env.example)."""
import asyncio
import logging
import os
from pathlib import Path

import aiohttp
from dotenv import load_dotenv
from livekit.agents import (DEFAULT_API_CONNECT_OPTIONS, Agent, AgentSession, APIConnectionError, APIStatusError, APITimeoutError,
                            JobContext, JobProcess, WorkerOptions, cli, inference, llm, stt, tts, utils)
from livekit.plugins import cartesia, deepgram, elevenlabs, openai, silero

from kit.background_gate import install_background_gate
from kit.bm_client import CascadeBmClient, format_ephemeral_instruction
from kit.helpers import (BYE, GOODBYE, GOODBYE_CONFIRM, HELLO, MAX_PROMPT, FarewellGuard, LaughBudget, TtsSanitizer,
                         config, nudge, size_note, system_prompt, turn_note, use_drama3_stage_tags)
from kit.turn_hold import LinguisticTurnDetector
from kit.words_pause import STOP_WORD, install_words_pause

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


def is_streaming_stt(cfg):
    """True when the configured STT provider streams interim transcripts while the caller speaks."""
    return cfg.get("STT_PROVIDER") == "deepgram"


def bm_shares_local_mlx(cfg):
    """True when BM_ENABLED=1 shares a local mlx_lm.server (:8201), which serializes requests on one Metal queue."""
    if not cfg.get("BM_ENABLED"):
        return False
    target = (cfg.get("BM_LLM_URL") or cfg.get("MODEL_BASE_URL") or "").strip().lower()
    return target.startswith(("http://127.0.0.1:8201", "http://localhost:8201"))


def make_stt(cfg):
    p, model, lang = cfg["STT_PROVIDER"], cfg["STT_MODEL"], cfg["STT_LANGUAGE"]
    low = lang.lower()
    if p == "deepgram":
        dg_lang = "multi" if low == "auto" else lang
        return deepgram.STT(
            **_set(model=model, language=dg_lang),
            endpointing_ms=cfg["STT_ENDPOINTING_MS"],
            punctuate=True,
            interim_results=True,
        )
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


def make_turn_handling(cfg):
    """Build LiveKit turn_handling options: dynamic LinguisticTurnDetector (0.55..1.50s, preemptive_tts=False)
    when TURN_HOLD=1, or stock v1-mini + VAD interruption when TURN_HOLD=0."""
    if not cfg["TURN_HOLD"]:
        return {"turn_detection": inference.TurnDetector(version="v1-mini"), "interruption": {"mode": "vad"}}
    detector = LinguisticTurnDetector(
        version="v1-mini",
        local_fallback=True,
        unlikely_threshold=cfg["TURN_HOLD_THRESHOLD"],
    )
    return {
        "turn_detection": detector,
        "endpointing": {
            "mode": "dynamic",
            "min_delay": cfg["TURN_HOLD_MIN_S"],
            "max_delay": cfg["TURN_HOLD_MAX_S"],
        },
        "interruption": {
            "mode": "vad",
            "min_duration": 0.5,
            "resume_false_interruption": True,
            "false_interruption_timeout": 1.5,
        },
        "preemptive_generation": {
            "enabled": not bm_shares_local_mlx(cfg),
            "preemptive_tts": False,
        },
    }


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


def make_tts_transforms(cfg, *, laugh_budget=None):
    """Pre-TTS text transforms: strip thinking tags, markdown, URLs and spoken stage directions, keeping [laughter]
    for Cartesia or allowlisted vocal cues when local TTS is Fish Audio Drama 3 (or TTS_STAGE_TAGS=1), and enforcing
    an optional per-call LaughBudget."""
    keep_stage_tags = use_drama3_stage_tags(cfg)
    keep_laughter = cfg["TTS_PROVIDER"] == "cartesia" and not keep_stage_tags

    async def _clean(text):
        cleaner = TtsSanitizer(
            keep_laughter=keep_laughter,
            keep_stage_tags=keep_stage_tags,
            laugh_budget=laugh_budget,
        )
        async for chunk in text:
            out = cleaner.feed(chunk)
            if out:
                yield out
        tail = cleaner.flush()
        if tail:
            yield tail

    return ["filter_emoji", _clean]


class Call(Agent):
    def __init__(
        self,
        room,
        prompt,
        nudge_ids=None,
        *,
        bm_client=None,
        turn_detector=None,
        laugh_budget=None,
        farewell_guard=None,
        streaming_stt=False,
        cfg=None,
    ):
        super().__init__(instructions=prompt)
        self.room = room
        self.nudge_ids = nudge_ids if nudge_ids is not None else set()
        self.bm_client = bm_client
        self.turn_detector = turn_detector
        self.laugh_budget = laugh_budget
        self.farewell_guard = farewell_guard
        self.streaming_stt = bool(streaming_stt)
        self.cfg = cfg if cfg is not None else CFG

    async def stt_node(self, audio, model_settings):
        """Tap caller audio for optional BM, filter streaming barge-in noises (`WordsPause`), and feed
        transcripts into `LinguisticTurnDetector`."""
        transcripts = (
            stt.SpeechEventType.INTERIM_TRANSCRIPT,
            stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
            stt.SpeechEventType.FINAL_TRANSCRIPT,
        )
        activity = getattr(self, "_activity", None)
        rule = install_words_pause(
            activity,
            enabled=bool(self.cfg.get("WORDS_PAUSE", True)),
            streaming_stt=self.streaming_stt,
        )
        detector = self.turn_detector
        if detector is None and activity is not None:
            detector = getattr(activity, "_turn_detection", None)
            if detector is None:
                ar = getattr(activity, "_audio_recognition", None)
                detector = getattr(ar, "_turn_detector", None) if ar is not None else None
        if self.bm_client is not None:
            audio = self.bm_client.observe_stt_audio(audio)
        async for ev in Agent.default.stt_node(self, audio, model_settings):
            text = ev.alternatives[0].text if ev.type in transcripts and ev.alternatives else ""
            if self.bm_client is not None and text and callable(getattr(self.bm_client, "observe_stt_event", None)):
                self.bm_client.observe_stt_event(ev, is_final=(ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT))
            if text:
                if rule is not None and not rule.heard(ev):
                    continue
                if self.streaming_stt and self.cfg.get("WORDS_PAUSE", True) and activity is not None:
                    speech = getattr(activity, "current_speech", None)
                    if (
                        speech is not None
                        and not getattr(speech, "interrupted", False)
                        and not speech.done()
                        and getattr(speech, "allow_interruptions", False)
                        and STOP_WORD.match(text)
                    ):
                        speech.interrupt()
                if detector is not None and callable(getattr(detector, "observe_transcript", None)):
                    detector.observe_transcript(text, is_final=(ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT))
            yield ev

    async def llm_node(self, chat_ctx, tools, model_settings):
        """Drops prior silence-nudge replies and puts this turn's note (BM steer or SIZE_NOTE/GOODBYE) right after
        the caller's line, on a copy: neither change stays in history, and trailing-slot placement preserves KV prefix
        caching on both vLLM and serve/mlx/mlxserve.py."""
        copied = False
        if self.nudge_ids:
            chat_ctx = chat_ctx.copy()
            chat_ctx.items[:] = [i for i in chat_ctx.items if getattr(i, "id", None) not in self.nudge_ids]
            copied = True
        items = chat_ctx.items
        users = [i for i, item in enumerate(items) if getattr(item, "role", None) == "user"]
        if users and not any(getattr(item, "role", None) == "system" for item in items[users[-1] + 1:]):
            caller_text = items[users[-1]].text_content
            note = None
            goodbye_verdict = None
            if self.cfg["GOODBYE_NOTE"]:
                if self.farewell_guard is not None and self.cfg.get("EARLY_FAREWELL_GUARD", True):
                    goodbye_verdict = self.farewell_guard.evaluate(caller_text or "", caller_turns=len(users))
                elif BYE.search(caller_text or ""):
                    goodbye_verdict = "allow"

            if goodbye_verdict == "allow":
                note = GOODBYE
                if self.laugh_budget is not None:
                    self.laugh_budget.set_turn_context(caller_text=caller_text, closing_or_procedural=True)
            elif goodbye_verdict == "confirm":
                note = GOODBYE_CONFIRM
                if self.laugh_budget is not None:
                    self.laugh_budget.set_turn_context(caller_text=caller_text, closing_or_procedural=True)
            elif self.bm_client is not None:
                self.bm_client.speculate_from_ctx(chat_ctx, allow_supersede=True)
                outcome, rec = await self.bm_client.resolve_turn_steer(chat_ctx)
                if self.laugh_budget is not None:
                    self.laugh_budget.set_turn_context(
                        caller_text=caller_text,
                        move=outcome.move,
                        top_tone=outcome.top_tone,
                        friction_override=outcome.friction_override,
                    )
                if outcome.steer is not None:
                    note = format_ephemeral_instruction(outcome.steer)  # defers SIZE_NOTE on steered turns
                elif self.cfg["SIZE_NOTE"]:
                    note = size_note(caller_text, f"{self.room}-{len(users)}")
                self.bm_client.log_turn(rec)
            else:
                if self.laugh_budget is not None:
                    self.laugh_budget.set_turn_context(caller_text=caller_text)
                note = turn_note(
                    caller_text,
                    f"{self.room}-{len(users)}",
                    self.cfg,
                    farewell_guard=self.farewell_guard,
                    caller_turns=len(users),
                )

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
    turn_handling = make_turn_handling(CFG)
    laugh_budget = LaughBudget() if CFG["LAUGH_BUDGET"] else None
    farewell_guard = FarewellGuard() if CFG["EARLY_FAREWELL_GUARD"] else None
    bm_client = CascadeBmClient.from_config(
        ctx.room.name,
        CFG,
        shares_local_mlx=bm_shares_local_mlx(CFG),
        inline_wait_explicit=bool((os.environ.get("BM_INLINE_WAIT_S") or "").strip()),
    )
    if bm_client is not None:
        bm_client.warmup()
        ctx.add_shutdown_callback(bm_client.aclose)

    session = AgentSession(
        stt=make_stt(CFG),
        llm=make_llm(CFG),
        tts=make_tts({**CFG, "TTS_VOICE": voice} if voice else CFG),
        tts_text_transforms=make_tts_transforms(CFG, laugh_budget=laugh_budget),
        vad=ctx.proc.userdata["vad"],
        turn_handling=turn_handling,
        # the caller counts as "away" after this much quiet on both sides: that is when a silence prompt is asked for
        user_away_timeout=CFG["SILENCE_NUDGE_S"] or None,
    )
    said = {"n": 0, "heard": False, "nudge_ids": set()}
    prompt = system_prompt(caller.metadata[:MAX_PROMPT], CFG)  # the page's prompt rides in the caller's token
    log.info("prompt: %d characters (%d from the caller); voice %s", len(prompt), len(caller.metadata), voice or "default")
    call_agent = Call(
        ctx.room.name,
        prompt,
        said["nudge_ids"],
        bm_client=bm_client,
        turn_detector=turn_handling["turn_detection"],
        laugh_budget=laugh_budget,
        farewell_guard=farewell_guard,
        streaming_stt=is_streaming_stt(CFG),
        cfg=CFG,
    )

    @session.on("user_input_transcribed")
    def _on_transcript(ev):
        text = (getattr(ev, "transcript", "") or "").strip()
        is_final = bool(getattr(ev, "is_final", False))
        if is_final and text:
            said["heard"] = True
            said["n"] = 0
        if bm_client is not None and text:
            if is_final:
                bm_client.speculate_transcript(text, base_ctx=getattr(call_agent, "chat_ctx", None))
            else:
                bm_client.speculate_interim(text, base_ctx=getattr(call_agent, "chat_ctx", None))

    @session.on("agent_state_changed")
    def _on_agent_state(ev):
        if bm_client is not None:
            bm_client.on_agent_state_changed(getattr(ev, "old_state", None), getattr(ev, "new_state", None))

    @session.on("user_state_changed")
    def _on_user(ev):
        if ev.new_state == "speaking":
            said["n"] = 0
        elif ev.new_state == "away":
            # 1 s after the goodbye has played, so its tail reaches the caller; deleting the room ends the call on the page too
            nudge(session, said, log, hang_up=lambda: asyncio.get_running_loop().call_later(1.0, ctx.delete_room))

    await session.start(agent=call_agent, room=ctx.room)
    install_background_gate(session, CFG, ctx=ctx)
    if CFG["HELLO_NOTE"]:
        session.generate_reply(instructions=HELLO)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
