"""Agent wiring tests: STT_LANGUAGE forwarding, pre-TTS sanitizer transforms, and silence-nudge chat_ctx isolation."""
import asyncio, os
from types import SimpleNamespace

os.environ.update(STT_PROVIDER="local", TTS_PROVIDER="local")
import agent
from kit.helpers import config
from livekit.agents import Agent, llm
from livekit.agents.voice.generation import _apply_text_transforms


def test_make_stt_language_forwarding(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    dg_default = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k"}))
    dg_multi = agent.make_stt(config({"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "k", "STT_LANGUAGE": "multi"}))
    assert dg_default._opts.language == "en-US" and dg_multi._opts.language == "multi"

    oa_default = agent.make_stt(config({"STT_PROVIDER": "openai", "OPENAI_API_KEY": "k"}))
    oa_es = agent.make_stt(config({"STT_PROVIDER": "openai", "OPENAI_API_KEY": "k", "STT_LANGUAGE": "es"}))
    oa_auto = agent.make_stt(config({"STT_PROVIDER": "openai", "OPENAI_API_KEY": "k", "STT_LANGUAGE": "auto"}))
    assert oa_default._opts.languages == ["en"] and not oa_default._opts.detect_language
    assert oa_es._opts.languages == ["es"] and not oa_es._opts.detect_language
    assert oa_auto._opts.languages == [] and oa_auto._opts.detect_language


def test_tts_transforms_strip_leaks_and_keep_cartesia_laughter_only():
    chunks = ["<think>secret", " plan</think>Oh ", "[laugh]", " *sighs* ", "**hey** ", "[laughter] ", "😀!"]

    async def run(cfg):
        async def source():
            for c in chunks:
                yield c
        out = []
        async for piece in _apply_text_transforms(source(), agent.make_tts_transforms(cfg)):
            out.append(piece)
        return "".join(out)

    cartesia_cfg = config({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"})
    local_cfg = config({"TTS_PROVIDER": "local"})
    assert asyncio.run(run(cartesia_cfg)) == "Oh hey [laughter]!"
    assert asyncio.run(run(local_cfg)) == "Oh hey!"


def test_llm_node_drops_prior_silence_nudge_messages(monkeypatch):
    seen = []

    def fake_default_llm_node(self, chat_ctx, tools, model_settings):
        seen.append([(m.id, m.role, m.text_content) for m in chat_ctx.items])
        return "ok"

    monkeypatch.setattr(Agent.default, "llm_node", staticmethod(fake_default_llm_node))
    ctx = llm.ChatContext([
        llm.ChatMessage(id="sys-0", role="system", content=["You are Mika."]),
        llm.ChatMessage(id="u-1", role="user", content=["Hello"]),
        llm.ChatMessage(id="a-1", role="assistant", content=["Hey there!"]),
        llm.ChatMessage(id="nudge-1", role="assistant", content=["Still there?"]),
        llm.ChatMessage(id="u-2", role="user", content=["Can you hear me?"]),
    ])
    call = agent.Call("room-1", "You are Mika.", nudge_ids={"nudge-1"})
    assert asyncio.run(call.llm_node(ctx, [], SimpleNamespace())) == "ok"
    ids = [item[0] for item in seen[0]]
    assert "nudge-1" not in ids and "a-1" in ids and "u-2" in ids
    assert any(item.id == "nudge-1" for item in ctx.items)  # original ctx untouched
