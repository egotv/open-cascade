"""Agent wiring tests: STT_LANGUAGE forwarding, pre-TTS sanitizer transforms, and silence-nudge chat_ctx isolation."""
import asyncio, os
from types import SimpleNamespace

os.environ.update(STT_PROVIDER="local", TTS_PROVIDER="local")
import agent
from kit.helpers import SPOKEN, SPOKEN_DRAMA3, config, plan, system_prompt, use_drama3_stage_tags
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
    cartesia_off_cfg = config({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k", "TTS_STAGE_TAGS": "0"})
    cartesia_on_cfg = config({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k", "TTS_STAGE_TAGS": "1"})
    local_cfg = config({"TTS_PROVIDER": "local"})
    drama3_cfg = config({"TTS_PROVIDER": "local", "TTS_MODEL": "drama3"})
    drama3_off_cfg = config({"TTS_PROVIDER": "local", "TTS_MODEL": "drama3", "TTS_STAGE_TAGS": "0"})
    stage_on_cfg = config({"TTS_PROVIDER": "local", "TTS_MODEL": "breeze", "TTS_STAGE_TAGS": "1"})
    assert asyncio.run(run(cartesia_cfg)) == "Oh hey [laughter]!"
    assert asyncio.run(run(cartesia_off_cfg)) == "Oh hey [laughter]!"
    assert asyncio.run(run(cartesia_on_cfg)) == "Oh [laughs] hey [laughs]!"
    assert asyncio.run(run(local_cfg)) == "Oh hey!"
    assert asyncio.run(run(drama3_cfg)) == "Oh [laughs] hey [laughs]!"
    assert asyncio.run(run(drama3_off_cfg)) == "Oh hey!"
    assert asyncio.run(run(stage_on_cfg)) == "Oh [laughs] hey [laughs]!"

    # Prompt and pre-TTS sanitizer follow the exact same use_drama3_stage_tags(cfg) switch
    for cfg, want_drama3 in (
        (cartesia_cfg, False),
        (cartesia_off_cfg, False),
        (cartesia_on_cfg, True),
        (local_cfg, False),
        (drama3_cfg, True),
        (drama3_off_cfg, False),
        (stage_on_cfg, True),
    ):
        assert use_drama3_stage_tags(cfg) is want_drama3
        prompt = system_prompt("Persona", cfg)
        rendered = asyncio.run(run(cfg))
        if want_drama3:
            assert SPOKEN_DRAMA3 in prompt and "[laughs]" in rendered
        else:
            assert SPOKEN in prompt and "[laughs]" not in rendered


def test_plan_auto_exported_drama3_enables_stage_tags_and_prompt():
    cases = (
        ("mlx", 96, 0, 1),
        ("cuda", 0, 141, 1),
        ("cuda", 0, 80, 2),
    )
    for engine, mem_gb, gpu_gb, gpu_count in cases:
        env = {}
        _, _, exports, stop = plan(env, engine, mem_gb, gpu_gb, 500, lambda r: False, gpu_count=gpu_count)
        assert stop is None and "TTS_MODEL" in exports
        cfg = config({**env, **exports})
        assert use_drama3_stage_tags(cfg) is True
        assert SPOKEN_DRAMA3 in system_prompt("Persona", cfg)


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


def test_make_llm_sets_model_max_tokens_and_stop_tokens_without_changing_speech_section():
    from livekit.agents import NOT_GIVEN

    # Default config: MODEL_MAX_TOKENS=256, SPEECH_SECTION stays False (0), clean stop tokens applied.
    cfg = config({})
    assert cfg["MODEL_MAX_TOKENS"] == 256
    assert cfg["SPEECH_SECTION"] is False
    model = agent.make_llm(cfg)
    assert model._opts.max_completion_tokens == 256
    assert model._opts.extra_body["max_tokens"] == 256
    assert model._opts.extra_body["stop"] == ["<turn|>"]
    assert model._opts.extra_body["stop_token_ids"] == [1, 106]
    # Original cfg["MODEL_EXTRA_BODY"] is never mutated.
    assert cfg["MODEL_EXTRA_BODY"] == {"chat_template_kwargs": {"enable_thinking": False}}

    # Env override: custom MODEL_MAX_TOKENS.
    cfg_custom = config({"MODEL_MAX_TOKENS": "128"})
    model_custom = agent.make_llm(cfg_custom)
    assert model_custom._opts.max_completion_tokens == 128
    assert model_custom._opts.extra_body["max_tokens"] == 128

    # MODEL_MAX_TOKENS=0 disables the cap cleanly while keeping stop tokens.
    cfg_uncapped = config({"MODEL_MAX_TOKENS": "0"})
    model_uncapped = agent.make_llm(cfg_uncapped)
    assert model_uncapped._opts.max_completion_tokens is NOT_GIVEN
    assert "max_tokens" not in model_uncapped._opts.extra_body
    assert model_uncapped._opts.extra_body["stop"] == ["<turn|>"]

    # Hosted OpenAI API omits vLLM-only stop_token_ids / duplicate max_tokens while keeping max_completion_tokens & stop.
    cfg_oa = config({
        "MODEL_BASE_URL": "https://api.openai.com/v1",
        "MODEL_API_KEY": "sk-test",
        "MODEL_EXTRA_BODY": "{}",
    })
    model_oa = agent.make_llm(cfg_oa)
    assert model_oa._opts.max_completion_tokens == 256
    assert "max_tokens" not in model_oa._opts.extra_body
    assert "stop_token_ids" not in model_oa._opts.extra_body
    assert model_oa._opts.extra_body["stop"] == ["<turn|>"]

    # End-to-end chat() dispatch forwards max_completion_tokens and extra_body to completions.create.
    seen_kwargs = []

    class _EmptyStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            return None

    async def fake_create(**kwargs):
        seen_kwargs.append(kwargs)
        return _EmptyStream()

    async def send_once():
        wired = agent.make_llm(cfg)
        wired._client.chat.completions.create = fake_create
        try:
            chat_ctx = llm.ChatContext([llm.ChatMessage(role="user", content=["Hey there"])])
            async with wired.chat(chat_ctx=chat_ctx) as stream:
                async for _ in stream:
                    pass
        finally:
            await wired.aclose()

    asyncio.run(send_once())
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["max_completion_tokens"] == 256
    assert seen_kwargs[0]["extra_body"]["max_tokens"] == 256
    assert seen_kwargs[0]["extra_body"]["stop"] == ["<turn|>"]
    assert seen_kwargs[0]["extra_body"]["stop_token_ids"] == [1, 106]
