"""mlx_lm.server (mlx-lm 0.32.2, MIT License, Copyright (c) 2023 Apple Inc.) with its prompt cache patched for calls.
usage: python mlxserve.py <mlx_lm.server args>      (see start.sh)

1. Cache the system prompt as its own segment even when the last message is not a user message. Gemma 4's sliding-window
   layers use RotatingKVCache, which cannot be rewound past 1,024 tokens, so a cache entry is reused only if it is an exact
   prefix of the new prompt. mlx-lm stores such a prefix only when messages[-1] is "user"; a call request ends with a
   system note (the reply-length note), so without this every turn re-reads the whole prompt.
2. The system segment ends after the FIRST system message. The hello request is [prompt, hello note]; stock mlx-lm stored
   both as one prefix, which no later turn shares.
3. A segment also ends after the last user message, before the note that follows it. The note is not in the next turn's
   prompt (the reply sits there), so the prompt up to the caller's line is what the next turn can reuse; without it a call
   past 1,024 tokens re-reads its whole history every turn.
4. The store evicts finished replies first, then turns, the system prompt last, and a stored system segment is not dropped
   when a longer entry that starts with it is stored.
Memory: MLX keeps freed buffers in a cache whose default limit is most of the machine's memory; capped at 2 GB here.

mlx-lm notice (the patches edit mlx_lm.server's own source at run time):
MIT License

Copyright (c) 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""
import inspect, sys, textwrap
import mlx.core as mx
import mlx_lm.server as s

mx.set_cache_limit(2 * 1024**3)

src = textwrap.dedent(inspect.getsource(s.ResponseGenerator._tokenize))
old = 'if messages[-1]["role"] != "user" or vision is not None:'
assert src.count(old) == 1, "mlx-lm changed; re-check this patch"  # source patch pinned to mlx-lm 0.32.2
ns = {}
old2 = "num_system += 1"
assert src.count(old2) == 1, "mlx-lm changed; re-check this patch"
old3 = "    # Finalize the segments and return\n"
assert src.count(old3) == 1, "mlx-lm changed; re-check this patch"
new3 = """    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    if 0 <= last_user < len(messages) - 1:
        hist = tokenizer.apply_chat_template(messages[:last_user + 1], add_generation_prompt=False, **template_kwargs)
        hist_end = next((i for i, (a, b) in enumerate(zip(hist, prompt)) if a != b), min(len(hist), len(prompt)))
        if sys_end < hist_end < tail_start:
            tail_start = hist_end
""" + old3
exec(compile(src.replace(old, "if vision is not None:").replace(old2, "num_system = 1; break").replace(old3, new3), s.__file__, "exec"), s.__dict__, ns)
s.ResponseGenerator._tokenize = ns["_tokenize"]


def _pop(self):  # evict replies first, then turns, the system prompt last (stock: round-robin by count)
    for kind in ("assistant", "user", "system"):
        if self._lrus[kind]:
            return self._lrus[kind].popleft()


def _keep_system(self, model, tokens):  # the stored prefixes mlx-lm drops, minus the system segment, which stays stored
    out, current = [], self._trie[model]
    for i, tok in enumerate(tokens):
        v = current.get("__value__")
        if v is not None and v.cache_type != "system":
            out.append((i, current.pop("__value__")))
        current = current[tok]
    return out


s.LRUPromptCache.CacheOrder.pop = _pop
sys.modules[s.LRUPromptCache.__module__].PromptTrie.pop_prefixes = _keep_system
if __name__ == "__main__":
    s.main()
