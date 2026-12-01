FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
# fetch any model files the installed LiveKit plugins need, at build time
RUN uv run --no-dev python -m livekit.agents download-files
COPY . .
CMD ["uv", "run", "--no-dev", "agent.py", "start"]
