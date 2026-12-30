# Isolated, text-only Qwen mentor.
# The model is baked into the image so Render's ephemeral filesystem is not
# used as model storage and cold starts do not download weights at runtime.

FROM debian:bookworm-slim AS model-download
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /models \
    && curl --fail --location --retry 5 --retry-all-errors --connect-timeout 20 \
      "https://huggingface.co/Majipa/Qwen3.5-0.8B-GGUF/resolve/2fc06364715b967f1860aea9cf38778875588b17/Qwen3.5-0.8B-IQ2_S.gguf" \
      --output /models/ori-mentor.gguf \
    && test "$(stat -c '%s' /models/ori-mentor.gguf)" -ge 350000000

# Pinned llama.cpp image includes Qwen3.5 GGUF support.
FROM ghcr.io/ggml-org/llama.cpp:server-b13642
COPY --from=model-download /models/ori-mentor.gguf /models/ori-mentor.gguf

EXPOSE 10000

# Render Free has 512 MB RAM. This deliberately starts with a small context,
# one request slot, one CPU thread, small batches, and no built-in web UI.
# The required LLAMA_API_KEY environment variable enables bearer-token auth.
CMD ["-m", "/models/ori-mentor.gguf", "--alias", "ori-mentor", "--host", "0.0.0.0", "--port", "10000", "--ctx-size", "384", "--n-predict", "48", "--threads", "1", "--threads-http", "1", "--batch-size", "8", "--ubatch-size", "8", "--parallel", "1", "--jinja", "--reasoning", "off", "--reasoning-budget", "0", "--no-webui", "--no-warmup", "--no-cache-prompt"]
