# Ori Mentor Service

A separate, temporary Qwen inference service for Ori training support. It is deliberately not part of the Ori production runtime and is not yet connected to Ori's training loop.

## Initial model choice

- Model: `Qwen/Qwen3.5-0.8B`
- Quantization: `Q2_K` GGUF from `gguf/Qwen3.5-0.8B-GGUF`
- Runtime: `llama.cpp` server image `server-b13642`
- License of the source Qwen model: Apache-2.0
- Context: 512 tokens
- Output default: 160 tokens
- Concurrency: one slot / one request at a time
- Service plan: Render Free only for the initial feasibility test

The model is aggressively quantized to fit a 512 MB service as a test. Its output quality is not assumed to be sufficient. The 0.8B model's Q2_K file is roughly 430 MB, so startup and inference memory are tight. If the service is killed for memory, do not keep retrying or silently switch to a paid plan.

## Deployment

Create a Render Web Service from this repository with:

- Root directory: `mentor_service`
- Runtime: Docker
- Plan: Free
- Region: Ohio
- Health check: `/health`
- Environment variable: `LLAMA_API_KEY` set to a high-entropy secret

The model file is downloaded during the Docker build and baked into the image. Render's runtime filesystem is not used for persistent model storage. The container exposes port 10000.

## API

- `GET /health`: readiness check; returns 200 only after the model is loaded.
- `POST /v1/chat/completions`: OpenAI-compatible chat endpoint. Requires `Authorization: Bearer <LLAMA_API_KEY>`.
- Model alias: `ori-mentor`.

The built-in web UI is disabled. No shell, filesystem, browser, MCP, or agent tools are enabled. Do not expose the API key in a browser app or public repository.

## Ori integration

`client.py` is an advisory-only client example. It expects:

- `ORI_MENTOR_BASE_URL=https://<service>.onrender.com/v1`
- `ORI_MENTOR_API_KEY=<same secret as LLAMA_API_KEY>`

It is intentionally not wired into Ori's production training path yet. Mentor output must be independently reviewed and tested. It must not write training files, alter weights, promote checkpoints, or bypass Ori's existing quality gate.

## Validation gates

1. Docker build succeeds and model file size check passes.
2. Render service starts and `/health` returns 200.
3. A valid API key can call the chat endpoint; missing or incorrect keys are rejected.
4. Render memory metrics remain below the 512 MB ceiling during multiple test requests.
5. The six hand-written cases in `benchmark.jsonl` receive useful and factually sound feedback.
6. Ori's existing training quality gate remains the only authority for accepting a candidate model.

If any gate fails, keep the mentor disconnected. Do not disable Ori's quality checks to make the experiment pass.

## Render Free limitations

Free services have 512 MB RAM, ephemeral runtime filesystems, and spin down after 15 minutes of inactivity. A sleeping service can take about a minute to wake. This makes the service suitable only for a bounded experiment, not a reliable always-on production dependency.
