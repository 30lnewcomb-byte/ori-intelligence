# Ori Mentor Service

A separate, temporary Qwen inference service for bounded, explicitly enabled Ori training reviews. It is not part of Ori's production runtime and has no direct access to training data, checkpoints, files, or tools.

## Initial model choice

- Model: `Qwen/Qwen3.5-0.8B`
- Quantization: `IQ2_S` GGUF from `Majipa/Qwen3.5-0.8B-GGUF`
- Runtime: `llama.cpp` server image `server-b13642`
- License of the source Qwen model: Apache-2.0
- Context: 384 tokens
- Output default: 48 tokens
- Concurrency: one slot / one request at a time
- Service plan: Render Free only for the initial feasibility test

The model is aggressively quantized to fit the 512 MiB service. The previous Q2_K image used a roughly 410 MiB model file and was OOM-killed during a sequence of long review requests. The current IQ2_S file is roughly 356 MiB; the server now uses a 384-token context, 48-token output limit, and smaller batches. Quality must be checked against the six hand-written cases before Ori is allowed to call Mentor. If this build still exceeds the memory ceiling, keep Mentor disconnected rather than retrying the old image or silently switching to a paid plan.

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

The Ori Intelligence training pipeline now has an **opt-in, advisory-only** bridge in `tensorflow_core/mentor_review.py`. It is called after Ori Small's candidate evaluation and reviews only a bounded number of the weakest candidate answers. Feedback is stored in the fine-tuning summary report so a human can use it to prepare future curated data.

Configure these environment variables on the **Ori Intelligence** Render service:

- `ORI_MENTOR_BASE_URL=https://ori-mentor.onrender.com/v1`
- `ORI_MENTOR_API_KEY=<same secret as LLAMA_API_KEY>`
- `ORI_MENTOR_ENABLED=false` (default; keep disabled until live inference and quality checks pass)
- `ORI_MENTOR_MAX_REVIEWS=4` (bounded to 1–8)

The mentor bridge does not run during normal chat requests. It runs only inside a fine-tuning job when explicitly enabled. It does not add mentor text to training tensors or curated datasets, alter weights, promote checkpoints, or affect the existing acceptance gate. Mentor errors are recorded in the report and do not fail the training job.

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
