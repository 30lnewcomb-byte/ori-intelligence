# Ori Voice Integration

Ori Voice is a separate F5-TTS service. Keep it separate from the TensorFlow
runtime: the F5-TTS package uses a PyTorch stack and may require substantial
memory and CPU/GPU time, especially on the first request.

## Request path

```text
Ori client
  -> Ori Intelligence POST /v1/voice/speak (Ori API bearer key)
  -> Ori Voice POST /speak (voice-service bearer key)
  -> F5-TTS + reference.wav
  <- audio/wav
```

Ori Intelligence does not download F5-TTS weights or load them into its process.
It proxies the audio response and records aggregate latency/error counts under
the `ori-voice` profile. Model status `configured` means endpoint and key are
present; it does not mean the remote host has passed a health check.

## Configure the two services

On the Ori Voice host, set these secrets/configuration values:

- `ORI_VOICE_API_KEY`: a strong random secret.
- `ORI_VOICE_REFERENCE_TEXT`: the exact spoken transcript in `reference.wav`.
- `ORI_TTS_DEVICE`: `cpu` by default, or `cuda` on a CUDA-compatible host.

The Voice server rejects unauthenticated speech requests. It requires a matching
reference transcript, allocates a unique temporary output directory per request,
and serializes generation to prevent overlapping F5-TTS jobs from fighting over
RAM or overwriting one another's WAV output.

On the Ori Intelligence host, configure:

- `ORI_TTS_URL`: full URL ending in `/speak`.
- `ORI_TTS_API_KEY`: same secret as `ORI_VOICE_API_KEY`.
- `ORI_TTS_REFERENCE_TEXT`: same exact transcript, used as the default text
  paired with the reference clip. It can instead be sent per request.

Do not place secrets in source code, Git, frontend bundles, or logs. Prefer HTTPS
for any request that crosses a machine or network boundary. Keep the voice
service behind a trusted network route and do not expose it directly without
TLS and access controls.

## Call the route

Send an authenticated request to Ori Intelligence:

```http
POST /v1/voice/speak
Authorization: Bearer <ORI_INTELLIGENCE_API_KEY>
Content-Type: application/json

{"text":"Hello from Ori"}
```

The response is a WAV attachment. You may optionally include
`reference_text` in the request if a particular generation needs a different
transcript. Text and transcript are each limited to 3,000 characters; audio
responses are capped at 40 MiB. Redirects are disabled so the bearer key is not
forwarded to another host.

## Current readiness

The adapter is optional and disabled until `ORI_TTS_URL` and
`ORI_TTS_API_KEY` are configured. No Render environment variables or
deployments are changed by adding this code. The first F5-TTS request still
needs to download its base model weights unless the voice host has them cached.

The voice repository currently includes a reference WAV. If that recording is
personal, move it to a private storage location and ensure public Git history
does not expose it before production use. Use the voice only with the owner's
permission and disclose synthetic speech where appropriate.
