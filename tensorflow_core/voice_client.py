"""Authenticated HTTP client for Ori's optional F5-TTS speech service."""

from __future__ import annotations

import os

import httpx


MAX_VOICE_TEXT_CHARS = 3000
MAX_AUDIO_BYTES = 40 * 1024 * 1024


class VoiceServiceNotConfigured(RuntimeError):
    """Raised when the optional remote voice service has no URL or key."""


class VoiceServiceError(RuntimeError):
    """Raised when the remote speech service fails or returns invalid audio."""


def voice_service_configured() -> bool:
    """Report configuration only; this does not imply the remote service is online."""
    return bool(
        os.getenv("ORI_TTS_URL", "").strip()
        and os.getenv("ORI_TTS_API_KEY", "").strip()
    )


def build_voice_payload(
    text: str,
    reference_text: str | None = None,
) -> dict[str, str]:
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("text must not be empty")
    if len(clean_text) > MAX_VOICE_TEXT_CHARS:
        raise ValueError("text must be 3000 characters or fewer")

    transcript = (reference_text or os.getenv("ORI_TTS_REFERENCE_TEXT", "")).strip()
    if not transcript:
        raise ValueError(
            "The exact transcript for Ori Voice's reference audio is required. "
            "Supply reference_text or configure ORI_TTS_REFERENCE_TEXT."
        )
    if len(transcript) > MAX_VOICE_TEXT_CHARS:
        raise ValueError("reference_text must be 3000 characters or fewer")

    return {"text": clean_text, "reference_text": transcript}


async def request_voice_audio(
    text: str,
    reference_text: str | None = None,
) -> bytes:
    """Call the separate voice service and return a bounded WAV payload."""
    endpoint = os.getenv("ORI_TTS_URL", "").strip()
    api_key = os.getenv("ORI_TTS_API_KEY", "").strip()
    if not endpoint or not api_key:
        raise VoiceServiceNotConfigured(
            "Set ORI_TTS_URL and ORI_TTS_API_KEY to enable Ori Voice."
        )
    if not endpoint.startswith(("https://", "http://")):
        raise VoiceServiceNotConfigured("ORI_TTS_URL must be an HTTP or HTTPS URL.")

    payload = build_voice_payload(text, reference_text)
    headers = {"Authorization": f"Bearer {api_key}"}
    timeout = httpx.Timeout(900.0, connect=15.0)

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
        ) as client:
            async with client.stream(
                "POST",
                endpoint,
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    raise VoiceServiceError(
                        f"voice service returned HTTP {response.status_code}"
                    )
                content_type = response.headers.get("content-type", "").lower()
                if "audio/wav" not in content_type and "audio/x-wav" not in content_type:
                    raise VoiceServiceError("voice service did not return audio/wav")

                chunks: list[bytes] = []
                total_bytes = 0
                async for chunk in response.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > MAX_AUDIO_BYTES:
                        raise VoiceServiceError("voice response exceeded the 40 MiB limit")
                    chunks.append(chunk)
    except VoiceServiceError:
        raise
    except httpx.TimeoutException as exc:
        raise VoiceServiceError("voice service request timed out") from exc
    except httpx.HTTPError as exc:
        raise VoiceServiceError("voice service could not be reached") from exc

    audio = b"".join(chunks)
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise VoiceServiceError("voice service returned an invalid WAV file")
    return audio
