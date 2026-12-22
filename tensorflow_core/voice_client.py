"""Authenticated standard-library HTTP client for Ori's optional F5-TTS service."""

from __future__ import annotations

import asyncio
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)


MAX_VOICE_TEXT_CHARS = 3000
MAX_AUDIO_BYTES = 40 * 1024 * 1024


class VoiceServiceNotConfigured(RuntimeError):
    """Raised when the optional remote voice service has no URL or key."""


class VoiceServiceError(RuntimeError):
    """Raised when the remote speech service fails or returns invalid audio."""


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        # Do not forward the voice-service bearer token to a redirected host.
        return None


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


def _post_voice_request(endpoint: str, api_key: str, payload: dict[str, str]) -> bytes:
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "audio/wav",
        },
        method="POST",
    )
    opener = build_opener(_RejectRedirects())

    try:
        with opener.open(request, timeout=900) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            if "audio/wav" not in content_type and "audio/x-wav" not in content_type:
                raise VoiceServiceError("voice service did not return audio/wav")

            audio = bytearray()
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                if len(audio) + len(chunk) > MAX_AUDIO_BYTES:
                    raise VoiceServiceError("voice response exceeded the 40 MiB limit")
                audio.extend(chunk)
    except HTTPError as exc:
        raise VoiceServiceError(f"voice service returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise VoiceServiceError("voice service could not be reached or timed out") from exc

    result = bytes(audio)
    if len(result) < 12 or result[:4] != b"RIFF" or result[8:12] != b"WAVE":
        raise VoiceServiceError("voice service returned an invalid WAV file")
    return result


async def request_voice_audio(
    text: str,
    reference_text: str | None = None,
) -> bytes:
    """Call the separate voice service without blocking the FastAPI event loop."""
    endpoint = os.getenv("ORI_TTS_URL", "").strip()
    api_key = os.getenv("ORI_TTS_API_KEY", "").strip()
    if not endpoint or not api_key:
        raise VoiceServiceNotConfigured(
            "Set ORI_TTS_URL and ORI_TTS_API_KEY to enable Ori Voice."
        )
    if not endpoint.startswith(("https://", "http://")):
        raise VoiceServiceNotConfigured("ORI_TTS_URL must be an HTTP or HTTPS URL.")

    payload = build_voice_payload(text, reference_text)
    return await asyncio.to_thread(
        _post_voice_request,
        endpoint,
        api_key,
        payload,
    )
