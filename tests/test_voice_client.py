import pytest

from tensorflow_core.voice_client import (
    build_voice_payload,
    voice_service_configured,
)


def test_voice_service_requires_both_url_and_api_key(monkeypatch):
    monkeypatch.delenv("ORI_TTS_URL", raising=False)
    monkeypatch.delenv("ORI_TTS_API_KEY", raising=False)
    assert not voice_service_configured()

    monkeypatch.setenv("ORI_TTS_URL", "https://voice.example/speak")
    assert not voice_service_configured()

    monkeypatch.setenv("ORI_TTS_API_KEY", "test-secret")
    assert voice_service_configured()


def test_voice_payload_uses_explicit_reference_transcript(monkeypatch):
    monkeypatch.setenv("ORI_TTS_REFERENCE_TEXT", "configured transcript")
    payload = build_voice_payload("  Hello from Ori  ", " words in the recording ")
    assert payload == {
        "text": "Hello from Ori",
        "reference_text": "words in the recording",
    }


def test_voice_payload_uses_configured_transcript(monkeypatch):
    monkeypatch.setenv("ORI_TTS_REFERENCE_TEXT", "exact reference words")
    assert build_voice_payload("Hello") == {
        "text": "Hello",
        "reference_text": "exact reference words",
    }


def test_voice_payload_rejects_missing_reference_transcript(monkeypatch):
    monkeypatch.delenv("ORI_TTS_REFERENCE_TEXT", raising=False)
    with pytest.raises(ValueError, match="exact transcript"):
        build_voice_payload("Hello")


def test_voice_payload_rejects_blank_and_oversized_text(monkeypatch):
    monkeypatch.setenv("ORI_TTS_REFERENCE_TEXT", "reference words")
    with pytest.raises(ValueError, match="must not be empty"):
        build_voice_payload("   ")
    with pytest.raises(ValueError, match="3000 characters"):
        build_voice_payload("x" * 3001)
