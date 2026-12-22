import os
import unittest
from unittest.mock import patch

from tensorflow_core.voice_client import (
    build_voice_payload,
    voice_service_configured,
)


class VoiceClientTests(unittest.TestCase):
    def test_voice_service_requires_both_url_and_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(voice_service_configured())
            os.environ["ORI_TTS_URL"] = "https://voice.example/speak"
            self.assertFalse(voice_service_configured())
            os.environ["ORI_TTS_API_KEY"] = "test-secret"
            self.assertTrue(voice_service_configured())

    def test_voice_payload_uses_explicit_reference_transcript(self):
        with patch.dict(os.environ, {"ORI_TTS_REFERENCE_TEXT": "configured transcript"}):
            payload = build_voice_payload("  Hello from Ori  ", " words in the recording ")
        self.assertEqual(
            payload,
            {"text": "Hello from Ori", "reference_text": "words in the recording"},
        )

    def test_voice_payload_uses_configured_transcript(self):
        with patch.dict(os.environ, {"ORI_TTS_REFERENCE_TEXT": "exact reference words"}):
            self.assertEqual(
                build_voice_payload("Hello"),
                {"text": "Hello", "reference_text": "exact reference words"},
            )

    def test_voice_payload_rejects_missing_reference_transcript(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "exact transcript"):
                build_voice_payload("Hello")

    def test_voice_payload_rejects_blank_and_oversized_text(self):
        with patch.dict(os.environ, {"ORI_TTS_REFERENCE_TEXT": "reference words"}):
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                build_voice_payload("   ")
            with self.assertRaisesRegex(ValueError, "3000 characters"):
                build_voice_payload("x" * 3001)


if __name__ == "__main__":
    unittest.main()
