"""Deterministic Core-level responses for standalone greetings.

This module deliberately has no TensorFlow dependency. It only handles exact,
greeting-only inputs; messages that contain a real request continue to Ori Small.
"""

from __future__ import annotations

import re


_RESPONSES = {
    "hi ori good evening": "Good evening! I'm here and ready to help. What would you like to work on tonight?",
    "hello ori good evening": "Good evening! I'm here and ready to help. What would you like to work on tonight?",
    "hey ori good evening": "Good evening! I'm here and ready to help. What would you like to work on tonight?",
    "good evening ori": "Good evening! I'm here and ready to help. What would you like to work on tonight?",
    "good evening": "Good evening! I'm here and ready to help. What would you like to work on tonight?",
    "evening ori": "Good evening! I'm here and ready to help. What would you like to work on tonight?",
    "hi ori": "Hi! I'm here and ready to help. What are we working on?",
    "hello ori": "Hello! What can I help you with?",
    "hey ori": "Hey! I'm ready to help. What's up?",
    "hey ori whats up": "Hey! I'm ready to help. What's up?",
    "good morning": "Good morning! What can I help you with today?",
    "good morning ori": "Good morning! What can I help you with today?",
    "hi ori good morning": "Good morning! What can I help you with today?",
    "hello ori good morning": "Good morning! What can I help you with today?",
    "good afternoon": "Good afternoon! What would you like to work on?",
    "good afternoon ori": "Good afternoon! What would you like to work on?",
    "hi ori good afternoon": "Good afternoon! What would you like to work on?",
    "hello ori good afternoon": "Good afternoon! What would you like to work on?",
}


def greeting_response_for(text: str) -> str | None:
    """Return an exact greeting response, or None when the user asks for a task."""
    if not isinstance(text, str):
        return None
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
    return _RESPONSES.get(normalized)
