"""Isolated API runtime for the independently checkpointed Ori Small B model."""
from __future__ import annotations

import hmac
import json
import logging
import os
from pathlib import Path
from threading import Lock, Thread
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

APP_VERSION = "0.1.0"
MODEL_DIR = Path(os.getenv("ORI_LM_DIR", "artifacts/ori-small-b"))
API_KEY = os.getenv("ORI_INTELLIGENCE_API_KEY", "").strip()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("ori-small-b")

app = FastAPI(title="Ori Small B Worker", version=APP_VERSION)

tf: Any | None = None
MODEL: Any | None = None
TOKENIZER: Any | None = None
BUILD_PROMPT: Any | None = None
USABLE_CHECK: Any | None = None
LOAD_ERROR: str | None = None
LOAD_STARTED = False
LOAD_LOCK = Lock()


class ChatMessage(BaseModel):
    role: str
    content: str = Field(default="", max_length=26000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=32)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=72, ge=1, le=192)
    top_k: int = Field(default=20, ge=0, le=128)
    tools: list[dict[str, Any]] | None = None


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Small B API credentials are not configured.")
    expected = f"Bearer {API_KEY}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")


def load_model() -> None:
    global tf, MODEL, TOKENIZER, BUILD_PROMPT, USABLE_CHECK, LOAD_ERROR
    try:
        import tensorflow as tensorflow
        from tensorflow_core.chat_protocol import build_chat_prompt, response_looks_usable
        from tensorflow_core.ori_model import OriLMConfig, OriLanguageModel, OriTokenizer

        config_path = MODEL_DIR / "config.json"
        tokenizer_path = MODEL_DIR / "ori_tokenizer.model"
        weights_path = MODEL_DIR / "model.weights.h5"
        if not all(path.is_file() for path in (config_path, tokenizer_path, weights_path)):
            raise FileNotFoundError("Small B model artifact set is incomplete.")

        config = OriLMConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        if config.num_layers != 5:
            raise ValueError("Small B must load the five-layer experimental architecture.")
        tokenizer = OriTokenizer.load(tokenizer_path)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("Small B tokenizer and model vocabulary sizes do not match.")

        model = OriLanguageModel(config, name="ori_small_b")
        model(tensorflow.zeros((1, min(2, config.context_length)), dtype=tensorflow.int32))
        model.load_weights(weights_path)

        tf = tensorflow
        MODEL = model
        TOKENIZER = tokenizer
        BUILD_PROMPT = build_chat_prompt
        USABLE_CHECK = response_looks_usable
        logger.info(
            "Ori Small B loaded: layers=%s d_model=%s parameters=%s",
            config.num_layers,
            config.d_model,
            model.count_params(),
        )
    except Exception as exc:
        LOAD_ERROR = type(exc).__name__
        logger.exception("Ori Small B failed to load.")


def start_loading() -> None:
    global LOAD_STARTED
    with LOAD_LOCK:
        if LOAD_STARTED:
            return
        LOAD_STARTED = True
    Thread(target=load_model, name="ori-small-b-loader", daemon=True).start()


@app.on_event("startup")
def startup() -> None:
    # Bind the web server first; load TensorFlow in the background.
    start_loading()


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "ori-small-b",
        "status": "online",
        "model": "ori-small-b",
        "health": "/health",
        "status_endpoint": "/v1/status",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ori-small-b",
        "model_loading_started": LOAD_STARTED,
        "language_model_loaded": MODEL is not None,
    }


@app.get("/v1/status")
def status(_: None = Depends(require_api_key)) -> dict[str, Any]:
    return {
        "service": "ori-small-b",
        "status": "online" if MODEL is not None else "initializing" if LOAD_ERROR is None else "model_error",
        "version": APP_VERSION,
        "backend": "tensorflow",
        "model_id": "ori-small-b",
        "language_model_loaded": MODEL is not None,
        "model_load_error": LOAD_ERROR,
        "architecture": (
            {
                "layers": MODEL.config.num_layers,
                "d_model": MODEL.config.d_model,
                "context_length": MODEL.config.context_length,
                "vocab_size": MODEL.config.vocab_size,
                "parameters": MODEL.count_params(),
            }
            if MODEL is not None else None
        ),
    }


@app.post("/v1/chat")
def chat(payload: ChatRequest, _: None = Depends(require_api_key)) -> dict[str, Any]:
    if payload.tools:
        raise HTTPException(status_code=422, detail="Small B does not execute or generate tool calls.")
    if not any(message.role == "user" and message.content.strip() for message in payload.messages):
        raise HTTPException(status_code=400, detail="At least one non-empty user message is required.")
    if MODEL is None or TOKENIZER is None or BUILD_PROMPT is None or USABLE_CHECK is None:
        raise HTTPException(status_code=503, detail="Ori Small B is not ready.")

    prompt = BUILD_PROMPT(
        payload.messages,
        None,
        tokenizer=TOKENIZER,
        max_context_tokens=min(192, MODEL.config.context_length),
    )
    generated = ""
    finish_reason = "length"
    for attempt in range(2):
        temperature = max(0.20, min(0.70, payload.temperature + 0.05 * attempt))
        candidate, candidate_finish = MODEL.generate(
            TOKENIZER,
            prompt,
            max_new_tokens=min(payload.max_tokens, 128),
            temperature=temperature,
            top_k=payload.top_k,
        )
        candidate = candidate.split("User:", 1)[0].strip()
        candidate = candidate.split("Tool:", 1)[0].strip()
        if USABLE_CHECK(candidate):
            generated = candidate
            finish_reason = candidate_finish
            break
        logger.warning("Rejected low-quality Small B candidate on attempt %s.", attempt + 1)

    if not generated:
        raise HTTPException(status_code=502, detail="Ori Small B produced no usable text.")
    return {
        "content": generated,
        "model": "ori-small-b",
        "worker": "ori-small-b",
        "version": APP_VERSION,
        "finish_reason": finish_reason,
        "tool_calls": [],
    }
