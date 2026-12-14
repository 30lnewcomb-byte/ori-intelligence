"""Ori's server-side TensorFlow intelligence runtime."""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import time
from pathlib import Path
from threading import Lock, Thread
from typing import Any

import tensorflow as tf
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from tensorflow_core.model import LABELS, OriCoreModel
from tensorflow_core.cad_compiler import compile_cad_plan
from tensorflow_core.chat_protocol import extract_json_object, format_system_prompt_hint, format_tool_prompt_hint, is_vm_tool_request, normalize_tool_call
from tensorflow_core.ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
from tensorflow_core.specialized_workers import (
    WORKERS,
    LoadedWorker,
    generate_worker,
    load_worker,
)


APP_VERSION = "0.2.0"
PROFILE_STARTED_AT = time.monotonic()
PROFILE_LOCK = Lock()
MODEL_PROFILE: dict[str, dict[str, float]] = {}

def record_model_profile(model_id: str, duration_ms: float, output_tokens: int = 0, success: bool = True) -> None:
    with PROFILE_LOCK:
        item = MODEL_PROFILE.setdefault(model_id, {"requests": 0.0, "errors": 0.0, "total_ms": 0.0, "max_ms": 0.0, "output_tokens": 0.0})
        item["requests"] += 1
        item["errors"] += 0 if success else 1
        item["total_ms"] += duration_ms
        item["max_ms"] = max(item["max_ms"], duration_ms)
        item["output_tokens"] += max(0, output_tokens)

def model_profile_snapshot() -> dict[str, Any]:
    with PROFILE_LOCK:
        result = {}
        for model_id, item in MODEL_PROFILE.items():
            requests = item["requests"]
            total_ms = item["total_ms"]
            tokens = item["output_tokens"]
            result[model_id] = {
                "requests": int(requests),
                "errors": int(item["errors"]),
                "average_latency_ms": round(total_ms / requests, 2) if requests else 0,
                "max_latency_ms": round(item["max_ms"], 2),
                "output_tokens": int(tokens),
                "average_output_tokens_per_second": round(tokens / (total_ms / 1000), 2) if total_ms > 0 else 0,
            }
        return result

def process_profile() -> dict[str, Any]:
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_rss = int(usage.ru_maxrss if os.name == "nt" else usage.ru_maxrss * 1024)
        cpu_seconds = round(usage.ru_utime + usage.ru_stime, 3)
    except (ImportError, OSError, ValueError):
        peak_rss = None
        cpu_seconds = None
    try:
        devices = [{"name": device.name, "type": device.device_type} for device in tf.config.list_physical_devices()]
    except Exception:
        devices = []
    return {"pid": os.getpid(), "cpu_seconds": cpu_seconds, "peak_rss_bytes": peak_rss, "devices": devices}
MODEL_DIR = Path(os.getenv("ORI_MODEL_DIR", "models"))
LM_DIR = Path(os.getenv("ORI_LM_DIR", "artifacts/ori-small"))
WORKER_ROOT = Path(os.getenv("ORI_WORKER_ROOT", "artifacts"))
API_KEY = os.getenv("ORI_INTELLIGENCE_API_KEY", "").strip()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("ori-intelligence")

app = FastAPI(title="Ori TensorFlow Intelligence Runtime", version=APP_VERSION)


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


class PredictResponse(BaseModel):
    model: str
    version: str
    label: str
    confidence: float


class ChatMessage(BaseModel):
    role: str
    # Empty assistant content is valid for a tool-call handoff; tool results can be larger than a user turn.
    content: str = Field(default="", max_length=26000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=32)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=72, ge=1, le=192)
    top_k: int = Field(default=20, ge=0, le=128)
    tools: list[dict[str, Any]] | None = None


class TitleRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=6)
    prompt: str = Field(min_length=1, max_length=8000)


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Intelligence runtime credentials are not configured.")
    expected = f"Bearer {API_KEY}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")


def load_core_model() -> OriCoreModel | None:
    model_path = MODEL_DIR / "ori_core.keras"
    if not model_path.exists():
        return None
    try:
        return OriCoreModel(tf.keras.models.load_model(model_path, compile=False))
    except Exception:
        logger.exception("Failed to load Ori Core classifier from %s", model_path)
        return None


def load_language_model() -> tuple[OriLanguageModel, OriTokenizer] | None:
    config_path = LM_DIR / "config.json"
    tokenizer_path = LM_DIR / "ori_tokenizer.model"
    weights_path = LM_DIR / "model.weights.h5"
    if not (config_path.exists() and tokenizer_path.exists() and weights_path.exists()):
        return None

    try:
        config = OriLMConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        tokenizer = OriTokenizer.load(tokenizer_path)
        model = OriLanguageModel(config, name="ori_language_model")
        model(tf.zeros((1, min(2, config.context_length)), dtype=tf.int32))
        model.load_weights(weights_path)
        return model, tokenizer
    except Exception:
        logger.exception("Failed to load Ori language model from %s", LM_DIR)
        return None


CORE_MODEL: OriCoreModel | None = None
LANGUAGE_MODEL: tuple[OriLanguageModel, OriTokenizer] | None = None
SPECIALIZED_WORKERS: dict[str, LoadedWorker] = {}
_MODEL_LOAD_LOCK = Lock()
_MODEL_LOAD_STARTED = False


def load_models_in_background() -> None:
    global CORE_MODEL, LANGUAGE_MODEL, SPECIALIZED_WORKERS
    logger.info("Starting background TensorFlow model loading.")
    core = load_core_model()
    language = load_language_model()
    workers: dict[str, LoadedWorker] = {}
    for worker_id, spec in WORKERS.items():
        worker = load_worker(
            type(spec)(
                worker_id=spec.worker_id,
                task=spec.task,
                model_dir=str(WORKER_ROOT / Path(spec.model_dir).name),
            )
        )
        if worker is not None:
            workers[worker_id] = worker
    with _MODEL_LOAD_LOCK:
        CORE_MODEL = core
        LANGUAGE_MODEL = language
        SPECIALIZED_WORKERS = workers
    logger.info(
        "TensorFlow model loading complete: core=%s language=%s workers=%s",
        core is not None,
        language is not None,
        ",".join(sorted(workers)) or "none",
    )


def start_background_model_loading() -> None:
    global _MODEL_LOAD_STARTED
    with _MODEL_LOAD_LOCK:
        if _MODEL_LOAD_STARTED:
            return
        _MODEL_LOAD_STARTED = True
    Thread(
        target=load_models_in_background,
        name="ori-model-loader",
        daemon=True,
    ).start()


@app.on_event("startup")
def startup() -> None:
    # Start loading models without blocking Uvicorn from opening its port.
    start_background_model_loading()



def detect_specialized_task(text: str) -> str | None:
    """Ori task routing: detect a specialist task before general generation."""
    normalized = text.lower()
    cad_terms = (
        "3d model", "3d print", "stl", "step file", "openscad", "cad", "mesh",
        "part design", "geometry", "printable model", "design a bracket", "design a case",
    )
    code_terms = (
        "write code", "write a program", "write a script", "debug code", "fix my code",
        "python", "javascript", "typescript", "html", "css", "sql", "function", "class ",
        "api endpoint", "program", "coding",
    )
    if any(term in normalized for term in cad_terms):
        return "3d"
    if CORE_MODEL is not None:
        try:
            prediction = CORE_MODEL.predict(text)
            if prediction.label == "coding":
                return "coding"
        except Exception:
            logger.exception("Ori Core specialist routing failed")
    if any(term in normalized for term in code_terms):
        return "coding"
    return None


def run_specialized_task(text: str) -> tuple[str, str] | None:
    worker_id = detect_specialized_task(text)
    if worker_id is None:
        return None
    worker = SPECIALIZED_WORKERS.get(worker_id)
    if worker is None:
        logger.warning("Ori selected worker %s but it is not loaded", worker_id)
        return None

    result = generate_worker(worker, text)
    if not response_looks_usable(result):
        logger.warning("Worker %s produced unusable output: %r", worker_id, result[:160])
        return None

    if worker_id == "3d":
        plan = extract_json_object(result)
        if plan is None:
            logger.warning("3D worker did not return a JSON CAD plan: %r", result[:240])
            return None
        try:
            cad_source = compile_cad_plan(plan)
        except ValueError as exc:
            logger.warning("3D worker CAD plan rejected: %s", exc)
            return None
        return (
            "Generated parametric 3D model source:\n\n" + cad_source,
            "ori-3d",
        )

    return result, "ori-coder"


def response_looks_usable(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2:
        return False
    if stripped.startswith("//") or stripped.startswith("\\\\"):
        return False
    if any(ord(character) < 32 and character not in "\n\t" for character in stripped):
        return False
    letters = sum(character.isalpha() for character in stripped)
    digits = sum(character.isdigit() for character in stripped)
    punctuation = max(len(stripped) - letters - digits, 0)
    if letters < 2 and punctuation > letters:
        return False
    if len(stripped) >= 12 and letters / len(stripped) < 0.18:
        return False
    words = stripped.split()
    if len(words) >= 6:
        repeated = sum(
            1
            for index in range(1, len(words))
            if words[index].lower() == words[index - 1].lower()
        )
        if repeated >= 2:
            return False
    code_like = (
        "```" in stripped
        or stripped.startswith(("{", "[", "<"))
        or " = " in stripped
        or "def " in stripped
        or "const " in stripped
        or "function " in stripped
        or "\n" in stripped
    )
    if not code_like:
        has_letter_underscore_letter = any(
            stripped[index] == "_"
            and stripped[index - 1].isalpha()
            and stripped[index + 1].isalpha()
            for index in range(1, len(stripped) - 1)
        )
        if has_letter_underscore_letter:
            return False
        punctuation_run = 0
        for character in stripped:
            if character in "!?.,:;":
                punctuation_run += 1
                if punctuation_run >= 3:
                    return False
            else:
                punctuation_run = 0
    return True
def build_prompt(
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Build the compact conversation format used during Ori fine-tuning.

    Platform policy and tool permissions are enforced outside the language
    model. A compact tool inventory is included only when the caller supplies
    tools, while conversation turns retain the training corpus format.
    """
    system_hint = format_system_prompt_hint([message.content for message in messages if message.role == "system"])
    tool_hint = format_tool_prompt_hint(tools)

    turns: list[str] = []
    for message in messages:
        content = message.content.strip()
        if not content:
            continue
        if message.role == "user":
            turns.append(f"User: {content}")
        elif message.role == "assistant":
            turns.append(f"Ori: {content}")
        elif message.role == "tool":
            turns.append(f"Tool: {content}")

    return system_hint + tool_hint + " ".join(turns[-8:]) + " Ori:"
@app.post("/v1/title")
def title(payload: TitleRequest, _: None = Depends(require_api_key)) -> dict[str, Any]:
    if LANGUAGE_MODEL is None:
        raise HTTPException(status_code=503, detail="No trained Ori TensorFlow language model is loaded.")

    model, tokenizer = LANGUAGE_MODEL
    started = time.perf_counter()
    candidate, _ = model.generate(
        tokenizer,
        payload.prompt + " Ori:",
        max_new_tokens=24,
        temperature=0.2,
        top_k=8,
    )
    record_model_profile("ori-small", (time.perf_counter() - started) * 1000, len(tokenizer.encode(candidate, add_bos=False, add_eos=False)), bool(candidate.strip()))
    candidate = re.sub(r"^(?:Title|Name)\s*[:\-]\s*", "", candidate, flags=re.IGNORECASE)
    candidate = candidate.split("\n", 1)[0]
    for marker in ("User:", "Ori:", "Tool:"):
        candidate = candidate.split(marker, 1)[0]
    candidate = candidate.strip().strip("“”\"'")
    candidate = re.sub(r"[.!?,:;]+$", "", candidate).strip()
    words = candidate.split()
    if not words:
        raise HTTPException(status_code=502, detail="Ori's TensorFlow language model produced no usable title.")
    if len(words) > 7:
        candidate = " ".join(words[:7])
    return {"title": candidate[:56], "model": "ori-small", "version": APP_VERSION}



@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "ori-intelligence",
        "status": "online",
        "version": APP_VERSION,
        "backend": "tensorflow",
        "health": "/health",
        "status_endpoint": "/v1/status",
        "models_endpoint": "/v1/models",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ori-intelligence"}


@app.get("/v1/metrics")
def metrics(_: None = Depends(require_api_key)) -> dict[str, Any]:
    """Authenticated, process-local model and inference profiling; no prompts are retained."""
    return {
        "service": "ori-intelligence",
        "version": APP_VERSION,
        "uptime_seconds": round(time.monotonic() - PROFILE_STARTED_AT, 2),
        "process": process_profile(),
        "models": {
            "ori-core": {"loaded": CORE_MODEL is not None},
            "ori-small": {"loaded": LANGUAGE_MODEL is not None},
            "ori-coder": {"loaded": "coding" in SPECIALIZED_WORKERS},
            "ori-3d": {"loaded": "3d" in SPECIALIZED_WORKERS},
        },
        "inference": model_profile_snapshot(),
        "retention": "in-memory since process start; reset on restart",
        "privacy": "Prompts, generated text, tool arguments, and user identifiers are not stored in profiling metrics.",
    }


@app.get("/v1/status")
def status(_: None = Depends(require_api_key)) -> dict[str, Any]:
    return {
        "service": "ori-intelligence",
        "status": "online",
        "version": APP_VERSION,
        "backend": "tensorflow",
        "core_model_loaded": CORE_MODEL is not None,
        "language_model_loaded": LANGUAGE_MODEL is not None,
        "language_model_id": "ori-small" if LANGUAGE_MODEL is not None else None,
        "workers_loaded": sorted(SPECIALIZED_WORKERS),
    }


@app.get("/v1/models")
def models(_: None = Depends(require_api_key)) -> dict[str, Any]:
    entries = [
        {
            "id": "ori-core",
            "version": "0.1.0",
            "framework": "tensorflow",
            "task": "intent-classification",
            "status": "ready" if CORE_MODEL is not None else "registered",
            "labels": list(LABELS),
        },
        {
            "id": "ori-small",
            "version": APP_VERSION,
            "framework": "tensorflow",
            "task": "causal-language-model",
            "status": "ready" if LANGUAGE_MODEL is not None else "registered",
            "parameters": "compact",
        },
        {
            "id": "ori-coder",
            "version": APP_VERSION,
            "framework": "tensorflow",
            "task": "code-generation",
            "status": "ready" if "coding" in SPECIALIZED_WORKERS else "registered",
            "router_routed": True,
        },
        {
            "id": "ori-3d",
            "version": APP_VERSION,
            "framework": "tensorflow",
            "task": "parametric-cad-generation",
            "status": "ready" if "3d" in SPECIALIZED_WORKERS else "registered",
            "router_routed": True,
        },
    ]
    return {"models": entries}


@app.post("/v1/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, _: None = Depends(require_api_key)) -> PredictResponse:
    if CORE_MODEL is None:
        raise HTTPException(status_code=503, detail="No trained TensorFlow core model is loaded.")
    started = time.perf_counter()
    result = CORE_MODEL.predict(payload.text)
    record_model_profile("ori-core", (time.perf_counter() - started) * 1000, 0, True)
    return PredictResponse(
        model="ori-core",
        version="0.1.0",
        label=result.label,
        confidence=result.confidence,
    )


@app.post("/v1/chat")
def chat(payload: ChatRequest, _: None = Depends(require_api_key)) -> dict[str, Any]:
    if not any(message.role == "user" and message.content.strip() for message in payload.messages):
        raise HTTPException(status_code=400, detail="At least one non-empty user message is required.")

    latest_user = next(
        (
            message.content
            for message in reversed(payload.messages)
            if message.role == "user"
        ),
        "",
    )
    specialized_started = time.perf_counter()
    specialized = (
        None
        if payload.tools and is_vm_tool_request(latest_user)
        else run_specialized_task(latest_user)
    )
    if specialized is not None:
        content, worker_id = specialized
        output_tokens = len(LANGUAGE_MODEL[1].encode(content, add_bos=False, add_eos=False)) if LANGUAGE_MODEL is not None else 0
        record_model_profile(worker_id, (time.perf_counter() - specialized_started) * 1000, output_tokens, True)
        return {
            "content": content,
            "model": "ori-small",
            "version": APP_VERSION,
            "worker": worker_id,
            "finish_reason": "worker",
            "tool_calls": [],
        }

    if LANGUAGE_MODEL is None:
        raise HTTPException(status_code=503, detail="No trained Ori TensorFlow language model is loaded.")

    prompt = build_prompt(payload.messages, payload.tools)
    model, tokenizer = LANGUAGE_MODEL
    generation_started = time.perf_counter()
    content = ""
    finish_reason = "length"
    for attempt in range(2):
        attempt_temperature = max(
            0.20,
            min(0.70, payload.temperature + (0.05 * attempt)),
        )
        candidate, candidate_finish = model.generate(
            tokenizer,
            prompt,
            max_new_tokens=min(payload.max_tokens, 128),
            temperature=attempt_temperature,
            top_k=payload.top_k,
        )
        # Keep role markers and tool-channel text from leaking into the
        # user-facing answer when the small model samples them.
        for marker in ("User:", "Tool:"):
            candidate = candidate.split(marker, 1)[0].strip()
        candidate = re.sub(r"^Ori:\s*", "", candidate).strip()
        _, candidate_tool_calls = normalize_tool_call(candidate, payload.tools)
        if candidate_tool_calls or response_looks_usable(candidate):
            content = candidate
            finish_reason = candidate_finish
            break
        logger.warning("Rejected low-quality Ori generation attempt %s: %r", attempt + 1, candidate[:160])

    content, tool_calls = normalize_tool_call(content, payload.tools)
    output_tokens = len(tokenizer.encode(content, add_bos=False, add_eos=False)) if content else 0
    record_model_profile("ori-small", (time.perf_counter() - generation_started) * 1000, output_tokens, bool(content or tool_calls))
    if not content and not tool_calls:
        raise HTTPException(status_code=502, detail="Ori's TensorFlow language model produced no usable text.")


    return {
        "content": content,
        "model": "ori-small",
        "worker": None,
        "version": APP_VERSION,
        "finish_reason": finish_reason,
        "tool_calls": tool_calls,
    }
