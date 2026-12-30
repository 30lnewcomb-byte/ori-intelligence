"""Ori's server-side TensorFlow intelligence runtime."""

from __future__ import annotations

import hmac
import io
import json
import logging
import urllib.request
import zipfile
import os
import re
import time
from pathlib import Path
from threading import Lock, Thread
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

# These two modules are standard-library-only and do not import TensorFlow.
from tensorflow_core.profiling import model_profile_snapshot, record_model_profile
from tensorflow_core.voice_client import (
    VoiceServiceError,
    VoiceServiceNotConfigured,
    request_voice_audio,
    voice_service_configured,
)
from tensorflow_core.greeting_response import greeting_response_for


APP_VERSION = "0.2.0"
PROFILE_STARTED_AT = time.monotonic()

# Keep the FastAPI module import lightweight so Uvicorn can bind $PORT before
# TensorFlow and the model-specific modules are imported on a worker thread.
tf: Any | None = None
LABELS = ("conversation", "question", "coding", "planning", "troubleshooting", "creative")
OriCoreModel: Any = None
OriLMConfig: Any = None
OriLanguageModel: Any = None
OriTokenizer: Any = None
LoadedWorker: Any = None
WORKERS: dict[str, Any] = {}
generate_worker: Any = None
load_worker: Any = None
validate_cad_solid_plan: Any = None
validate_cad_plan: Any = None
build_chat_prompt: Any = None
extract_json_object: Any = None
is_vm_tool_request: Any = None
normalize_tool_call: Any = None
response_looks_usable: Any = None
classify_image_bytes: Any = None
load_vision_bundle: Any = None
_MODEL_DEPENDENCIES_READY = False
_MODEL_LOAD_ERROR: str | None = None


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
VISION_ROOT = WORKER_ROOT / "ori-vision"
API_KEY = os.getenv("ORI_INTELLIGENCE_API_KEY", "").strip()


def env_flag(name: str, default: bool = False) -> bool:
    """Read a conventional boolean environment flag without accepting typos."""
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    logger.warning("Ignoring invalid boolean value for %s: %r", name, value)
    return default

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


class VisionRequest(BaseModel):
    image_base64: str = Field(min_length=1, max_length=4_950_000)
    content_type: str = Field(min_length=1, max_length=64)


class VoiceSpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    reference_text: str | None = Field(default=None, max_length=3000)


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Intelligence runtime credentials are not configured.")
    expected = f"Bearer {API_KEY}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")


def require_small_b_transfer_token(
    token: str | None = Header(default=None, alias="X-ORI-TRANSFER-TOKEN"),
) -> None:
    expected = (
        os.getenv("ORI_SMALL_B_TRANSFER_SECRET", "").strip()
        or os.getenv("ORI_SMALL_B_TRANSFER_TOKEN", "").strip()
    )
    if not expected or not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")


@app.get("/internal/ori-small/artifact")
def export_small_a_artifact(_: None = Depends(require_small_b_transfer_token)) -> Response:
    """One-time, token-protected checkpoint transfer for the isolated Small B service."""
    required = (
        LM_DIR / "config.json",
        LM_DIR / "ori_tokenizer.model",
        LM_DIR / "model.weights.h5",
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail="Ori Small A checkpoint is incomplete: " + ", ".join(missing),
        )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in required:
            bundle.write(path, arcname=path.name)
    return Response(
        content=archive.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="ori-small-a-artifacts.zip"',
            "Cache-Control": "no-store",
        },
    )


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
VISION_BUNDLE: dict[str, Any] | None = None
_MODEL_LOAD_LOCK = Lock()
_MODEL_LOAD_STARTED = False


def load_models_in_background() -> None:
    global CORE_MODEL, LANGUAGE_MODEL, SPECIALIZED_WORKERS, VISION_BUNDLE
    global tf, LABELS, OriCoreModel, OriLMConfig, OriLanguageModel, OriTokenizer
    global LoadedWorker, WORKERS, generate_worker, load_worker
    global validate_cad_solid_plan, validate_cad_plan
    global build_chat_prompt, extract_json_object, is_vm_tool_request
    global normalize_tool_call, response_looks_usable
    global classify_image_bytes, load_vision_bundle
    global _MODEL_DEPENDENCIES_READY, _MODEL_LOAD_ERROR

    logger.info("Importing TensorFlow and model modules after the HTTP server has started.")
    try:
        import tensorflow as tensorflow

        from tensorflow_core.model import LABELS as model_labels, OriCoreModel as core_model_class
        from tensorflow_core.cad_compiler import validate_cad_solid_plan as solid_plan_validator
        from tensorflow_core.cad_plan_validation import validate_cad_plan as plan_validator
        from tensorflow_core.chat_protocol import (
            build_chat_prompt as prompt_builder,
            extract_json_object as json_extractor,
            is_vm_tool_request as vm_tool_detector,
            normalize_tool_call as tool_call_normalizer,
            response_looks_usable as usable_response_check,
        )
        from tensorflow_core.ori_model import (
            OriLMConfig as language_config_class,
            OriLanguageModel as language_model_class,
            OriTokenizer as tokenizer_class,
        )
        from tensorflow_core.specialized_workers import (
            WORKERS as worker_specs,
            LoadedWorker as loaded_worker_class,
            generate_worker as worker_generator,
            load_worker as worker_loader,
        )
        from tensorflow_core.vision import (
            classify_image_bytes as image_classifier,
            load_vision_bundle as vision_loader,
        )
    except Exception:
        _MODEL_LOAD_ERROR = "dependency-import-failed"
        logger.exception("Failed to initialize Ori's TensorFlow runtime dependencies.")
        return

    tf = tensorflow
    LABELS = model_labels
    OriCoreModel = core_model_class
    validate_cad_solid_plan = solid_plan_validator
    validate_cad_plan = plan_validator
    build_chat_prompt = prompt_builder
    extract_json_object = json_extractor
    is_vm_tool_request = vm_tool_detector
    normalize_tool_call = tool_call_normalizer
    response_looks_usable = usable_response_check
    OriLMConfig = language_config_class
    OriLanguageModel = language_model_class
    OriTokenizer = tokenizer_class
    WORKERS = worker_specs
    LoadedWorker = loaded_worker_class
    generate_worker = worker_generator
    load_worker = worker_loader
    classify_image_bytes = image_classifier
    load_vision_bundle = vision_loader
    _MODEL_DEPENDENCIES_READY = True

    logger.info("Starting background TensorFlow model loading.")
    logger.info("Loading Ori Core classifier.")
    core = load_core_model()
    logger.info(
        "Ori Core load finished: loaded=%s peak_rss_bytes=%s",
        core is not None,
        process_profile()["peak_rss_bytes"],
    )

    logger.info("Loading Ori Small language model.")
    language = load_language_model()
    logger.info(
        "Ori Small load finished: loaded=%s peak_rss_bytes=%s",
        language is not None,
        process_profile()["peak_rss_bytes"],
    )

    workers: dict[str, LoadedWorker] = {}
    if env_flag("ORI_LOAD_SPECIALISTS", False):
        for worker_id, spec in WORKERS.items():
            logger.info("Loading optional Ori specialist: %s", worker_id)
            worker = load_worker(
                type(spec)(
                    worker_id=spec.worker_id,
                    task=spec.task,
                    model_dir=str(WORKER_ROOT / Path(spec.model_dir).name),
                )
            )
            if worker is not None:
                workers[worker_id] = worker
            logger.info(
                "Ori specialist load finished: %s loaded=%s peak_rss_bytes=%s",
                worker_id,
                worker is not None,
                process_profile()["peak_rss_bytes"],
            )
    else:
        logger.info("Optional Ori specialist loading is disabled by configuration.")

    vision_bundle = None
    try:
        detector_enabled = env_flag("ORI_LOAD_OBJECT_DETECTOR", False)
        logger.info(
            "Loading Ori Vision classifier; EfficientDet object detector enabled=%s.",
            detector_enabled,
        )
        vision_bundle = load_vision_bundle(
            VISION_ROOT,
            load_detector=detector_enabled,
        )
        logger.info(
            "Ori Vision load finished: classifier=%s object_detector=%s peak_rss_bytes=%s",
            vision_bundle is not None,
            bool(vision_bundle and vision_bundle.get("detector") is not None),
            process_profile()["peak_rss_bytes"],
        )
    except Exception:
        logger.exception("Failed to load Ori's local image-recognition model")

    with _MODEL_LOAD_LOCK:
        CORE_MODEL = core
        LANGUAGE_MODEL = language
        SPECIALIZED_WORKERS = workers
        VISION_BUNDLE = vision_bundle
    logger.info(
        "TensorFlow model loading complete: core=%s language=%s vision=%s workers=%s",
        core is not None,
        language is not None,
        vision_bundle is not None,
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


def run_specialized_task(text: str) -> tuple[str, str] | tuple[str, str, dict[str, Any]] | None:
    worker_id = detect_specialized_task(text)
    if worker_id is None:
        return None
    worker = SPECIALIZED_WORKERS.get(worker_id)
    if worker is None:
        logger.warning("Ori selected worker %s but it is not loaded", worker_id)
        if worker_id == "3d":
            return (
                "Ori 3D is not ready yet, so I cannot create or verify that model right now. I will not substitute an unverified model.",
                "ori-3d",
            )
        return None

    result = generate_worker(worker, text)
    if not response_looks_usable(result):
        logger.warning("Worker %s produced unusable output: %r", worker_id, result[:160])
        if worker_id == "3d":
            return (
                "Ori 3D could not produce a usable model plan for that request. No model was generated or marked as complete.",
                "ori-3d",
            )
        return None

    if worker_id == "3d":
        plan = extract_json_object(result)
        if plan is None:
            logger.warning("3D worker did not return a JSON CAD plan: %r", result[:240])
            return (
                "Ori 3D could not produce a valid CAD plan for that request. No model was generated or marked as complete.",
                "ori-3d",
            )
        try:
            validate_cad_plan(plan)
            validate_cad_solid_plan(plan)
        except ValueError as exc:
            logger.warning("3D worker CAD plan rejected: %s", exc)
            return (
                "Ori 3D produced geometry that failed the CAD quality checks, so I rejected it instead of presenting an invalid model.",
                "ori-3d",
            )
        # The worker proposes a declarative plan only. Platform sends it to
        # Ori VM's isolated OpenCascade kernel for real CAD build and export checks.
        return (
            "Ori 3D created a preliminary parametric plan. It still needs the Ori VM CAD kernel's geometry and export checks.",
            "ori-3d",
            plan,
        )

    return result, "ori-coder"


def build_prompt(
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
    *,
    tokenizer: OriTokenizer,
    max_context_tokens: int = 128,
) -> str:
    """Build a context-bounded prompt matching Ori Small's training format."""
    return build_chat_prompt(
        messages,
        tools,
        tokenizer=tokenizer,
        max_context_tokens=max_context_tokens,
    )


def request_small_b(payload: ChatRequest) -> dict[str, Any] | None:
    """Ask the independent Small B service only when the primary answer fails quality checks."""
    base_url = os.getenv("ORI_SMALL_B_URL", "").strip().rstrip("/")
    api_key = os.getenv("ORI_SMALL_B_API_KEY", "").strip()
    if not base_url or not api_key:
        return None
    # Blueprint references may supply RENDER_EXTERNAL_HOSTNAME without a scheme.
    if "://" not in base_url:
        base_url = "https://" + base_url
    if not base_url.startswith("https://"):
        logger.warning("Ori Small B URL must use HTTPS; refusing the fallback request.")
        return None

    body = {
        "messages": [{"role": message.role, "content": message.content} for message in payload.messages],
        "temperature": payload.temperature,
        "max_tokens": payload.max_tokens,
        "top_k": payload.top_k,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
        return result if isinstance(result, dict) else None
    except Exception as exc:
        logger.warning("Ori Small B fallback request failed: %s", type(exc).__name__)
        return None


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
        "runtime_dependencies_ready": _MODEL_DEPENDENCIES_READY,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ori-intelligence",
        "runtime_dependencies_ready": _MODEL_DEPENDENCIES_READY,
        "model_loading_started": _MODEL_LOAD_STARTED,
    }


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
            "ori-vision": {"loaded": VISION_BUNDLE is not None, "task": "single-label-image-classification"},
            "ori-object-detector": {"loaded": bool(VISION_BUNDLE and VISION_BUNDLE.get("detector") is not None), "task": "COCO object detection with normalized bounding boxes"},
            "ori-coder": {"loaded": "coding" in SPECIALIZED_WORKERS},
            "ori-3d": {"loaded": "3d" in SPECIALIZED_WORKERS},
            "ori-voice": {"configured": voice_service_configured(), "task": "text-to-speech"},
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
        "vision_model_loaded": VISION_BUNDLE is not None,
        "vision_model_id": "mobilenet-v3-small-imagenet" if VISION_BUNDLE is not None else None,
        "object_detection_model_loaded": bool(VISION_BUNDLE and VISION_BUNDLE.get("detector") is not None),
        "object_detection_model_id": "efficientdet-lite0-coco" if VISION_BUNDLE and VISION_BUNDLE.get("detector") is not None else None,
        "workers_loaded": sorted(SPECIALIZED_WORKERS),
        "voice_service_configured": voice_service_configured(),
        "runtime_dependencies_ready": _MODEL_DEPENDENCIES_READY,
        "model_load_error": _MODEL_LOAD_ERROR,
        "small_b_fallback_configured": bool(
            os.getenv("ORI_SMALL_B_URL", "").strip()
            and os.getenv("ORI_SMALL_B_API_KEY", "").strip()
        ),
        "small_b_mentor_configured": bool(
            env_flag("ORI_SMALL_B_MENTOR_ENABLED", False)
            and os.getenv("ORI_SMALL_B_URL", "").strip()
            and os.getenv("ORI_SMALL_B_API_KEY", "").strip()
        ),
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
            "id": "ori-vision",
            "version": APP_VERSION,
            "framework": "tensorflow",
            "task": "single-label-image-classification",
            "status": "ready" if VISION_BUNDLE is not None else "registered",
            "trained_on": "ImageNet pretrained weights",
            "limitations": ["No OCR", "No object localization", "No face identification"],
        },
        {
            "id": "ori-object-detector",
            "version": APP_VERSION,
            "framework": "tensorflow",
            "task": "COCO object detection with normalized bounding boxes",
            "status": "ready" if VISION_BUNDLE and VISION_BUNDLE.get("detector") is not None else "registered",
            "trained_on": "COCO 2017",
            "limitations": ["COCO object categories only", "Approximate normalized boxes", "No physical dimension measurement"],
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
        {
            "id": "ori-voice",
            "version": "1.0.0",
            "framework": "F5-TTS",
            "task": "text-to-speech",
            "status": "configured" if voice_service_configured() else "registered",
            "voice_reference_conditioned": True,
        },
    ]
    return {"models": entries}




@app.post("/v1/vision/recognize")
def recognize_image(payload: VisionRequest, _: None = Depends(require_api_key)) -> dict[str, Any]:
    """Classify one uploaded image with the locally loaded MobileNet model."""
    global VISION_BUNDLE
    if VISION_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Ori's image-recognition model is not prepared or loaded.")
    if payload.content_type.lower().strip() not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Image recognition accepts JPEG, PNG, and WebP only.")
    import base64
    import binascii
    try:
        raw = base64.b64decode(payload.image_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=400, detail="Image content is not valid Base64.") from exc
    try:
        result = classify_image_bytes(VISION_BUNDLE, raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result

@app.post("/v1/voice/speak")
async def speak_with_ori_voice(
    payload: VoiceSpeakRequest,
    _: None = Depends(require_api_key),
) -> Response:
    """Generate speech through the optional, separately hosted F5-TTS service."""
    started = time.perf_counter()
    try:
        audio = await request_voice_audio(payload.text, payload.reference_text)
    except VoiceServiceNotConfigured as exc:
        raise HTTPException(
            status_code=503,
            detail="Ori Voice is registered but its separate speech service is not configured.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VoiceServiceError as exc:
        record_model_profile("ori-voice", (time.perf_counter() - started) * 1000, 0, False)
        logger.warning("Ori Voice upstream request failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Ori Voice could not generate audio. Check the voice service status and logs.",
        ) from exc

    record_model_profile("ori-voice", (time.perf_counter() - started) * 1000, 0, True)
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'attachment; filename="ori-response.wav"',
            "Cache-Control": "no-store",
        },
    )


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

    # A greeting-only input is deterministic Core behavior, not an LM sample.
    # This tiny allowlist is safe to serve even while TensorFlow is still loading.
    greeting_started = time.perf_counter()
    greeting = greeting_response_for(latest_user)
    if greeting is not None:
        greeting_tokens = len(re.findall(r"[a-z0-9]+", greeting.casefold()))
        record_model_profile(
            "ori-core-greeting",
            (time.perf_counter() - greeting_started) * 1000,
            greeting_tokens,
            True,
        )
        return {
            "content": greeting,
            "model": "ori-core",
            "version": APP_VERSION,
            "worker": "greeting-handler",
            "finish_reason": "greeting",
            "tool_calls": [],
        }

    if not _MODEL_DEPENDENCIES_READY:
        raise HTTPException(status_code=503, detail="Ori's TensorFlow runtime is still initializing.")

    specialized_started = time.perf_counter()
    specialized = (
        None
        if payload.tools and is_vm_tool_request(latest_user)
        else run_specialized_task(latest_user)
    )
    if specialized is not None:
        cad_plan = None
        if len(specialized) == 3:
            content, worker_id, cad_plan = specialized
        else:
            content, worker_id = specialized
        output_tokens = len(LANGUAGE_MODEL[1].encode(content, add_bos=False, add_eos=False)) if LANGUAGE_MODEL is not None else 0
        record_model_profile(worker_id, (time.perf_counter() - specialized_started) * 1000, output_tokens, True)
        result = {
            "content": content,
            "model": "ori-small",
            "version": APP_VERSION,
            "worker": worker_id,
            "finish_reason": "worker",
            "tool_calls": [],
        }
        if cad_plan is not None:
            result["cad_plan"] = cad_plan
        return result

    if LANGUAGE_MODEL is None:
        raise HTTPException(status_code=503, detail="No trained Ori TensorFlow language model is loaded.")

    model, tokenizer = LANGUAGE_MODEL
    prompt = build_prompt(
        payload.messages,
        payload.tools,
        tokenizer=tokenizer,
        max_context_tokens=min(128, model.config.context_length),
    )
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

    selected_model = "ori-small"
    selected_worker = None
    # Small B is a separate, authenticated fallback. It never receives tool
    # schemas and never executes tools; Ori Core retains that authority.
    if not content and not tool_calls and not payload.tools:
        small_b_url = os.getenv("ORI_SMALL_B_URL", "").strip()
        small_b_key = os.getenv("ORI_SMALL_B_API_KEY", "").strip()
        if small_b_url and small_b_key:
            small_b_started = time.perf_counter()
            small_b_result = request_small_b(payload)
            small_b_content = (
                small_b_result.get("content", "")
                if isinstance(small_b_result, dict) else ""
            )
            small_b_ok = isinstance(small_b_content, str) and response_looks_usable(small_b_content)
            small_b_tokens = (
                len(tokenizer.encode(small_b_content, add_bos=False, add_eos=False))
                if small_b_ok else 0
            )
            record_model_profile(
                "ori-small-b",
                (time.perf_counter() - small_b_started) * 1000,
                small_b_tokens,
                small_b_ok,
            )
            if small_b_ok:
                content = small_b_content.strip()
                finish_reason = str(small_b_result.get("finish_reason", "stop"))[:32]
                selected_model = "ori-small-b"
                selected_worker = "ori-small-b-fallback"

    if not content and not tool_calls:
        raise HTTPException(status_code=502, detail="Ori's TensorFlow language models produced no usable text.")

    return {
        "content": content,
        "model": selected_model,
        "worker": selected_worker,
        "version": APP_VERSION,
        "finish_reason": finish_reason,
        "tool_calls": tool_calls,
    }
