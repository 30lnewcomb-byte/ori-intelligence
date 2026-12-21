"""MobileNetV3 image classification used as a grounded perception tool.

This is a pretrained ImageNet classifier, not an image-captioning model. Its
predictions are hypotheses with confidence scores; Ori Small reasons over those
results rather than pretending its text-only weights directly see pixels.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

VISION_MODEL_FILE = "mobilenet_v3_small.weights.h5"
VISION_LABELS_FILE = "imagenet_class_index.json"
IMAGE_SIDE = 224
MAX_IMAGE_BYTES = 3.5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def load_vision_bundle(root: str | Path):
    """Load only locally prepared weights and labels; never downloads at runtime."""
    directory = Path(root)
    weights_path = directory / VISION_MODEL_FILE
    labels_path = directory / VISION_LABELS_FILE
    if not weights_path.is_file() or not labels_path.is_file():
        return None

    labels_raw = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(labels_raw, dict) or len(labels_raw) != 1000:
        raise ValueError("ImageNet class index must contain exactly 1000 labels.")
    labels: dict[int, str] = {}
    for key, value in labels_raw.items():
        if not str(key).isdigit() or not isinstance(value, list) or len(value) < 2:
            raise ValueError("ImageNet class index contains an invalid entry.")
        index = int(key)
        if not 0 <= index < 1000 or not isinstance(value[1], str) or not value[1].strip():
            raise ValueError("ImageNet class index contains an invalid label.")
        labels[index] = value[1].replace("_", " ").strip()
    if set(labels) != set(range(1000)):
        raise ValueError("ImageNet class index is missing one or more labels.")

    import tensorflow as tf

    model = tf.keras.applications.MobileNetV3Small(
        input_shape=(IMAGE_SIDE, IMAGE_SIDE, 3),
        alpha=1.0,
        minimalistic=False,
        include_top=True,
        weights=None,
        include_preprocessing=True,
    )
    model.load_weights(weights_path)
    return model, labels


def classify_image_bytes(
    bundle: tuple[Any, dict[int, str]],
    image_bytes: bytes,
) -> dict[str, Any]:
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is empty or exceeds the 3.5 MB recognition limit.")
    model, labels = bundle

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise ValueError("Only JPEG, PNG, and WebP images are supported for recognition.")
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are invalid or exceed the 20-megapixel limit.")
            source.verify()

        with Image.open(io.BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = ImageOps.fit(image, (IMAGE_SIDE, IMAGE_SIDE), method=Image.Resampling.BICUBIC)
            pixels = np.asarray(image, dtype=np.float32)[np.newaxis, ...]
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded image could not be decoded safely.") from exc

    output = model(pixels, training=False)
    scores = np.asarray(output.numpy() if hasattr(output, 'numpy') else output)[0]
    if scores.shape != (1000,) or not np.all(np.isfinite(scores)):
        raise ValueError("Image recognition returned invalid classification scores.")

    top_indices = np.argsort(scores)[-5:][::-1]
    predictions = [
        {
            "label": labels[int(index)],
            "confidence": round(float(scores[int(index)]), 5),
        }
        for index in top_indices
    ]
    if not predictions or predictions[0]["confidence"] < 0:
        raise ValueError("Image recognition did not return valid predictions.")

    return {
        "model": "mobilenet-v3-small-imagenet",
        "task": "single-label-image-classification",
        "predictions": predictions,
        "limitations": [
            "Predictions are candidate labels, not a guaranteed description.",
            "This model does not perform OCR, object localization, face identification, or precise dimension measurement.",
        ],
    }
