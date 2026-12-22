"""Grounded image classification and COCO object detection for Ori."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

VISION_MODEL_FILE = "mobilenet_v3_small.weights.h5"
VISION_LABELS_FILE = "imagenet_class_index.json"
DETECTOR_DIRECTORY = "efficientdet-lite0"
IMAGE_SIDE = 224
DETECTOR_MAX_SIDE = 512
MAX_IMAGE_BYTES = 3.5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_OBJECT_DETECTIONS = 20
OBJECT_SCORE_THRESHOLD = 0.20
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

# COCO category IDs are sparse; these IDs match the EfficientDet-Lite0
# COCO 2017 label map and are not array offsets.
COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie",
    33: "suitcase", 34: "frisbee", 35: "skis", 36: "snowboard",
    37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon",
    51: "bowl", 52: "banana", 53: "apple", 54: "sandwich", 55: "orange",
    56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut",
    61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse",
    75: "remote", 76: "keyboard", 77: "cell phone", 78: "microwave",
    79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator", 84: "book",
    85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}


def _as_numpy(value: Any) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


DETECTION_OUTPUT_KEYS = (
    "detection_boxes",
    "detection_scores",
    "detection_classes",
    "num_detections",
)


def normalize_detector_outputs(output: Any) -> dict[str, Any]:
    """Normalize the documented EfficientDet tuple and SavedModel mappings.

    The TF Hub module's callable interface may return the four tensors as a
    tuple in this order: boxes, scores, classes, count. A SavedModel serving
    signature returns a mapping. Keep both interfaces behind one contract.
    """
    if isinstance(output, dict):
        normalized = {}
        for key, value in output.items():
            name = str(key).split(":", 1)[0].rsplit("/", 1)[-1]
            normalized[name] = value
        if all(key in normalized for key in DETECTION_OUTPUT_KEYS):
            return {key: normalized[key] for key in DETECTION_OUTPUT_KEYS}
        available = sorted(normalized)
        raise ValueError(
            "Object detector mapping is missing required tensors; "
            f"available outputs: {available[:12]}."
        )

    if isinstance(output, (tuple, list)) and len(output) == 4:
        return dict(zip(DETECTION_OUTPUT_KEYS, output))

    raise ValueError(
        "Object detector returned an unsupported output structure "
        f"({type(output).__name__}); expected a four-tensor tuple or mapping."
    )


def load_vision_bundle(
    root: str | Path,
    *,
    load_detector: bool = True,
) -> dict[str, Any] | None:
    """Load local vision weights, optionally omitting the larger object detector.

    Keeping detector loading optional lets small-memory runtimes provide image
    classification without loading the additional EfficientDet SavedModel.
    """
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

    classifier = tf.keras.applications.MobileNetV3Small(
        input_shape=(IMAGE_SIDE, IMAGE_SIDE, 3),
        alpha=1.0,
        minimalistic=False,
        include_top=True,
        weights=None,
        include_preprocessing=True,
    )
    classifier.load_weights(weights_path)

    detector = None
    detector_error = None
    detector_path = directory / DETECTOR_DIRECTORY
    if not load_detector:
        detector_error = "disabled-by-config"
    elif (detector_path / "saved_model.pb").is_file():
        try:
            loaded_detector = tf.saved_model.load(str(detector_path))
            # TF Hub's EfficientDet module is callable. Keep the serving
            # signature as a fallback for SavedModels exposing signatures only.
            detector = loaded_detector
            if not callable(detector):
                detector = loaded_detector.signatures.get("serving_default")
            if detector is None:
                raise ValueError("SavedModel has no callable detector or serving_default signature.")
        except Exception as exc:
            detector_error = type(exc).__name__
    else:
        detector_error = "missing-detector-artifact"

    return {
        "classifier": classifier,
        "labels": labels,
        "detector": detector,
        "detector_load_error": detector_error,
    }


def _decode_image(image_bytes: bytes) -> Image.Image:
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is empty or exceeds the 3.5 MB recognition limit.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise ValueError("Only JPEG, PNG, and WebP images are supported for recognition.")
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are invalid or exceed the 20-megapixel limit.")
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded image could not be decoded safely.") from exc


def _detect_objects(detector: Any, image: Image.Image) -> list[dict[str, Any]]:
    image = image.copy()
    image.thumbnail((DETECTOR_MAX_SIDE, DETECTOR_MAX_SIDE), Image.Resampling.BICUBIC)
    pixels = np.asarray(image, dtype=np.uint8)[np.newaxis, ...]
    try:
        raw_output = detector(pixels)
    except Exception as exc:
        raise ValueError(f"Object detector inference failed: {type(exc).__name__}.") from exc
    output = normalize_detector_outputs(raw_output)

    boxes = _as_numpy(output["detection_boxes"])
    scores = _as_numpy(output["detection_scores"])
    classes = _as_numpy(output["detection_classes"])
    count_values = _as_numpy(output["num_detections"]).reshape(-1)
    if not count_values.size:
        raise ValueError("Object detector returned an empty detection count.")

    boxes = boxes[0] if boxes.ndim == 3 else boxes
    scores = scores[0] if scores.ndim == 2 else scores
    classes = classes[0] if classes.ndim == 2 else classes
    boxes = np.asarray(boxes).reshape(-1, 4)
    scores = np.asarray(scores).reshape(-1)
    classes = np.asarray(classes).reshape(-1)
    raw_count = float(count_values[0])
    if not math.isfinite(raw_count) or raw_count < 0:
        raise ValueError("Object detector returned an invalid detection count.")
    count = min(int(raw_count), len(boxes), len(scores), len(classes))

    detections: list[dict[str, Any]] = []
    for index in range(count):
        score = float(scores[index])
        class_value = float(classes[index])
        if not math.isfinite(score) or not OBJECT_SCORE_THRESHOLD <= score <= 1.0:
            continue
        if not math.isfinite(class_value):
            continue
        if not class_value.is_integer():
            continue
        class_id = int(class_value)
        label = COCO_LABELS.get(class_id)
        if label is None:
            continue

        ymin, xmin, ymax, xmax = (float(value) for value in boxes[index])
        coords = (ymin, xmin, ymax, xmax)
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coords):
            continue
        if ymin >= ymax or xmin >= xmax:
            continue

        detections.append({
            "label": label,
            "score": round(score, 5),
            "box": {
                "ymin": round(ymin, 5),
                "xmin": round(xmin, 5),
                "ymax": round(ymax, 5),
                "xmax": round(xmax, 5),
            },
        })
        if len(detections) >= MAX_OBJECT_DETECTIONS:
            break
    return detections


def classify_image_bytes(
    bundle: dict[str, Any] | tuple[Any, dict[int, str]],
    image_bytes: bytes,
) -> dict[str, Any]:
    image = _decode_image(image_bytes)
    # Tuple support is kept for third-party callers/tests that only have the
    # original classifier model. Production bundles use the three-part dict.
    if isinstance(bundle, tuple):
        classifier, labels = bundle
        detector = None
    else:
        classifier = bundle["classifier"]
        labels = bundle["labels"]
        detector = bundle.get("detector")

    classifier_image = ImageOps.fit(
        image,
        (IMAGE_SIDE, IMAGE_SIDE),
        method=Image.Resampling.BICUBIC,
    )
    pixels = np.asarray(classifier_image, dtype=np.float32)[np.newaxis, ...]
    output = classifier(pixels, training=False)
    scores = _as_numpy(output)[0]
    if scores.shape != (1000,) or not np.all(np.isfinite(scores)):
        raise ValueError("Image classification returned invalid scores.")

    top_indices = np.argsort(scores)[-5:][::-1]
    predictions = [
        {"label": labels[int(index)], "confidence": round(float(scores[int(index)]), 5)}
        for index in top_indices
    ]

    objects: list[dict[str, Any]] = []
    detection_error = None
    if detector is not None:
        try:
            objects = _detect_objects(detector, image)
        except (TypeError, ValueError, IndexError, OverflowError) as exc:
            detection_error = str(exc)[:240]

    limitations = [
        "Whole-image labels are candidate predictions, not guaranteed captions.",
        "Object boxes are approximate normalized image coordinates, not physical measurements.",
        "The detector is limited to its COCO-trained object categories.",
        "These models do not perform OCR or identify a person's identity.",
    ]
    if detector is None:
        limitations.append("The object-detection model is not loaded in this runtime.")
    if detection_error:
        limitations.append("Object detection did not complete for this image.")

    return {
        "model": "mobilenet-v3-small-imagenet",
        "detector_model": "efficientdet-lite0-coco" if detector is not None and not detection_error else None,
        "task": "image-classification-and-object-detection",
        "predictions": predictions,
        "objects": objects,
        "object_detection_available": detector is not None,
        "object_detection_completed": detector is not None and detection_error is None,
        "limitations": limitations,
    }
