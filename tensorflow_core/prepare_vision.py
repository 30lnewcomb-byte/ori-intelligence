"""Prepare local MobileNet and EfficientDet-Lite0 vision artifacts at build time."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import tensorflow as tf

EFFICIENTDET_URL = "https://tfhub.dev/tensorflow/efficientdet/lite0/detection/1"


def prepare_classifier(output: Path) -> None:
    model = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        alpha=1.0,
        minimalistic=False,
        include_top=True,
        weights="imagenet",
        include_preprocessing=True,
    )
    weights_path = output / "mobilenet_v3_small.weights.h5"
    model.save_weights(weights_path)

    labels_path = tf.keras.utils.get_file(
        "imagenet_class_index.json",
        origin="https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json",
        cache_subdir="datasets",
    )
    shutil.copyfile(labels_path, output / "imagenet_class_index.json")
    print({
        "model": "mobilenet-v3-small-imagenet",
        "parameters": int(model.count_params()),
        "weights_bytes": weights_path.stat().st_size,
    })


def prepare_detector(output: Path) -> None:
    # tensorflow-hub is used only during image preparation. Production inference
    # loads the local SavedModel and does not fetch code or weights from the web.
    import tensorflow_hub as hub

    resolved_path = Path(hub.resolve(EFFICIENTDET_URL))
    source_model = resolved_path / "saved_model.pb"
    if not source_model.is_file() or source_model.stat().st_size <= 0:
        raise RuntimeError("EfficientDet-Lite0 download did not contain saved_model.pb.")

    detector_path = output / "efficientdet-lite0"
    if detector_path.exists():
        shutil.rmtree(detector_path)
    shutil.copytree(resolved_path, detector_path)
    saved_model = detector_path / "saved_model.pb"

    # Validate the copied model and its output contract during preparation,
    # rather than discovering a broken export on the first user upload.
    detector = tf.saved_model.load(str(detector_path))
    infer = detector if callable(detector) else detector.signatures.get("serving_default")
    if infer is None:
        raise RuntimeError("EfficientDet-Lite0 has no callable SavedModel inference interface.")
    sample = tf.zeros((1, 320, 320, 3), dtype=tf.uint8)
    result = infer(sample)
    required = {"detection_boxes", "detection_scores", "detection_classes", "num_detections"}
    if not isinstance(result, dict) or not required.issubset(result):
        raise RuntimeError("EfficientDet-Lite0 output is missing required detection tensors.")
    if not saved_model.is_file() or saved_model.stat().st_size <= 0:
        raise RuntimeError("EfficientDet-Lite0 did not produce a complete local SavedModel.")
    print({
        "model": "efficientdet-lite0-coco",
        "saved_model_bytes": saved_model.stat().st_size,
        "source": EFFICIENTDET_URL,
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    prepare_classifier(output)
    prepare_detector(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
