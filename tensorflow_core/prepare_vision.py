"""Prepare local MobileNet and EfficientDet-Lite0 vision artifacts at build time."""
from __future__ import annotations

import argparse
import io
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

try:
    from .vision import normalize_detector_outputs
except ImportError:  # Also support the direct-script build invocation.
    from vision import normalize_detector_outputs

EFFICIENTDET_URL = "https://tfhub.dev/tensorflow/efficientdet/lite0/detection/1?tf-hub-format=compressed"
MAX_COMPRESSED_MODEL_BYTES = 100 * 1024 * 1024
MAX_UNCOMPRESSED_MODEL_BYTES = 400 * 1024 * 1024
MAX_MODEL_ARCHIVE_MEMBERS = 5000


def prepare_classifier(output: Path) -> None:
    import tensorflow as tf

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
        "labels_bytes": (output / "imagenet_class_index.json").stat().st_size,
    })


def _safe_extract_model_archive(archive_file, destination: Path) -> None:
    """Extract a SavedModel tarball while rejecting links and path traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    total_bytes = 0

    with tarfile.open(fileobj=archive_file, mode="r:gz") as archive:
        members = archive.getmembers()
        if not members or len(members) > MAX_MODEL_ARCHIVE_MEMBERS:
            raise RuntimeError("EfficientDet archive has an invalid number of entries.")

        checked: list[tuple[tarfile.TarInfo, Path]] = []
        for member in members:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or any(part in {"..", ""} for part in relative.parts):
                raise RuntimeError("EfficientDet archive contains an unsafe file path.")
            if not (member.isdir() or member.isfile()):
                raise RuntimeError("EfficientDet archive contains a non-regular file entry.")
            if member.size < 0:
                raise RuntimeError("EfficientDet archive contains an invalid file size.")

            total_bytes += member.size
            if total_bytes > MAX_UNCOMPRESSED_MODEL_BYTES:
                raise RuntimeError("EfficientDet archive exceeds the uncompressed size limit.")

            target = destination.joinpath(*relative.parts)
            try:
                target.resolve(strict=False).relative_to(root)
            except ValueError as exc:
                raise RuntimeError("EfficientDet archive entry escapes the model directory.") from exc
            checked.append((member, target))

        for member, target in checked:
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError("EfficientDet archive contains an unreadable file.")
            with source, target.open("wb") as output_file:
                shutil.copyfileobj(source, output_file, length=1024 * 1024)

    saved_model = destination / "saved_model.pb"
    if not saved_model.is_file() or saved_model.stat().st_size <= 0:
        raise RuntimeError("EfficientDet archive did not contain a root SavedModel.")


def _download_efficientdet(destination: Path) -> None:
    request = Request(
        EFFICIENTDET_URL,
        headers={"User-Agent": "Ori-Model-Builder/1.0"},
    )
    from tempfile import SpooledTemporaryFile

    with urlopen(request, timeout=180) as response:
        archive_size = response.headers.get("Content-Length")
        if archive_size is not None and int(archive_size) > MAX_COMPRESSED_MODEL_BYTES:
            raise RuntimeError("EfficientDet download exceeds the compressed model size limit.")

        with SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b") as archive_file:
            received = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > MAX_COMPRESSED_MODEL_BYTES:
                    raise RuntimeError("EfficientDet download exceeds the compressed model size limit.")
                archive_file.write(chunk)

            if received == 0:
                raise RuntimeError("EfficientDet download was empty.")
            archive_file.seek(0)
            _safe_extract_model_archive(archive_file, destination)


def prepare_detector(output: Path) -> None:
    import tensorflow as tf

    detector_path = output / "efficientdet-lite0"
    if detector_path.exists():
        shutil.rmtree(detector_path)
    _download_efficientdet(detector_path)

    # Smoke-test the exact local artifact that inference will load. No Hub
    # package, model URL, or network access is needed during user requests.
    detector = tf.saved_model.load(str(detector_path))
    infer = detector if callable(detector) else detector.signatures.get("serving_default")
    if infer is None:
        raise RuntimeError("EfficientDet-Lite0 has no callable SavedModel inference interface.")
    sample = tf.zeros((1, 320, 320, 3), dtype=tf.uint8)
    try:
        outputs = normalize_detector_outputs(infer(sample))
    except (TypeError, ValueError) as exc:
        signatures = sorted(getattr(detector, "signatures", {}).keys())
        raise RuntimeError(
            "EfficientDet-Lite0 smoke test could not normalize model outputs; "
            f"available signatures: {signatures}. {exc}"
        ) from exc

    # Catch an incompatible export before caching it. Runtime parsing performs
    # the detailed shape, count, score, category, and box validation.
    for key in ("detection_boxes", "detection_scores", "detection_classes", "num_detections"):
        if outputs[key] is None:
            raise RuntimeError(f"EfficientDet-Lite0 returned an empty {key} tensor.")

    saved_model = detector_path / "saved_model.pb"
    print({
        "model": "efficientdet-lite0-coco",
        "saved_model_bytes": saved_model.stat().st_size,
        "output_interface": "four-tensor tuple or named mapping",
        "source": EFFICIENTDET_URL.split("?")[0],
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
