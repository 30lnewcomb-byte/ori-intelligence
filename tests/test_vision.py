import io
import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from tensorflow_core.vision import classify_image_bytes, load_vision_bundle


def image_bytes(format_name="PNG"):
    image = Image.new("RGB", (32, 24), (40, 100, 180))
    output = io.BytesIO()
    image.save(output, format=format_name)
    return output.getvalue()


class FakeModel:
    def __call__(self, pixels, training=False):
        values = np.zeros((1, 1000), dtype=np.float32)
        values[0, 281] = 0.8
        values[0, 282] = 0.1
        values[0, 285] = 0.05
        values[0, 286] = 0.03
        values[0, 280] = 0.02
        return tf.convert_to_tensor(values)


def test_classifier_returns_ranked_probabilities_and_caveats():
    labels = {index: f"label {index}" for index in range(1000)}
    result = classify_image_bytes((FakeModel(), labels), image_bytes())
    assert result["task"] == "single-label-image-classification"
    assert result["predictions"][0] == {"label": "label 281", "confidence": 0.8}
    assert len(result["predictions"]) == 5
    assert result["limitations"]


def test_classifier_rejects_unsupported_image_format():
    labels = {index: f"label {index}" for index in range(1000)}
    with pytest.raises(ValueError):
        classify_image_bytes((FakeModel(), labels), image_bytes("BMP"))


def test_classifier_rejects_invalid_image_bytes():
    labels = {index: f"label {index}" for index in range(1000)}
    with pytest.raises(ValueError):
        classify_image_bytes((FakeModel(), labels), b"not an image")


def test_loader_requires_complete_local_artifacts(tmp_path: Path):
    assert load_vision_bundle(tmp_path) is None


def test_loader_rejects_incomplete_class_index(tmp_path: Path):
    (tmp_path / "mobilenet_v3_small.weights.h5").write_bytes(b"weights")
    (tmp_path / "imagenet_class_index.json").write_text(json.dumps({"0": [0, "label"]}))
    with pytest.raises(ValueError):
        load_vision_bundle(tmp_path)
