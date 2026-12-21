import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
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
        return values


class VisionClassifierTests(unittest.TestCase):
    def setUp(self):
        self.bundle = (
            FakeModel(),
            {index: f"label {index}" for index in range(1000)},
        )

    def test_classifier_returns_ranked_probabilities_and_caveats(self):
        result = classify_image_bytes(self.bundle, image_bytes())
        self.assertEqual(result["task"], "single-label-image-classification")
        self.assertEqual(result["predictions"][0], {"label": "label 281", "confidence": 0.8})
        self.assertEqual(len(result["predictions"]), 5)
        self.assertTrue(result["limitations"])

    def test_classifier_rejects_unsupported_image_format(self):
        with self.assertRaises(ValueError):
            classify_image_bytes(self.bundle, image_bytes("BMP"))

    def test_classifier_rejects_invalid_image_bytes(self):
        with self.assertRaises(ValueError):
            classify_image_bytes(self.bundle, b"not an image")

    def test_loader_requires_complete_local_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(load_vision_bundle(Path(directory)))

    def test_loader_rejects_incomplete_class_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mobilenet_v3_small.weights.h5").write_bytes(b"weights")
            (root / "imagenet_class_index.json").write_text(
                json.dumps({"0": [0, "label"]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_vision_bundle(root)


if __name__ == "__main__":
    unittest.main()
