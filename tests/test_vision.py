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


class FakeClassifier:
    def __call__(self, pixels, training=False):
        values = np.zeros((1, 1000), dtype=np.float32)
        values[0, 281] = 0.8
        values[0, 282] = 0.1
        values[0, 285] = 0.05
        values[0, 286] = 0.03
        values[0, 280] = 0.02
        return values


class FakeDetector:
    def __call__(self, pixels):
        assert pixels.dtype == np.uint8
        assert max(pixels.shape[1:3]) <= 512
        return {
            "detection_boxes": np.array([[
                [0.10, 0.20, 0.60, 0.70],
                [0.50, 0.05, 0.90, 0.40],
            ]], dtype=np.float32),
            "detection_scores": np.array([[0.91, 0.82]], dtype=np.float32),
            "detection_classes": np.array([[1, 17]], dtype=np.float32),
            "num_detections": np.array([2], dtype=np.float32),
        }


class VisionRecognitionTests(unittest.TestCase):
    def setUp(self):
        self.bundle = {
            "classifier": FakeClassifier(),
            "labels": {index: f"label {index}" for index in range(1000)},
            "detector": FakeDetector(),
        }

    def test_returns_ranked_labels_and_multiple_localized_objects(self):
        result = classify_image_bytes(self.bundle, image_bytes())
        self.assertEqual(result["task"], "image-classification-and-object-detection")
        self.assertEqual(result["predictions"][0], {"label": "label 281", "confidence": 0.8})
        self.assertEqual(result["objects"][0]["label"], "person")
        self.assertEqual(result["objects"][1]["label"], "cat")
        self.assertEqual(result["objects"][0]["box"], {
            "ymin": 0.1, "xmin": 0.2, "ymax": 0.6, "xmax": 0.7,
        })
        self.assertEqual(result["detector_model"], "efficientdet-lite0-coco")

    def test_classifier_only_bundle_does_not_invent_object_locations(self):
        bundle = {
            "classifier": FakeClassifier(),
            "labels": self.bundle["labels"],
            "detector": None,
        }
        result = classify_image_bytes(bundle, image_bytes())
        self.assertEqual(result["objects"], [])
        self.assertFalse(result["object_detection_available"])
        self.assertTrue(any("not loaded" in item for item in result["limitations"]))

    def test_classifier_rejects_unsupported_image_format(self):
        with self.assertRaises(ValueError):
            classify_image_bytes(self.bundle, image_bytes("BMP"))

    def test_classifier_rejects_invalid_image_bytes(self):
        with self.assertRaises(ValueError):
            classify_image_bytes(self.bundle, b"not an image")

    def test_detector_skips_invalid_boxes_and_low_scores(self):
        class InvalidBoxDetector:
            def __call__(self, pixels):
                return {
                    "detection_boxes": np.array([[
                        [0.1, 0.2, 0.5, 0.6],
                        [0.8, 0.5, 0.2, 0.9],
                    ]]),
                    "detection_scores": np.array([[0.1, 0.9]]),
                    "detection_classes": np.array([[1, 17]]),
                    "num_detections": np.array([2]),
                }
        bundle = dict(self.bundle)
        bundle["detector"] = InvalidBoxDetector()
        result = classify_image_bytes(bundle, image_bytes())
        self.assertEqual(result["objects"], [])

    def test_detector_skips_unknown_class_ids(self):
        class UnknownDetector:
            def __call__(self, pixels):
                return {
                    "detection_boxes": np.array([[[0.1, 0.2, 0.5, 0.6]]]),
                    "detection_scores": np.array([[0.9]]),
                    "detection_classes": np.array([[999]]),
                    "num_detections": np.array([1]),
                }
        bundle = dict(self.bundle)
        bundle["detector"] = UnknownDetector()
        result = classify_image_bytes(bundle, image_bytes())
        self.assertEqual(result["objects"], [])

    def test_loader_requires_complete_local_classifier_artifacts(self):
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
