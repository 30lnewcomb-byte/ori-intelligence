import io
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from tensorflow_core.vision import (
    classify_image_bytes,
    load_vision_bundle,
    normalize_detector_outputs,
)
from tensorflow_core.prepare_vision import _safe_extract_model_archive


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

    def test_detector_accepts_the_documented_four_tensor_tuple(self):
        class TupleDetector:
            def __call__(self, pixels):
                return (
                    np.array([[
                        [0.10, 0.20, 0.60, 0.70],
                        [0.50, 0.05, 0.90, 0.40],
                    ]], dtype=np.float32),
                    np.array([[0.91, 0.82]], dtype=np.float32),
                    np.array([[1, 17]], dtype=np.float32),
                    np.array([2], dtype=np.float32),
                )

        bundle = dict(self.bundle)
        bundle["detector"] = TupleDetector()
        result = classify_image_bytes(bundle, image_bytes())

        self.assertEqual([item["label"] for item in result["objects"]], ["person", "cat"])
        self.assertTrue(result["object_detection_completed"])

    def test_detector_output_mapping_normalizes_tensor_names(self):
        output = {
            "StatefulPartitionedCall/detection_boxes:0": np.zeros((1, 0, 4)),
            "StatefulPartitionedCall/detection_scores:0": np.zeros((1, 0)),
            "StatefulPartitionedCall/detection_classes:0": np.zeros((1, 0)),
            "StatefulPartitionedCall/num_detections:0": np.array([0]),
        }
        normalized = normalize_detector_outputs(output)
        self.assertEqual(
            set(normalized),
            {"detection_boxes", "detection_scores", "detection_classes", "num_detections"},
        )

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

    def test_detector_marks_empty_successful_run_as_completed(self):
        class EmptyDetector:
            def __call__(self, pixels):
                return {
                    "detection_boxes": np.zeros((1, 0, 4), dtype=np.float32),
                    "detection_scores": np.zeros((1, 0), dtype=np.float32),
                    "detection_classes": np.zeros((1, 0), dtype=np.float32),
                    "num_detections": np.array([0], dtype=np.float32),
                }
        bundle = dict(self.bundle)
        bundle["detector"] = EmptyDetector()
        result = classify_image_bytes(bundle, image_bytes())
        self.assertEqual(result["objects"], [])
        self.assertTrue(result["object_detection_completed"])

    def test_detector_failure_keeps_image_classification_available(self):
        class BrokenDetector:
            def __call__(self, pixels):
                raise RuntimeError("kernel unavailable")
        bundle = dict(self.bundle)
        bundle["detector"] = BrokenDetector()
        result = classify_image_bytes(bundle, image_bytes())
        self.assertEqual(len(result["predictions"]), 5)
        self.assertEqual(result["objects"], [])
        self.assertTrue(result["object_detection_available"])
        self.assertFalse(result["object_detection_completed"])

    def test_detector_rejects_fractional_class_ids_and_invalid_count(self):
        class FractionalDetector:
            def __call__(self, pixels):
                return {
                    "detection_boxes": np.array([[[0.1, 0.2, 0.5, 0.6]]]),
                    "detection_scores": np.array([[0.9]]),
                    "detection_classes": np.array([[1.5]]),
                    "num_detections": np.array([1.0]),
                }
        bundle = dict(self.bundle)
        bundle["detector"] = FractionalDetector()
        result = classify_image_bytes(bundle, image_bytes())
        self.assertEqual(result["objects"], [])

        class InvalidCountDetector(FractionalDetector):
            def __call__(self, pixels):
                output = super().__call__(pixels)
                output["num_detections"] = np.array([np.nan])
                return output
        bundle["detector"] = InvalidCountDetector()
        result = classify_image_bytes(bundle, image_bytes())
        self.assertFalse(result["object_detection_completed"])
        self.assertEqual(len(result["predictions"]), 5)

    def test_loader_requires_complete_local_classifier_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(load_vision_bundle(Path(directory)))

    def test_loader_can_skip_detector_for_memory_constrained_runtime(self):
        class FakeClassifier:
            def load_weights(self, path):
                self.loaded_path = path

        classifier = FakeClassifier()
        fake_tensorflow = ModuleType("tensorflow")
        fake_tensorflow.keras = SimpleNamespace(
            applications=SimpleNamespace(
                MobileNetV3Small=lambda **kwargs: classifier,
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mobilenet_v3_small.weights.h5").write_bytes(b"weights")
            labels = {
                str(index): [index, f"class_{index}"]
                for index in range(1000)
            }
            (root / "imagenet_class_index.json").write_text(
                json.dumps(labels),
                encoding="utf-8",
            )
            detector_dir = root / "efficientdet-lite0"
            detector_dir.mkdir()
            (detector_dir / "saved_model.pb").write_bytes(b"saved model")

            with patch.dict("sys.modules", {"tensorflow": fake_tensorflow}):
                bundle = load_vision_bundle(root, load_detector=False)

        self.assertIs(bundle["classifier"], classifier)
        self.assertIsNone(bundle["detector"])
        self.assertEqual(bundle["detector_load_error"], "disabled-by-config")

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

    def test_saved_model_archive_extracts_expected_files(self):
        archive_bytes = io.BytesIO()
        with __import__("tarfile").open(fileobj=archive_bytes, mode="w:gz") as archive:
            for name, data in [
                ("./saved_model.pb", b"saved model"),
                ("./variables/variables.index", b"index"),
            ]:
                info = __import__("tarfile").TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        archive_bytes.seek(0)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "detector"
            _safe_extract_model_archive(archive_bytes, root)
            self.assertEqual((root / "saved_model.pb").read_bytes(), b"saved model")
            self.assertEqual((root / "variables" / "variables.index").read_bytes(), b"index")

    def test_saved_model_archive_rejects_path_traversal(self):
        archive_bytes = io.BytesIO()
        with __import__("tarfile").open(fileobj=archive_bytes, mode="w:gz") as archive:
            info = __import__("tarfile").TarInfo("../outside.txt")
            payload = b"bad"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        archive_bytes.seek(0)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "unsafe file path"):
                _safe_extract_model_archive(archive_bytes, Path(directory) / "detector")
            self.assertFalse((Path(directory) / "outside.txt").exists())

    def test_saved_model_archive_rejects_symbolic_links(self):
        archive_bytes = io.BytesIO()
        with __import__("tarfile").open(fileobj=archive_bytes, mode="w:gz") as archive:
            info = __import__("tarfile").TarInfo("link")
            info.type = __import__("tarfile").SYMTYPE
            info.linkname = "../outside.txt"
            archive.addfile(info)
        archive_bytes.seek(0)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "non-regular file"):
                _safe_extract_model_archive(archive_bytes, Path(directory) / "detector")


if __name__ == "__main__":
    unittest.main()
