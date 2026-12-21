"""Prepare the local MobileNetV3Small ImageNet checkpoint once at build time."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import tensorflow as tf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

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
        "input_shape": [224, 224, 3],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
