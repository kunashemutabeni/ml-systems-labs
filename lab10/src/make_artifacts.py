# Lab 10 step 1: freeze the final model artifact and the fixed data the tests and drift check use.
# Run once locally (needs torchvision + the Fashion-MNIST download). CI only reads the outputs.
#   model/cnn.onnx                 final model (Lab 3 CNN exported to ONNX in Lab 8)
#   model/meta.json                input/output schema, normalization, regression threshold
#   fixtures/test_1000.npz         fixed 1000 test images (uint8) + labels, seed 42
#   fixtures/reference_means.npy   per-image mean pixel of all 60k training images (drift reference)

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from torchvision import datasets

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parent

LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def main():
    (LAB / "model").mkdir(exist_ok=True)
    (LAB / "fixtures").mkdir(exist_ok=True)

    shutil.copy(ROOT / "lab08" / "results" / "cnn.onnx", LAB / "model" / "cnn.onnx")
    variants = pd.read_csv(ROOT / "lab08" / "results" / "variants.csv")
    lab8_acc = float(variants.loc[variants.variant == "onnx_fp32_ort", "test_acc"].iloc[0])

    meta = {
        "model_file": "cnn.onnx",
        "model_version": "cnn-fp32-onnx-v1",
        "source": "Lab 3 CNN weights, exported to ONNX in Lab 8 (onnx_fp32_ort variant)",
        "input_schema": {
            "field": "image",
            "shape": [28, 28],
            "dtype": "float32",
            "range": [0.0, 1.0],
            "meaning": "grayscale pixels divided by 255 (0 = black, 1 = white)",
        },
        "output_schema": {"probabilities": "10 floats summing to 1, one per class", "labels": LABELS},
        "normalize_mean": 0.2860,
        "normalize_std": 0.3530,
        "lab8_test_accuracy": round(lab8_acc, 4),
        "regression_threshold": round(lab8_acc - 0.02, 4),
        "labels": LABELS,
    }
    (LAB / "model" / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    test = datasets.FashionMNIST(ROOT / "data", train=False, download=True)
    idx = np.random.default_rng(42).choice(len(test), size=1000, replace=False)
    np.savez_compressed(
        LAB / "fixtures" / "test_1000.npz",
        images=test.data.numpy()[idx],
        labels=test.targets.numpy()[idx],
        indices=idx,
    )

    train = datasets.FashionMNIST(ROOT / "data", train=True, download=True)
    means = (train.data.numpy().astype(np.float32) / 255.0).mean(axis=(1, 2))
    np.save(LAB / "fixtures" / "reference_means.npy", means.astype(np.float32))

    print(json.dumps(meta, indent=2))
    print("reference mean pixel: mean", means.mean().round(4), "std", means.std().round(4))


if __name__ == "__main__":
    main()
