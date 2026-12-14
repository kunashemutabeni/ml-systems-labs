# Wraps the ONNX model. The service creates one of these at startup and reuses it.

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .preprocess import softmax, to_model_input

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"


class Classifier:
    load_count = 0  # lets the tests check the model is loaded only once

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.meta = json.loads((Path(model_dir) / "meta.json").read_text())
        opts = ort.SessionOptions()
        # one thread per request: the web server already runs requests in parallel
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(Path(model_dir) / self.meta["model_file"]), opts, providers=["CPUExecutionProvider"]
        )
        self.labels = self.meta["labels"]
        Classifier.load_count += 1

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """images in [0,1], shape (28,28) or (N,28,28) -> (N,10) probabilities."""
        x = to_model_input(images, self.meta["normalize_mean"], self.meta["normalize_std"])
        logits = self.session.run(None, {"input": x})[0]
        return softmax(logits)
