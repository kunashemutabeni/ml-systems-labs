# Input checks and preprocessing. Kept separate from FastAPI so they can be unit tested.

import hashlib

import numpy as np

SHAPE = (28, 28)


class InputError(ValueError):
    """Bad input from the client. The API turns this into a 400."""


def validate_image(raw) -> np.ndarray:
    """28x28 nested list of floats in [0, 1] -> float32 array, or InputError."""
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a 28x28 list of numbers (rows must all have 28 values)")
    if arr.shape != SHAPE:
        raise InputError(f"image must have shape [28, 28], got {list(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0.0 or hi > 1.0:
        raise InputError(f"pixel values must be in [0, 1] (pixel / 255); got min {lo:.4g}, max {hi:.4g}")
    return arr


def to_model_input(images: np.ndarray, mean: float, std: float) -> np.ndarray:
    """(28,28) or (N,28,28) in [0,1] -> (N,1,28,28) standardized like in training."""
    x = np.asarray(images, dtype=np.float32).reshape(-1, 1, *SHAPE)
    return ((x - mean) / std).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def input_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]
