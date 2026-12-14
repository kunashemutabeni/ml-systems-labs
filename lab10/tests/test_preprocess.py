import numpy as np
import pytest

from service.preprocess import InputError, input_hash, softmax, to_model_input, validate_image


def test_valid_image_passes():
    arr = validate_image(np.full((28, 28), 0.5).tolist())
    assert arr.shape == (28, 28) and arr.dtype == np.float32


def test_edges_of_range_allowed():
    img = np.zeros((28, 28))
    img[0, 0] = 1.0
    validate_image(img.tolist())


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (784,), (1, 28, 28), (28, 28, 3)])
def test_wrong_shape_rejected(shape):
    with pytest.raises(InputError, match="shape"):
        validate_image(np.zeros(shape).tolist())


def test_ragged_rows_rejected():
    rows = [[0.0] * 28 for _ in range(28)]
    rows[5] = [0.0] * 20
    with pytest.raises(InputError):
        validate_image(rows)


@pytest.mark.parametrize("bad", [-0.01, 1.01, 255.0])
def test_out_of_range_rejected(bad):
    img = np.zeros((28, 28))
    img[3, 3] = bad
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        validate_image(img.tolist())


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[0, 0] = np.nan
    with pytest.raises(InputError, match="NaN"):
        validate_image(img.tolist())


def test_normalization_matches_training():
    x = to_model_input(np.full((28, 28), 0.2860, dtype=np.float32), 0.2860, 0.3530)
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32
    assert np.allclose(x, 0.0, atol=1e-6)
    one = to_model_input(np.ones((28, 28)), 0.2860, 0.3530)
    assert np.allclose(one, (1 - 0.2860) / 0.3530)


def test_batch_shape():
    assert to_model_input(np.zeros((5, 28, 28)), 0.0, 1.0).shape == (5, 1, 28, 28)


def test_softmax_sums_to_one():
    p = softmax(np.array([[1000.0, 0.0, -5.0], [0.1, 0.2, 0.3]]))
    assert np.allclose(p.sum(axis=1), 1.0) and np.isfinite(p).all()


def test_hash_is_stable_and_sensitive():
    a = np.zeros((28, 28), dtype=np.float32)
    b = a.copy()
    b[0, 0] = 0.1
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)
