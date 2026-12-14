# Regression test: the deployed model must keep its accuracy on a fixed 1000-image test set.
# Threshold = Lab 8 accuracy of the deployed variant - 0.02 (stored in model/meta.json).

from service.model import Classifier


def test_accuracy_on_fixed_1000(fixed_test_set):
    images, labels = fixed_test_set
    model = Classifier()
    acc = float((model.predict_proba(images).argmax(1) == labels).mean())
    threshold = model.meta["regression_threshold"]
    print(f"accuracy on fixed 1000 = {acc:.4f}, threshold = {threshold}")
    assert len(labels) == 1000
    assert acc >= threshold, f"accuracy {acc:.4f} fell below threshold {threshold}"
