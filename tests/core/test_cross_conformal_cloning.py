"""Fold orchestration clones the reference and isolates every training update."""

import numpy as np
import pytest

from deel.puncc.core import cross_conformal
from tests._utils import tensor, to_numpy


class TrackedPredictor:
    def __init__(self, initial_weight=3.0):
        self.initial_weight = initial_weight
        self.weight = np.array([initial_weight], dtype=np.float32)
        self.history = []

    def clone(self):
        return type(self)(self.initial_weight)

    def fit(self, X, y):
        self.weight[:] += float(np.mean(to_numpy(y)))
        self.history.append(tuple(np.asarray(to_numpy(y)).tolist()))
        return self

    def __call__(self, X):
        return tensor(np.full(len(X), self.weight[0], dtype=np.float32))


@pytest.mark.parametrize("fit_rounds", [1, 2])
def test_cross_conformal_always_clones_reference_and_preserves_other_folds(
    monkeypatch, fit_rounds
):
    reference = TrackedPredictor()
    reference.weight[:] = 17
    reference.history.append("reference state")
    reference_before = reference.weight.copy()
    sources, completed = [], []
    real_clone = cross_conformal.clone_model

    def checked_clone(model, *args, **kwargs):
        sources.append(model)
        cloned = real_clone(model, *args, **kwargs)
        assert cloned is not model
        assert not np.shares_memory(cloned.weight, model.weight)
        for other, _, _ in completed:
            assert cloned is not other
            assert not np.shares_memory(cloned.weight, other.weight)
            assert cloned.history is not other.history
        return cloned

    def assert_completed_unchanged():
        np.testing.assert_array_equal(reference.weight, reference_before)
        assert reference.history == ["reference state"]
        for other, weight, history in completed:
            np.testing.assert_array_equal(other.weight, weight)
            assert other.history == history

    def fit_fold(model, X, y):
        assert_completed_unchanged()
        model.fit(X, y)
        assert_completed_unchanged()
        completed.append((model, model.weight.copy(), list(model.history)))
        return model

    monkeypatch.setattr(cross_conformal, "clone_model", checked_clone)
    cp = cross_conformal.CVPlusRegressor(
        reference, K=3, random_state=0, fit_function=fit_fold
    )
    X, y = tensor(np.arange(9)[:, None], "float32"), tensor(np.arange(9), "float32")
    for _ in range(fit_rounds):
        assert cp.fit(X, y) is cp
        assert cp.len_calibr == 9 and len(cp._conformal_predictors) == 3
    assert len(sources) == 3 * fit_rounds
    assert all(source is reference for source in sources)
    assert_completed_unchanged()

    # A later in-place update must leave both the reference and other folds
    # unchanged. No assertion requires keeping or resetting initial weights.
    completed[0][0].weight[:] += 100
    completed[0][0].history.append("later update")
    for other, weight, history in completed[1:]:
        np.testing.assert_array_equal(other.weight, weight)
        assert other.history == history
    np.testing.assert_array_equal(reference.weight, reference_before)
    assert reference.history == ["reference state"]
