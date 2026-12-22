"""Small deterministic bootstrap ensembles with known OOB predictions."""

import numpy as np
import pytest

from deel.puncc import ops
from deel.puncc.core.ensemble import BootstrapEnsemble
from deel.puncc.core.samplers import BootstrapSample
from tests._utils import tensor, to_numpy


class ConstantModel:
    def __init__(self, value=0):
        self.value = value

    def fit(self, X, y, **kwargs):
        self.value = float(ops.item(ops.mean(y)))
        return self

    def __call__(self, X):
        return ops.ones((len(X),), dtype="float32") * self.value

    def clone(self):
        return type(self)(self.value)


def fixed_samples(n_samples, n_resamples):
    for train, oob in [([0, 0], [1]), ([1, 1], [0])][:n_resamples]:
        yield BootstrapSample(tensor(train, "int32"), tensor(oob, "int32"))


@pytest.mark.parametrize(
    "aggregation,expected", [("mean", [3, 3]), ("median", [3, 3]), (ops.max, [4, 4])]
)
def test_ensemble_known_oob_predictions(aggregation, expected):
    X, y = tensor([[0], [1]], "float32"), tensor([2, 4], "float32")
    cp = BootstrapEnsemble(
        ConstantModel(), B=2, sampler=fixed_samples, aggregation=aggregation
    ).fit(X, y)
    np.testing.assert_allclose(to_numpy(cp.predict_members(X)), [[2, 2], [4, 4]])
    np.testing.assert_allclose(to_numpy(cp.predict_oob_training(X)), [4, 2])
    np.testing.assert_allclose(to_numpy(cp.predict_leave_one_out(X)), [[4, 4], [2, 2]])
    np.testing.assert_allclose(to_numpy(cp(X)), expected)
    with pytest.raises(ValueError, match="all original"):
        cp.predict_oob_training(X[:1])


@pytest.mark.parametrize(
    "kwargs", [{"B": 0}, {"B": True}, {"aggregation": "bad"}, {"aggregation": 3}]
)
def test_ensemble_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BootstrapEnsemble(ConstantModel(), **kwargs)


def test_ensemble_input_and_prediction_validation():
    cp = BootstrapEnsemble(ConstantModel(), B=2, sampler=fixed_samples)
    with pytest.raises(RuntimeError, match="fitted"):
        cp.predict([1])
    for X, y in [([], []), ([0, 1], [1]), ([0, 1], tensor([[1, 2], [3, 4]]))]:
        with pytest.raises(ValueError):
            cp.fit(X, y)
    with pytest.raises(ValueError, match="exactly"):
        BootstrapEnsemble(ConstantModel(), B=3, sampler=fixed_samples).fit(
            [0, 1], [1, 2]
        )
    with pytest.raises(ValueError, match="out-of-bag"):
        BootstrapEnsemble(ConstantModel(), B=1, sampler=fixed_samples).fit(
            [0, 1], [1, 2]
        )
    for values in [tensor([np.inf]), tensor([[1, 2]])]:
        with pytest.raises(ValueError):
            cp._prediction_vector(values, 1)
    np.testing.assert_array_equal(
        to_numpy(cp._prediction_vector(tensor([[1], [2]]), 2)), [1, 2]
    )
    cp.aggregation = lambda x, axis: x
    with pytest.raises(ValueError, match="reduce axis"):
        cp._aggregate(tensor([[1, 2], [3, 4]]))


def test_ensemble_fit_callback_contract():
    X, y = tensor([[0], [1]], "float32"), tensor([2, 4], "float32")
    cp = BootstrapEnsemble(
        ConstantModel(),
        B=2,
        sampler=fixed_samples,
        fit_function=lambda model, X, y: model.fit(X, y),
    ).fit(X, y)
    np.testing.assert_allclose(to_numpy(cp.predict(X)), [3, 3])
    with pytest.raises(TypeError, match="return"):
        BootstrapEnsemble(
            ConstantModel(), B=2, sampler=fixed_samples, fit_function=lambda *args: None
        ).fit(X, y)

    class PredictionOnly:
        def __call__(self, X):
            return X

        def clone(self):
            return type(self)()

    with pytest.raises(NotImplementedError, match="fit method"):
        BootstrapEnsemble(PredictionOnly(), B=2, sampler=fixed_samples).fit(X, y)
