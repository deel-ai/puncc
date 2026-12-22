"""Calibration persistence and reset on refit for a custom predictor."""

import numpy as np

from deel.puncc.core.predictors import IDPredictor
from tests._conformal import SizedConformal
from tests._utils import tensor, to_numpy


def test_conformal_fit_callbacks_and_persistence(tmp_path):
    X = tensor([1, 2], "float32")
    cp = SizedConformal(IDPredictor()).calibrate(X, X)
    test = tensor([3, 4], "float32")
    assert cp.predict(
        test, 0.5, alpha_correction=lambda a: a / 2
    ).prediction_set.shape == (2,)
    path = tmp_path / "state.pkl"
    cp.save(path)
    restored = SizedConformal.load(path, IDPredictor())
    assert restored.len_calibr == 2
    np.testing.assert_array_equal(
        to_numpy(restored.predict(test, 0.5).prediction_set), [5, 6]
    )
    assert cp.fit(X, X) is cp and cp.len_calibr == 0
