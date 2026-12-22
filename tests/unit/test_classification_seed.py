# -*- coding: utf-8 -*-
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np
import pytest

from deel.puncc.classification import RAPS, ClassConditionalLAC
from tests._utils import tensor, to_numpy
from tests._seed import classification_data, ProbabilityModel


def test_class_conditional_lac_includes_missing_classes():
    # Class 2 is never observed in calibration.
    # Its quantile is +inf, so it must remain in prediction sets.
    def fixed_probabilities(X):
        return tensor(
            np.tile(
                np.array([[0.55, 0.35, 0.10]], dtype=np.float32),
                (len(X), 1),
            )
        )

    cp = ClassConditionalLAC(model=fixed_probabilities)

    X_calib = tensor(np.arange(30, dtype=np.float32)[:, None])
    y_calib = tensor(np.tile([0, 1], 15), "int32")

    cp.calibrate(X_calib, y_calib)

    result = cp.predict(
        tensor([[0.0], [1.0]], "float32"),
        alpha=0.2,
    )

    assert all(2 in to_numpy(labels) for labels in result.prediction_set)


def test_nonrandomized_aps_scores(classification_data):
    (X_fit, y_fit), (X_calib, y_calib), _ = classification_data

    # APS without randomization is RAPS with lambda=0.
    cp = RAPS(
        model=ProbabilityModel(),
        lambd=0,
        k_reg=1,
        rand=False,
    )
    cp.fit(X_fit, y_fit)
    cp.calibrate(X_calib, y_calib)

    probabilities = to_numpy(cp.model(X_calib))
    true_probabilities = probabilities[np.arange(len(y_calib)), to_numpy(y_calib)]

    # Sum probability mass of classes ranked before the true class,
    # then add the true class probability.
    higher_ranked = probabilities > true_probabilities[:, None]
    expected = (
        np.sum(
            np.where(higher_ranked, probabilities, 0),
            axis=1,
        )
        + true_probabilities
    )

    np.testing.assert_allclose(
        to_numpy(cp.calibration_context.nc_scores),
        expected,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lambd": -0.1},
        {"k_reg": -1},
    ],
)
def test_raps_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RAPS(model=ProbabilityModel(), **kwargs)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_raps_prediction_does_not_replay_calibration_draws(dtype):
    # At p=1 the calibration scores are exactly the boundary draws. If the
    # streams restart, every draw exceeds its own slightly reduced threshold.
    cp = RAPS(model=lambda p: p, random_state=42)
    p = tensor(np.ones((64, 1)), dtype)
    q = cp.nc_score_function(p, tensor(np.zeros(64), "int32"))
    sets = cp.pred_set_function(p, q - 0.01)
    assert {len(s) for s in sets} == {0, 1}
