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
from sklearn.linear_model import LinearRegression

from deel.puncc.core.predictors import SklearnWrapper
from deel.puncc.regression.sequential import EnbPIRegressor
from deel.puncc.regression.split import LeverageWeightedCP
from deel.puncc.core.calibration import CalibrationContext
from tests._utils import tensor, to_numpy
from tests._seed import regression_data


def test_leverage_weighted_cp_requires_leverage_fit(regression_data):
    (X_fit, y_fit), (X_calib, y_calib), _ = regression_data

    pretrained_model = SklearnWrapper(
        LinearRegression().fit(to_numpy(X_fit), to_numpy(y_fit))
    )
    cp = LeverageWeightedCP(model=pretrained_model)

    with pytest.raises(
        RuntimeError,
        match=r"fit\(\) or fit_leverage\(\)",
    ):
        cp.calibrate(X_calib, y_calib)


def test_enbpi_conformalize_uses_signed_residuals():
    # Known signed residuals, including asymmetric extremes.
    residuals = np.array(
        [-10.0, -5.0, -4.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 100.0, 101.0],
        dtype=np.float32,
    )
    residuals = tensor(residuals, "float32")

    cp = EnbPIRegressor(
        model=SklearnWrapper(LinearRegression()),
        beta_grid_size=4,
    )

    context = cp.compute_calibration_state(
        CalibrationContext(
            y_calib=residuals,
            y_pred=tensor(np.zeros_like(to_numpy(residuals)), "float32"),
        )
    )

    np.testing.assert_allclose(
        to_numpy(context.residuals),
        to_numpy(residuals),
    )

    prediction = np.array([10.0, 20.0], dtype=np.float32)
    prediction = tensor(prediction, "float32")

    result = cp.conformalize(
        prediction,
        alpha=0.3,
        calibration_context=context,
    )

    # beta grid: [0.0, 0.1, 0.2, 0.3].
    #
    # The inverse empirical CDF gives candidate offsets:
    # beta=0.0: [-10,   4] (width 14)
    # beta=0.1: [ -5,   6] (width 11) <- narrowest
    # beta=0.2: [ -4, 100] (width 104)
    # beta=0.3: [  0, 101] (width 101)
    #
    # The selected interval is prediction + [-5, 6].
    np.testing.assert_allclose(
        to_numpy(result.prediction_set),
        [[5.0, 16.0], [15.0, 26.0]],
    )

    # Conformalization must use the explicitly provided context,
    # not calibration state stored inside the predictor.
    shifted_context = cp.compute_calibration_state(
        CalibrationContext(
            y_calib=residuals + 2.0,
            y_pred=tensor(np.zeros_like(to_numpy(residuals)), "float32"),
        )
    )

    shifted_result = cp.conformalize(
        prediction,
        alpha=0.3,
        calibration_context=shifted_context,
    )

    np.testing.assert_allclose(
        to_numpy(shifted_result.prediction_set),
        [[7.0, 18.0], [17.0, 28.0]],
    )
