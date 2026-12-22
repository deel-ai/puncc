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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from deel.puncc import config, ops
from deel.puncc.core.conformal import GroupConditionalMixin
from deel.puncc.core.cross_conformal import CVPlusRegressor
from deel.puncc.core.predictors import MultiPredictorStack, SklearnWrapper
from deel.puncc.core.samplers import IIDBootstrapSampler
from deel.puncc.core.split import WeightedQuantileMixin
from deel.puncc.metrics import regression_mean_coverage, regression_sharpness
from deel.puncc.regression.sequential import EnbPIRegressor
from deel.puncc.regression.split import (
    CQR,
    LeverageWeightedCP,
    LocallyAdaptiveCP,
    SplitConformalRegression,
)
from deel.puncc.exceptions import NotCalibratedError
from tests._utils import tensor, to_numpy
from tests._seed import make_regression_data, regression_data


def assert_valid_intervals(result, n_samples):
    prediction = to_numpy(result.prediction)
    intervals = to_numpy(result.prediction_set)

    assert prediction.shape[0] == n_samples
    assert intervals.shape == (n_samples, 2)

    assert np.all(np.isfinite(prediction))
    assert np.all(np.isfinite(intervals))
    assert np.all(intervals[:, 0] <= intervals[:, 1])

    return prediction, intervals


def assert_interval_metrics(y_true, intervals, hits, mean_width):
    """Fixed sample counts and independent order statistics, not nominal bounds."""
    lower = intervals[:, 0]
    upper = intervals[:, 1]

    coverage = regression_mean_coverage(to_numpy(y_true), lower, upper)
    width = regression_sharpness(lower, upper)

    assert 0.7 <= coverage <= 1.0
    assert np.isfinite(to_numpy(width)).all()
    assert float(to_numpy(width)) > 0
    assert float(to_numpy(coverage)) == pytest.approx(hits / len(y_true), abs=1e-7)
    # Allow float32 least-squares, quantile and reduction rounding.
    assert float(to_numpy(width)) == pytest.approx(mean_width, abs=2e-5)


def test_split_cp(regression_data):
    (X_fit, y_fit), (X_calib, y_calib), (X_test, y_test) = regression_data

    cp = SplitConformalRegression(model=SklearnWrapper(LinearRegression()))
    cp.fit(X_fit, y_fit)
    cp.calibrate(X_calib, y_calib)

    expected_scores = np.abs(to_numpy(cp.model(X_calib)) - to_numpy(y_calib))
    np.testing.assert_allclose(
        to_numpy(cp.calibration_context.nc_scores),
        expected_scores,
        rtol=1e-5,
    )

    alpha = 0.1
    prediction, intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=alpha),
        n_samples=len(X_test),
    )

    # Independent empirical-quantile oracle.
    sorted_scores = np.sort(np.concatenate([expected_scores, [np.inf]]))
    quantile_index = int(np.ceil((len(expected_scores) + 1) * (1 - alpha)) - 1)
    quantile = sorted_scores[quantile_index]

    expected_intervals = np.stack(
        [prediction - quantile, prediction + quantile],
        axis=-1,
    )
    np.testing.assert_allclose(
        intervals,
        expected_intervals,
        rtol=1e-5,
    )

    # Smaller alpha must produce intervals at least as wide.
    _, wider_intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=0.05),
        n_samples=len(X_test),
    )

    assert np.all(wider_intervals[:, 0] <= intervals[:, 0])
    assert np.all(wider_intervals[:, 1] >= intervals[:, 1])

    assert_interval_metrics(y_test, intervals, 58, 2.107787)


class WeightedSplitConformalRegression(
    WeightedQuantileMixin,
    SplitConformalRegression,
):
    pass


def first_column(X):
    return ops.squeeze(ops.convert_to_tensor(X), axis=-1)


def test_weighted_split_cp():
    X_calib = np.array(
        [[0.0], [1.0], [2.0], [3.0]],
        dtype=np.float32,
    )
    X_calib = tensor(X_calib, "float32")
    y_calib = np.array(
        [0.0, 1.0, 2.0, 5.0],
        dtype=np.float32,
    )
    y_calib = tensor(y_calib, "float32")
    X_test = np.array(
        [[4.0], [5.0]],
        dtype=np.float32,
    )
    X_test = tensor(X_test, "float32")

    cp = WeightedSplitConformalRegression(
        model=first_column,
        weight_function=lambda X: first_column(X) + 1.0,
    )
    cp.calibrate(X_calib, y_calib)

    np.testing.assert_allclose(
        to_numpy(cp.calibration_context.calibration_weights),
        [1.0, 2.0, 3.0, 4.0],
    )
    np.testing.assert_allclose(
        to_numpy(cp.calibration_context.nc_scores),
        [0.0, 0.0, 0.0, 2.0],
    )

    # Weights [1, 2, 3, 4, 5] and [1, 2, 3, 4, 6],
    # including the extra +inf conformity score.
    # Both weighted median thresholds equal 2.
    result = cp.predict(X_test, alpha=0.5)

    np.testing.assert_allclose(
        to_numpy(result.prediction_set),
        [[2.0, 6.0], [3.0, 7.0]],
    )
    # One target exactly on the upper endpoint and one outside.
    intervals = to_numpy(result.prediction_set)
    assert regression_mean_coverage(np.array([6.0, 8.0]), *intervals.T) == 0.5
    assert regression_sharpness(*intervals.T) == 4.0


@pytest.fixture(scope="module")
def heteroscedastic_data():
    return make_regression_data(heteroscedastic=True)


def test_group_conditional_cp(heteroscedastic_data):
    class GroupedRegression(GroupConditionalMixin, SplitConformalRegression):
        pass

    # Known regression function: the two groups have noise SDs 1.2 and 0.3.
    _, calibration, (X, y) = heteroscedastic_data
    cp = GroupedRegression(
        model=lambda x: 2 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2],
        group_function=lambda X_calib, **kw: X_calib[:, 0] > 0,
    )
    cp.calibrate(*calibration)
    _, intervals = assert_valid_intervals(cp.predict(X, alpha=0.2), len(X))
    noisy = to_numpy(X)[:, 0] > 0
    assert_interval_metrics(to_numpy(y)[noisy], intervals[noisy], 24, 3.316098)
    assert_interval_metrics(to_numpy(y)[~noisy], intervals[~noisy], 28, 0.960124)


def test_locally_adaptive_cp(heteroscedastic_data):
    (X_fit, y_fit), (X_calib, y_calib), (X_test, y_test) = heteroscedastic_data

    cp = LocallyAdaptiveCP(
        model=SklearnWrapper(LinearRegression()),
        dispersion_estimator=SklearnWrapper(
            RandomForestRegressor(
                n_estimators=30,
                max_depth=2,
                random_state=42,
            )
        ),
    )

    cp.fit(X_fit, y_fit)
    cp.calibrate(X_calib, y_calib)

    assert cp.len_calibr == len(X_calib)
    assert np.all(np.isfinite(to_numpy(cp.calibration_context.nc_scores)))

    _, intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=0.1),
        n_samples=len(X_test),
    )

    # Local dispersion estimates should produce varying interval widths.
    widths = intervals[:, 1] - intervals[:, 0]
    assert np.ptp(widths) > 0

    noisy = to_numpy(X_test)[:, 0] > 0
    assert widths[noisy].mean() > widths[~noisy].mean()
    assert_interval_metrics(y_test, intervals, 57, 2.958126)


def test_leverage_weighted_cp(regression_data):
    (X_fit, y_fit), (X_calib, y_calib), (X_test, y_test) = regression_data

    cp = LeverageWeightedCP(model=SklearnWrapper(LinearRegression()))

    cp.fit(X_fit, y_fit)
    cp.calibrate(X_calib, y_calib)

    assert cp.len_calibr == len(X_calib)
    assert np.all(to_numpy(cp.calibration_context.nc_scores) >= 0)

    _, intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=0.1),
        n_samples=len(X_test),
    )

    # Leverage depends on X, so the interval width should vary.
    assert np.ptp(intervals[:, 1] - intervals[:, 0]) > 0

    assert_interval_metrics(y_test, intervals, 58, 2.118381)


def test_cqr(regression_data):
    (X_fit, y_fit), (X_calib, y_calib), (X_test, y_test) = regression_data

    lower_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.1,
        n_estimators=60,
        random_state=42,
    )
    upper_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.9,
        n_estimators=60,
        random_state=42,
    )

    cp = CQR(
        model=MultiPredictorStack(
            SklearnWrapper(lower_model),
            SklearnWrapper(upper_model),
        )
    )

    cp.fit(X_fit, y_fit)

    y_calib = ops.cast(
        y_calib,
        cp.model(X_calib).dtype,
    )

    cp.calibrate(X_calib, y_calib)

    prediction, intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=0.1),
        n_samples=len(X_test),
    )

    assert prediction.shape == (len(X_test), 2)
    assert len(cp.calibration_context.nc_scores) == len(X_calib)

    assert_interval_metrics(y_test, intervals, 55, 3.712130)


def test_cv_plus(regression_data):
    (X_fit, y_fit), (X_calib, y_calib), (X_test, y_test) = regression_data

    X_train = ops.concatenate([X_fit, X_calib], axis=0)
    y_train = ops.concatenate([y_fit, y_calib], axis=0)

    cp = CVPlusRegressor(
        model=SklearnWrapper(LinearRegression()),
        K=5,
        random_state=42,
    )

    cp.fit(X_train, y_train)

    assert cp.len_calibr == len(X_train)

    prediction, intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=0.1),
        n_samples=len(X_test),
    )

    assert prediction.shape == (len(X_test),)
    # Keras shuffles the five folds using the active backend's RNG.
    reference = {
        "numpy": (52, 1.888781),
        "torch": (53, 1.916639),
        "tensorflow": (53, 1.882556),
        "jax": (55, 1.934220),
    }
    assert_interval_metrics(y_test, intervals, *reference[config.get_backend()])


def test_enbpi_fit_predict_update(regression_data):
    (X_fit, y_fit), (X_calib, y_calib), (X_test, y_test) = regression_data

    cp = EnbPIRegressor(
        model=SklearnWrapper(LinearRegression()),
        B=40,
        sampler=IIDBootstrapSampler(random_state=42),
        beta_grid_size=21,
    )

    # Calibration is initialized by fit(), not calibrate().
    with pytest.raises(NotCalibratedError):
        _ = cp.residuals

    with pytest.raises(
        RuntimeError,
        match="does not use a separate calibration set",
    ):
        cp.calibrate(X_calib, y_calib)

    assert cp.fit(X_fit, y_fit) is cp

    assert cp.window_size_ == len(X_fit)
    assert cp.len_calibr == len(X_fit)

    # The initial residuals are signed OOB residuals, not
    # absolute nonconformity scores.
    initial_residuals = to_numpy(cp.residuals).copy()
    oob_predictions = to_numpy(cp.calibration_context.y_pred)

    np.testing.assert_allclose(
        initial_residuals,
        to_numpy(y_fit) - oob_predictions,
        rtol=1e-5,
        atol=1e-5,
    )

    ensemble = cp.model
    fitted_models = tuple(ensemble.models_)

    # Prediction must not modify the calibration window.
    prediction, intervals = assert_valid_intervals(
        cp.predict(X_test, alpha=0.1),
        n_samples=len(X_test),
    )

    assert prediction.shape == (len(X_test),)
    assert intervals.shape == (len(X_test), 2)

    # IID bootstrap draws differ across backends. Each pair is hits, mean width
    # from independent OOB fits, before and after the first five observations.
    before, after = {
        "numpy": ((50, 1.728289), (48, 1.707679)),
        "torch": ((51, 1.740642), (46, 1.697053)),
        "tensorflow": ((51, 1.735585), (46, 1.712268)),
        "jax": ((53, 1.745738), (46, 1.716153)),
    }[config.get_backend()]
    assert_interval_metrics(y_test, intervals, *before)

    np.testing.assert_allclose(
        to_numpy(cp.residuals),
        initial_residuals,
    )

    # Feedback is supplied explicitly, after predictions are issued.
    batch_size = 5
    new_targets = y_test[:batch_size]
    issued_predictions = tensor(prediction[:batch_size], "float32")

    assert (
        cp.update(
            new_targets,
            prediction=issued_predictions,
        )
        is cp
    )

    # The oldest residuals are discarded so the window keeps
    # its original length.
    new_residuals = to_numpy(new_targets) - to_numpy(issued_predictions)

    expected_residuals = np.concatenate(
        [initial_residuals, new_residuals],
    )[-len(X_fit) :]

    np.testing.assert_allclose(
        to_numpy(cp.residuals),
        expected_residuals,
        rtol=1e-5,
        atol=1e-5,
    )

    assert cp.len_calibr == len(X_fit)
    assert cp.window_size_ == len(X_fit)

    # update() changes calibration data, not the trained ensemble.
    assert cp.model is ensemble
    assert len(cp.model.models_) == len(fitted_models)
    assert all(
        current is original
        for current, original in zip(cp.model.models_, fitted_models)
    )
    _, updated = assert_valid_intervals(
        cp.predict(X_test[batch_size:], alpha=0.1), len(X_test) - batch_size
    )
    assert_interval_metrics(y_test[batch_size:], updated, *after)
