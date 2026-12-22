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

from deel.puncc import config
from deel.puncc.classification import APS, RAPS, LAC, ClassConditionalLAC
from deel.puncc.metrics import (
    classification_mean_coverage,
    classification_mean_size,
)
from tests._utils import tensor, to_numpy
from tests._seed import classification_data, ProbabilityModel


def conformal_quantile(scores, alpha):
    """Independent finite-sample quantile, with an infinite extra score."""
    values = np.sort(np.append(scores, np.inf))
    rank = int(np.ceil(len(values) * (1 - alpha))) - 1
    return values[rank]


@pytest.fixture(scope="module")
def classifier(classification_data):
    # Exercise fit once. Only the read-only predictor is shared, never calibration.
    model = ProbabilityModel()
    LAC(model=model).fit(*classification_data[0])
    return model.predict


def check_prediction_sets(result, y_test, hits, total_labels, n_classes=3):
    probabilities = to_numpy(result.prediction)
    sets = [to_numpy(s) for s in result.prediction_set]

    assert probabilities.shape == (len(y_test), n_classes)
    np.testing.assert_allclose(
        probabilities.sum(axis=-1),
        np.ones(len(y_test)),
        atol=1e-6,
    )

    assert len(sets) == len(y_test)
    for labels in sets:
        assert labels.ndim == 1
        assert np.all((labels >= 0) & (labels < n_classes))
        assert len(np.unique(labels)) == len(labels)

    coverage = classification_mean_coverage(to_numpy(y_test), sets)
    mean_size = classification_mean_size(sets)

    assert coverage >= 0.6
    assert 0 <= mean_size <= n_classes
    assert coverage == pytest.approx(hits / len(y_test), abs=1e-7)
    assert mean_size == total_labels / len(y_test)

    return probabilities, sets


def test_lac(classification_data, classifier):
    _, (X_calib, y_calib), (X_test, y_test) = classification_data

    cp = LAC(model=classifier)
    cp.calibrate(X_calib, y_calib)

    calib_prob = to_numpy(cp.model(X_calib))
    expected_scores = 1 - calib_prob[np.arange(len(y_calib)), to_numpy(y_calib)]

    np.testing.assert_allclose(
        to_numpy(cp.calibration_context.nc_scores),
        expected_scores,
        atol=1e-6,
    )

    alpha = 0.2
    probabilities, sets = check_prediction_sets(
        cp.predict(X_test, alpha=alpha),
        y_test,
        hits=73,
        total_labels=77,
    )

    q = conformal_quantile(expected_scores, alpha)

    for prob, labels in zip(probabilities, sets):
        np.testing.assert_array_equal(
            labels,
            np.flatnonzero(prob >= 1 - q),
        )

    # Lower miscoverage must produce supersets.
    smaller_alpha_sets = cp.predict(X_test, alpha=0.05).prediction_set

    for original, enlarged in zip(sets, smaller_alpha_sets):
        assert set(original.tolist()).issubset(set(to_numpy(enlarged).tolist()))


def test_class_conditional_lac(classification_data, classifier):
    _, (X_calib, y_calib), (X_test, y_test) = classification_data

    cp = ClassConditionalLAC(model=classifier)
    cp.calibrate(X_calib, y_calib)

    assert set(cp.classwise_calibration_contexts) == {0, 1, 2}

    alpha = 0.2
    probabilities, sets = check_prediction_sets(
        cp.predict(X_test, alpha=alpha),
        y_test,
        hits=69,
        total_labels=75,
    )

    calib_prob = to_numpy(cp.model(X_calib))

    # Each class gets its own conformity quantile.
    quantiles = []
    for label, (hits, count) in enumerate([(21, 30), (24, 31), (24, 29)]):
        class_sets = [s for s, y in zip(sets, to_numpy(y_test)) if y == label]
        assert len(class_sets) == count
        assert sum(label in s for s in class_sets) == hits
        mask = to_numpy(y_calib) == label
        class_scores = 1 - calib_prob[mask, label]
        quantiles.append(conformal_quantile(class_scores, alpha))

    quantiles = np.asarray(quantiles)

    for prob, labels in zip(probabilities, sets):
        np.testing.assert_array_equal(
            labels,
            np.flatnonzero(prob >= 1 - quantiles),
        )


@pytest.mark.parametrize(
    "factory, reference",
    [
        pytest.param(
            lambda model: APS(model, random_state=42),
            {
                "numpy": (74, 85),
                "torch": (74, 84),
                "jax": (74, 83),
                "tensorflow": (78, 86),
            },
            id="aps-randomized",
        ),
        pytest.param(
            lambda model: APS(model, rand=False, random_state=42),
            (89, 175),
            id="aps-nonrandomized",
        ),
        pytest.param(
            lambda model: RAPS(model, lambd=0.05, k_reg=1, rand=True, random_state=42),
            {
                "numpy": (72, 81),
                "torch": (73, 80),
                "jax": (74, 82),
                "tensorflow": (78, 86),
            },
            id="raps-randomized",
        ),
        pytest.param(
            lambda model: RAPS(model, lambd=0.05, k_reg=1, rand=False, random_state=42),
            (89, 165),
            id="raps-nonrandomized",
        ),
    ],
)
def test_aps_and_raps(classification_data, classifier, factory, reference):
    _, (X_calib, y_calib), (X_test, y_test) = classification_data

    cp = factory(classifier)
    cp.calibrate(X_calib, y_calib)

    scores = to_numpy(cp.calibration_context.nc_scores)

    assert scores.shape == (len(X_calib),)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0)

    # Cumulative probability is at most 1, with a maximum
    # RAPS regularization penalty of 0.05 * (3 - 1).
    assert np.all(scores <= 1.1 + 1e-6)

    # Randomized boundary inclusion uses backend-specific uniform draws.
    if isinstance(reference, dict):
        reference = reference[config.get_backend()]
    check_prediction_sets(
        cp.predict(X_test, alpha=0.2),
        y_test,
        *reference,
    )


@pytest.mark.parametrize("rand", [False, True])
def test_sparse_aps_at_unit_threshold(rand):
    # A 30-tree forest can give the true class no votes. All calibration
    # scores are 1. The test probabilities have a different rounding path:
    # 30 float32 additions of 1/30 may exceed 1, but all labels still pass.
    cal = np.zeros((9, 128), dtype=np.float32)
    cal[:, :2] = [0.75, 0.25]
    test = np.zeros((1, 128), dtype=np.float32)
    test[:, :30] = 1 / 30
    cp = APS(model=lambda p: p, rand=rand, random_state=42)
    cp.calibrate(tensor(cal), tensor([100] * 9, "int32"))
    np.testing.assert_array_equal(to_numpy(cp.calibration_context.nc_scores), 1)
    sets = cp.predict(tensor(test), alpha=0.1).prediction_set
    np.testing.assert_array_equal(np.sort(to_numpy(sets[0])), np.arange(128))
