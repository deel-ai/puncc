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

from tests._utils import tensor, to_numpy


class ProbabilityModel:
    """Adapt a classifier to PUNCC's predict-probabilities interface."""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression

        self.estimator = LogisticRegression(max_iter=500)

    def fit(self, X, y):
        self.estimator.fit(to_numpy(X), to_numpy(y))
        return self

    def predict(self, X):
        return tensor(self.estimator.predict_proba(to_numpy(X)), "float32")


@pytest.fixture(scope="module")
def classification_data():
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(
        n_samples=360,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=42,
    )
    X = X.astype(np.float32)

    X_fit, X_remaining, y_fit, y_remaining = train_test_split(
        X,
        y,
        train_size=0.5,
        stratify=y,
        random_state=42,
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.5,
        stratify=y_remaining,
        random_state=42,
    )

    return (
        (tensor(X_fit, "float32"), tensor(y_fit, "int32")),
        (tensor(X_calib, "float32"), tensor(y_calib, "int32")),
        (tensor(X_test, "float32"), tensor(y_test, "int32")),
    )


def make_regression_data(*, heteroscedastic=False):
    rng = np.random.default_rng(42)

    X = rng.normal(size=(320, 3)).astype(np.float32)
    noise = rng.normal(scale=0.6, size=320)
    if heteroscedastic:
        noise *= np.where(X[:, 0] > 0, 2.0, 0.5)

    y = (2.0 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2] + noise).astype(np.float32)

    X, y = tensor(X, "float32"), tensor(y, "float32")
    fit_data = X[:150], y[:150]
    calib_data = X[150:260], y[150:260]
    test_data = X[260:], y[260:]

    return fit_data, calib_data, test_data


@pytest.fixture(scope="module")
def regression_data():
    return make_regression_data()


class DummyScorePredictor:
    def __init__(self):
        self.fit_calls = []

    def fit(self, X):
        self.fit_calls.append(to_numpy(X).copy())
        return self

    def predict(self, X):
        return tensor(X, "float32")[:, 0]
