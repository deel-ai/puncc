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

from deel.puncc.prediction_sets import (
    aps_set,
    constant_bbox,
    constant_interval,
    cqr_interval,
    lac_set,
    raps_set,
    scaled_bbox,
    scaled_interval,
)
from deel.puncc.backend.keras import random
from tests._utils import tensor, to_numpy


def assert_label_sets(actual, expected):
    """Check variable-length sets, including their class-index representation."""
    assert isinstance(actual, list)
    assert len(actual) == len(expected)
    for labels, expected_labels in zip(actual, expected):
        values = to_numpy(labels)
        assert values.ndim == 1
        assert np.issubdtype(values.dtype, np.integer)
        np.testing.assert_array_equal(values, expected_labels)


@pytest.mark.parametrize(
    "prediction,quantile,expected",
    [
        pytest.param(2, 0.5, [1.5, 2.5], id="scalar"),
        pytest.param([2], 0, [[2, 2]], id="single-sample-zero-width"),
        pytest.param([2, -1], 0.5, [[1.5, 2.5], [-1.5, -0.5]], id="scalar-threshold"),
        pytest.param([2, -1], [0.5, 2], [[1.5, 2.5], [-3, 1]], id="per-sample"),
        pytest.param(
            [[1, 3], [5, 7]],
            [[0.5, 1]],
            [[[0.5, 1.5], [2, 4]], [[4.5, 5.5], [6, 8]]],
            id="multi-output",
        ),
        pytest.param([2, -1], np.inf, [[-np.inf, np.inf]] * 2, id="infinite-threshold"),
    ],
)
def test_constant_interval_values_and_shapes(prediction, quantile, expected):
    result = constant_interval()(
        tensor(prediction, "float32"), tensor(quantile, "float32")
    )

    assert tuple(result.shape) == np.shape(expected)
    np.testing.assert_array_equal(to_numpy(result), expected)


@pytest.mark.parametrize("factory", [constant_interval, cqr_interval, scaled_interval])
def test_intervals_empty_batch(factory):
    shape = (0,) if factory is constant_interval else (0, 2)

    result = factory()(tensor(np.empty(shape), "float32"), quantile=0.5)

    assert tuple(result.shape) == (0, 2)


@pytest.mark.parametrize(
    "quantile,expected",
    [
        (0, [[1, 4], [2, 6]]),
        ([-0.5, 1], [[1.5, 3.5], [1, 7]]),
        (np.inf, [[-np.inf, np.inf]] * 2),
    ],
)
def test_cqr_interval_thresholds(quantile, expected):
    result = cqr_interval()(
        tensor([[1, 4], [2, 6]], "float32"), tensor(quantile, "float32")
    )

    assert tuple(result.shape) == (2, 2)
    np.testing.assert_array_equal(to_numpy(result), expected)


def test_cqr_interval_multi_output():
    prediction = tensor([[[1, 5], [2, 6]], [[3, 7], [4, 8]]], "float32")
    quantile = tensor([[0.5, 1], [1.5, 0]], "float32")

    result = cqr_interval()(prediction, quantile)

    assert tuple(result.shape) == (2, 2, 2)
    np.testing.assert_array_equal(
        to_numpy(result), [[[0.5, 5.5], [1, 7]], [[1.5, 8.5], [4, 8]]]
    )


def test_scaled_interval_stabilization_boundary():
    # Corrected dispersions: 0.25, 0, -0.25, 0.75. Nonpositive values
    # produce an unbounded interval, including exactly zero.
    prediction = tensor([[1, 0], [1, -0.25], [1, -0.5], [1, 0.5]], "float32")

    result = scaled_interval(eps=0.25)(prediction, quantile=2)

    assert tuple(result.shape) == (4, 2)
    np.testing.assert_array_equal(
        to_numpy(result),
        [[0.5, 1.5], [-np.inf, np.inf], [-np.inf, np.inf], [-0.5, 2.5]],
    )


def test_scaled_interval_per_sample_thresholds():
    result = scaled_interval(eps=0)(
        tensor([[10, 2], [20, 4]], "float32"), tensor([0.5, 2], "float32")
    )

    assert tuple(result.shape) == (2, 2)
    np.testing.assert_array_equal(to_numpy(result), [[9, 11], [12, 28]])


def test_scaled_interval_multi_output():
    result = scaled_interval(eps=0)(
        tensor([[[10, 2], [20, 4]]], "float32"), tensor([[0.5, 2]], "float32")
    )

    assert tuple(result.shape) == (1, 2, 2)
    np.testing.assert_array_equal(to_numpy(result), [[[9, 11], [12, 28]]])


@pytest.mark.parametrize(
    "quantile,expected",
    [
        pytest.param(0, [[], []], id="empty"),
        pytest.param(0.375, [[1], []], id="inclusive-boundary"),
        pytest.param(1, [[0, 1, 2]] * 2, id="full"),
        pytest.param(np.inf, [[0, 1, 2]] * 2, id="infinite"),
        pytest.param([0.375, 0.75], [[1], [0, 1, 2]], id="per-sample-vector"),
        pytest.param([[0.375], [0.75]], [[1], [0, 1, 2]], id="per-sample-column"),
        pytest.param([[0.875, 0.375, 0]], [[0, 1], [0]], id="per-class-row"),
    ],
)
def test_lac_set_thresholds(quantile, expected):
    prediction = tensor([[0.125, 0.625, 0.25], [0.5, 0.25, 0.25]], "float32")

    result = lac_set()(prediction, tensor(quantile, "float32"))

    assert_label_sets(result, expected)


def test_lac_set_single_class_at_boundary():
    assert_label_sets(lac_set()(tensor([[1]], "float32"), quantile=0), [[0]])


def test_lac_set_empty_batch():
    assert_label_sets(lac_set()(tensor(np.empty((0, 3)), "float32"), quantile=0.5), [])


@pytest.mark.parametrize(
    "quantile,expected",
    [
        (0.0, [1]),
        (0.5, [1]),
        (0.625, [1, 2]),
        (0.75, [1, 2]),
        (0.875, [1, 2, 0]),
        (1.0, [1, 2, 0]),
        (np.inf, [1, 2, 0]),
    ],
)
def test_aps_set_nonrandomized_thresholds(quantile, expected):
    # Cumulative masses in decreasing probability order: 0.625, 0.875, 1.
    # Conservative nonrandomized sets include the first class beyond q,
    # including when q exactly equals a cumulative mass.
    result = aps_set(rand=False)(tensor([[0.125, 0.625, 0.25]], "float32"), quantile)

    assert_label_sets(result, [expected])


@pytest.mark.parametrize(
    "lambd,k_reg,quantile,expected",
    [
        (0.25, 0, 0.75, [1]),
        (0.25, 1, 1.0, [1, 2]),
        (0.25, 1, 1.125, [1, 2, 0]),
        (0.25, 2, 1.0, [1, 2, 0]),
        (0.25, 3, 1.0, [1, 2, 0]),
    ],
)
def test_raps_set_regularization(lambd, k_reg, quantile, expected):
    result = raps_set(lambd=lambd, k_reg=k_reg, rand=False)(
        tensor([[0.125, 0.625, 0.25]], "float32"), quantile
    )

    assert_label_sets(result, [expected])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
@pytest.mark.parametrize("column_thresholds", [False, True])
def test_adaptive_sets_per_sample_thresholds(factory, column_thresholds):
    quantiles = np.array([0.5, 0.75], dtype=np.float32)
    if column_thresholds:
        quantiles = quantiles[:, None]

    result = factory(rand=False)(
        tensor([[0.125, 0.625, 0.25]] * 2, "float32"), tensor(quantiles)
    )

    assert_label_sets(result, [[1], [1, 2]])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
@pytest.mark.parametrize("quantile,expected", [(0, [1]), (1, [1, 2, 0])])
@pytest.mark.parametrize("tensor_threshold", [False, True])
def test_adaptive_sets_integer_thresholds(
    factory, quantile, expected, tensor_threshold
):
    # Keep integer threshold compatibility separate from floating-point
    # boundary tests, covering Python integers and native integer tensors.
    if tensor_threshold:
        quantile = tensor(quantile, "int32")

    result = factory(rand=False)(tensor([[0.125, 0.625, 0.25]], "float32"), quantile)

    assert_label_sets(result, [expected])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
def test_adaptive_sets_randomized_boundary(monkeypatch, factory):
    prediction = tensor([[0.125, 0.625, 0.25]] * 3, "float32")
    draws = iter(
        [
            tensor([[0.75, 0.125, 0.5]] * 3, "float32"),
            tensor([0.25, 0.5, 0.75], "float32"),
        ]
    )
    monkeypatch.setattr(random, "uniform", lambda *args, **kwargs: next(draws))
    parameters = {"lambd": 0.125, "k_reg": 1} if factory is raps_set else {}
    # In both cases the boundary class has inclusion probability 1/2.
    # RAPS Eq. (4) includes equality as well as draws below the cutoff.
    quantile = 0.875 if factory is raps_set else 0.75

    result = factory(**parameters)(prediction, quantile)

    assert_label_sets(result, [[1, 2], [1, 2], [1]])


@pytest.mark.parametrize("rand", [False, True])
def test_sparse_raps_penalizes_zero_mass_ranks(rand):
    # Ranks 3 and 4 have scores 1.25 and 1.5 even though p=0. Only the
    # conservative rule adds rank 4. In particular q >= 1 is not a shortcut.
    p = tensor([[0.75, 0.25, 0.0, 0.0]], "float32")
    predict = raps_set(lambd=0.25, k_reg=2, rand=rand, random_state=42)
    with np.errstate(divide="raise", invalid="raise"):
        labels = to_numpy(predict(p, 1.25)[0])
    np.testing.assert_array_equal(labels[:2], [0, 1])
    assert len(labels) == (3 if rand else 4)


@pytest.mark.parametrize("u,expected", [(1, [0, 1]), (0.5, [0])])
def test_fixed_raps_inverts_nonzero_default_u(u, expected):
    p = tensor([[0.625, 0.25, 0.125]], "float32")
    predict = raps_set(rand=False, default_u=u)
    assert_label_sets(predict(p, 0.625), [expected])
    assert_label_sets(predict(p, np.inf), [[0, 1, 2]])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
@pytest.mark.parametrize("rand", [False, True])
def test_adaptive_sets_tie_breaking(monkeypatch, factory, rand):
    prediction = tensor([[0.375, 0.375, 0.25]] * 2, "float32")
    draws = iter(
        [
            tensor([[0.75, 0.125, 0.5], [0.125, 0.75, 0.5]], "float32"),
            tensor([0.25, 0.25], "float32"),
        ]
    )
    monkeypatch.setattr(random, "uniform", lambda *args, **kwargs: next(draws))

    result = factory(rand=rand)(prediction, quantile=0.1875 if rand else 0.0)

    # The same tied probabilities can yield different singleton sets.
    assert_label_sets(result, [[1], [0]])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
@pytest.mark.parametrize("quantile,expected", [(0.0, []), (np.inf, [1, 2, 0])])
def test_adaptive_sets_randomized_extreme_thresholds(factory, quantile, expected):
    result = factory(random_state=0)(
        tensor([[0.125, 0.625, 0.25]], "float32"), quantile
    )

    assert_label_sets(result, [expected])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
def test_adaptive_sets_randomized_single_class(monkeypatch, factory):
    prediction = tensor([[1], [1]], "float32")
    draws = iter([tensor([[0.5], [0.5]], "float32"), tensor([0.25, 0.75], "float32")])
    monkeypatch.setattr(random, "uniform", lambda *args, **kwargs: next(draws))

    assert_label_sets(factory()(prediction, quantile=0.5), [[0], []])


@pytest.mark.parametrize("factory", [aps_set, raps_set])
@pytest.mark.parametrize("rand", [False, True])
def test_adaptive_sets_seed_reproducibility(factory, rand):
    prediction = tensor([[0.25] * 4] * 16, "float32")
    parameters = {"lambd": 0.125, "k_reg": 1} if factory is raps_set else {}
    first = factory(rand=rand, random_state=0, **parameters)
    replay = factory(rand=rand, random_state=0, **parameters)
    sequence = []

    for _ in range(3):
        result = first(prediction, quantile=0.625)
        expected = [
            to_numpy(labels).copy() for labels in replay(prediction, quantile=0.625)
        ]
        assert_label_sets(result, expected)
        sequence.append([to_numpy(labels).copy() for labels in result])

    assert any(not np.array_equal(a, b) for a, b in zip(sequence[0], sequence[1]))


@pytest.mark.parametrize("rand", [False, True])
def test_aps_set_matches_unregularized_raps(rand):
    prediction = tensor([[0.375, 0.375, 0.25], [0.125, 0.625, 0.25]], "float32")
    quantile = tensor([0.5, 0.75], "float32")
    aps = aps_set(rand=rand, random_state=42)
    raps = raps_set(lambd=0, k_reg=1, rand=rand, random_state=42)

    assert_label_sets(
        aps(prediction, quantile),
        [to_numpy(labels) for labels in raps(prediction, quantile)],
    )


@pytest.mark.parametrize("factory", [constant_bbox, scaled_bbox])
@pytest.mark.parametrize("leading_shape", [(2,), (1, 2)])
@pytest.mark.parametrize("per_box_thresholds", [False, True])
def test_bbox_bounds_shapes_and_scaling(factory, leading_shape, per_box_thresholds):
    prediction = np.array([[2, 4, 10, 20], [0, 0, 4, 2]], dtype=np.float32)
    if factory is constant_bbox:
        expected = np.array(
            [
                [[2.5, 1.5], [4.5, 3.5], [9.5, 10.5], [19.5, 20.5]],
                [[0.5, -0.5], [0.5, -0.5], [3.5, 4.5], [1.5, 2.5]],
            ]
        )
        if per_box_thresholds:
            expected[1] = [[0.25, -0.25], [0.25, -0.25], [3.75, 4.25], [1.75, 2.25]]
    else:
        expected = np.array(
            [
                [[6, -2], [12, -4], [6, 14], [12, 28]],
                [[2, -2], [1, -1], [2, 6], [1, 3]],
            ],
            dtype=np.float32,
        )
        if per_box_thresholds:
            expected[1] = [[1, -1], [0.5, -0.5], [3, 5], [1.5, 2.5]]
    quantile = (
        tensor(np.array([0.5, 0.25]).reshape(leading_shape + (1,)), "float32")
        if per_box_thresholds
        else 0.5
    )

    result = factory()(tensor(prediction.reshape(leading_shape + (4,))), quantile)

    assert tuple(result.shape) == leading_shape + (4, 2)
    assert to_numpy(result).dtype == np.float32
    np.testing.assert_array_equal(
        to_numpy(result), expected.reshape(leading_shape + (4, 2))
    )


@pytest.mark.parametrize("factory", [constant_bbox, scaled_bbox])
def test_bbox_zero_threshold(factory):
    result = factory()(tensor([[2, 4, 10, 20]], "float32"), quantile=0)

    np.testing.assert_array_equal(
        to_numpy(result), [[[2, 2], [4, 4], [10, 10], [20, 20]]]
    )


@pytest.mark.parametrize("factory", [constant_bbox, scaled_bbox])
def test_bbox_empty_batch(factory):
    result = factory()(tensor(np.empty((0, 4)), "float32"), quantile=0.5)

    assert tuple(result.shape) == (0, 4, 2)


def test_scaled_bbox_zero_and_reversed_dimensions():
    result = scaled_bbox()(
        tensor([[1, 2, 1, 2], [4, 8, 2, 2]], "float32"), quantile=0.5
    )

    np.testing.assert_array_equal(
        to_numpy(result),
        [[[1, 1], [2, 2], [1, 1], [2, 2]], [[5, 3], [11, 5], [1, 3], [-1, 5]]],
    )


@pytest.mark.parametrize("n_samples", [1, 10])
def test_scaled_bbox(n_samples):
    y_pred = np.repeat(
        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
        n_samples,
        axis=0,
    )
    y_pred = tensor(y_pred, "float32")
    quantile = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    quantile = tensor(quantile, "float32")

    expected = np.repeat(
        np.array(
            [
                [
                    [1.2, 0.8],
                    [2.4, 1.6],
                    [2.4, 3.6],
                    [3.2, 4.8],
                ]
            ],
            dtype=np.float32,
        ),
        n_samples,
        axis=0,
    )

    result = scaled_bbox()(y_pred, quantile)

    assert result.shape == (n_samples, 4, 2)
    np.testing.assert_allclose(to_numpy(result), expected)


def test_scaled_interval_mean_dispersion():
    # Each prediction contains [mean, dispersion].
    y_pred = np.array(
        [[10.0, 2.0], [20.0, 4.0]],
        dtype=np.float32,
    )
    y_pred = tensor(y_pred, "float32")

    result = scaled_interval()(y_pred, quantile=3.0)

    expected = np.array(
        [[4.0, 16.0], [8.0, 32.0]],
        dtype=np.float32,
    )

    np.testing.assert_allclose(to_numpy(result), expected)


def test_scaled_interval_negative_dispersion():
    y_pred = np.array(
        [[10.0, -1.0], [20.0, 2.0]],
        dtype=np.float32,
    )
    y_pred = tensor(y_pred, "float32")

    result = scaled_interval()(y_pred, quantile=3.0)

    assert result.shape == (2, 2)
    assert np.isneginf(to_numpy(result)[0, 0])
    assert np.isposinf(to_numpy(result)[0, 1])

    np.testing.assert_allclose(to_numpy(result)[1], [14.0, 26.0])


def test_constant_bbox():
    y_pred = np.array(
        [[1.0, 2.0, 3.0, 4.0]],
        dtype=np.float32,
    )
    y_pred = tensor(y_pred, "float32")
    quantile = np.array(
        [0.5, 1.0, 1.5, 2.0],
        dtype=np.float32,
    )
    quantile = tensor(quantile, "float32")

    result = constant_bbox()(y_pred, quantile)

    expected = np.array(
        [
            [
                [1.5, 0.5],
                [3.0, 1.0],
                [1.5, 4.5],
                [2.0, 6.0],
            ]
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(to_numpy(result), expected)


def test_cqr_interval():
    # Each prediction contains [lower_quantile, upper_quantile].
    y_pred = np.array(
        [[1.0, 4.0], [2.0, 6.0]],
        dtype=np.float32,
    )
    y_pred = tensor(y_pred, "float32")

    result = cqr_interval()(y_pred, quantile=0.5)

    np.testing.assert_allclose(
        to_numpy(result),
        [[0.5, 4.5], [1.5, 6.5]],
    )


def test_lac_set_with_classwise_quantiles():
    y_pred = np.array(
        [[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]],
        dtype=np.float32,
    )
    y_pred = tensor(y_pred, "float32")

    # Class-specific quantiles, broadcast over samples.
    quantiles = np.array(
        [[0.2, 0.4, 0.8]],
        dtype=np.float32,
    )
    quantiles = tensor(quantiles, "float32")

    prediction_sets = lac_set()(y_pred, quantiles)

    assert len(prediction_sets) == 2
    np.testing.assert_array_equal(to_numpy(prediction_sets[0]), [])
    np.testing.assert_array_equal(to_numpy(prediction_sets[1]), [2])


def test_raps_set():
    y_pred = np.array(
        [[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]],
        dtype=np.float32,
    )
    y_pred = tensor(y_pred, "float32")

    prediction_sets = raps_set(
        lambd=0.1,
        k_reg=1,
        rand=False,
    )(y_pred, quantile=0.65)

    assert len(prediction_sets) == 2
    np.testing.assert_array_equal(to_numpy(prediction_sets[0]), [0])
    np.testing.assert_array_equal(to_numpy(prediction_sets[1]), [1, 2])


@pytest.mark.parametrize(
    "parameters",
    [{"lambd": -1.0}, {"k_reg": -1}],
)
def test_raps_set_rejects_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        raps_set(**parameters)


@pytest.mark.parametrize("factory", [aps_set, raps_set])
@pytest.mark.parametrize("column_thresholds", [False, True])
@pytest.mark.parametrize("rand", [False, True])
def test_adaptive_sets_integer_thresholds_per_sample(factory, column_thresholds, rand):
    thresholds = tensor([[0], [1]] if column_thresholds else [0, 1], "int32")
    result = factory(rand=rand)(
        tensor([[0.125, 0.625, 0.25]] * 2, "float32"), thresholds
    )
    assert_label_sets(result, [[] if rand else [1], [1, 2, 0]])
