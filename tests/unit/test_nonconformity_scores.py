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

from deel.puncc import nonconformity_scores as scores
from deel.puncc.backend.keras import random
from tests._utils import tensor, to_numpy


@pytest.mark.parametrize("factory", [scores.difference, scores.absolute_difference])
@pytest.mark.parametrize(
    "prediction,target,residual",
    [
        pytest.param(2.0, 5.0, -3.0, id="scalar"),
        pytest.param([2.0], [2.0], [0.0], id="single-sample"),
        pytest.param([2, -1, 4], [5, -3, 4], [-3, 2, 0], id="vector"),
        pytest.param(
            [[2, -1], [4, 0]],
            [[5, -3], [4, 1]],
            [[-3, 2], [0, -1]],
            id="multi-output",
        ),
        pytest.param(
            [[[2, -1], [4, 0]]],
            [[[5, -3], [4, 1]]],
            [[[-3, 2], [0, -1]]],
            id="higher-rank",
        ),
        pytest.param([], [], [], id="empty"),
    ],
)
def test_residual_scores(factory, prediction, target, residual):
    y_pred = tensor(prediction, "float32")
    y_true = tensor(target, "float32")
    expected = np.asarray(residual, dtype=np.float32)
    if factory is scores.absolute_difference:
        expected = np.abs(expected)

    result = factory()(y_pred, y_true)

    assert tuple(result.shape) == expected.shape
    np.testing.assert_array_equal(to_numpy(result), expected)


@pytest.mark.parametrize("factory", [scores.difference, scores.absolute_difference])
@pytest.mark.parametrize("target_shape", [(3, 1), (2,)])
def test_residual_scores_reject_shape_mismatch(factory, target_shape):
    # Even broadcastable shapes must be rejected.
    with pytest.raises(ValueError, match="same shape"):
        factory()(
            tensor(np.zeros(3), "float32"), tensor(np.zeros(target_shape), "float32")
        )


@pytest.mark.parametrize("multi_output", [False, True])
def test_cqr_score(multi_output):
    # Interior, both boundaries, below, above, and crossed quantiles.
    prediction = np.array([[1, 5]] * 5 + [[5, 1]], dtype=np.float32)
    target = np.array([3, 1, 5, -1, 8, 3], dtype=np.float32)
    expected = np.array([-2, 0, 0, 2, 3, 2], dtype=np.float32)
    if multi_output:
        prediction = prediction.reshape(2, 3, 2)
        target = target.reshape(2, 3)
        expected = expected.reshape(2, 3)

    result = scores.cqr_score()(tensor(prediction), tensor(target))

    assert tuple(result.shape) == expected.shape
    np.testing.assert_array_equal(to_numpy(result), expected)


def test_cqr_score_single_sample():
    result = scores.cqr_score()(tensor([[1, 5]], "float32"), tensor([3], "float32"))

    assert tuple(result.shape) == (1,)
    np.testing.assert_array_equal(to_numpy(result), [-2])


@pytest.mark.parametrize("shape", [(), (2,), (3, 1), (3, 3), (2, 3, 1), (1, 2, 3, 2)])
def test_cqr_score_rejects_invalid_prediction_shape(shape):
    with pytest.raises(ValueError, match="CQR predictions must have shape"):
        scores.cqr_score()(tensor(np.zeros(shape), "float32"), tensor([0], "float32"))


@pytest.mark.parametrize(
    "prediction_shape,target_shape",
    [((3, 2), (3, 1)), ((3, 2), (2,)), ((2, 3, 2), (2,))],
)
def test_cqr_score_rejects_target_shape_mismatch(prediction_shape, target_shape):
    with pytest.raises(ValueError, match="same shape"):
        scores.cqr_score()(
            tensor(np.zeros(prediction_shape), "float32"),
            tensor(np.zeros(target_shape), "float32"),
        )


@pytest.mark.parametrize(
    "prediction,target,expected",
    [
        ([[0.125, 0.625, 0.25]], [1], [0.375]),
        (
            [[0.125, 0.625, 0.25]] * 3 + [[1, 0, 0], [0, 0, 1]],
            [0, 1, 2, 1, 2],
            [0.875, 0.375, 0.75, 1, 0],
        ),
        ([[1]], [0], [0]),
    ],
)
def test_lac_score(prediction, target, expected):
    result = scores.lac_score()(tensor(prediction, "float32"), tensor(target, "int32"))

    assert tuple(result.shape) == (len(target),)
    np.testing.assert_array_equal(to_numpy(result), expected)


def test_aps_score_without_randomization():
    result = scores.aps_score(rand=False)(
        tensor([[0.125, 0.625, 0.25]] * 3, "float32"),
        tensor([1, 2, 0], "int32"),
    )

    assert tuple(result.shape) == (3,)
    np.testing.assert_array_equal(to_numpy(result), [0.625, 0.875, 1])


@pytest.mark.parametrize(
    "lambd,k_reg,expected",
    [
        (0, 0, [0.625, 0.875, 1]),
        (0.25, 0, [0.875, 1.375, 1.75]),
        (0.25, 1, [0.625, 1.125, 1.5]),
        (0.25, 2, [0.625, 0.875, 1.25]),
        (0.25, 3, [0.625, 0.875, 1]),
        (0.25, 5, [0.625, 0.875, 1]),
    ],
)
def test_raps_score_regularization(lambd, k_reg, expected):
    result = scores.raps_score(lambd=lambd, k_reg=k_reg, rand=False)(
        tensor([[0.125, 0.625, 0.25]] * 3, "float32"),
        tensor([1, 2, 0], "int32"),
    )

    assert tuple(result.shape) == (3,)
    np.testing.assert_array_equal(to_numpy(result), expected)


@pytest.mark.parametrize(
    "parameters,message",
    [
        ({"lambd": -0.1}, "`lambd` must be >= 0"),
        ({"k_reg": -1}, "`k_reg` must be >= 0"),
        ({"default_u": 1.1}, "`default_u` must be in the interval"),
    ],
)
def test_raps_score_rejects_invalid_parameters(parameters, message):
    with pytest.raises(ValueError, match=message):
        scores.raps_score(**parameters)


@pytest.mark.parametrize("factory", [scores.aps_score, scores.raps_score])
@pytest.mark.parametrize("rand", [False, True])
def test_adaptive_scores_random_tie_breaking(monkeypatch, factory, rand):
    prediction = tensor([[0.375, 0.375, 0.25]] * 3, "float32")
    target = tensor([0, 1, 2], "int32")
    # Class 1 wins the tie: the true-class ranks are respectively 2, 1, 3.
    draws = iter(
        [
            tensor([[0.75, 0.25, 0.5]] * 3, "float32"),
            tensor([0.25, 0.5, 0.75], "float32"),
        ]
    )
    monkeypatch.setattr(random, "uniform", lambda *args, **kwargs: next(draws))
    parameters = {"lambd": 0.125, "k_reg": 1} if factory is scores.raps_score else {}

    result = factory(rand=rand, **parameters)(prediction, target)

    expected = np.array([0.46875, 0.1875, 0.9375] if rand else [0.75, 0.375, 1])
    if factory is scores.raps_score:
        expected += [0.125, 0, 0.25]
    np.testing.assert_array_equal(to_numpy(result), expected)


@pytest.mark.parametrize("factory", [scores.aps_score, scores.raps_score])
@pytest.mark.parametrize("random_state", [None, 0])
def test_randomized_adaptive_scores_bounds(factory, random_state):
    # With distinct probabilities the only random contribution is U * p_true.
    prediction = tensor([[0.125, 0.625, 0.25]] * 3, "float32")
    target = tensor([1, 2, 0], "int32")
    parameters = {"lambd": 0.25, "k_reg": 1} if factory is scores.raps_score else {}

    result = to_numpy(
        factory(random_state=random_state, **parameters)(prediction, target)
    )

    lower = np.array([0, 0.625, 0.875])
    upper = np.array([0.625, 0.875, 1])
    if factory is scores.raps_score:
        lower += [0, 0.25, 0.5]
        upper += [0, 0.25, 0.5]
    assert result.shape == (3,)
    assert np.all(result >= lower)
    assert np.all(result <= upper)


@pytest.mark.parametrize("factory", [scores.aps_score, scores.raps_score])
@pytest.mark.parametrize("rand", [False, True])
def test_adaptive_scores_seed_reproducibility(factory, rand):
    # Ties exercise the seeded tie-breaker even with rand=False.
    prediction = tensor([[0.25] * 4] * 16, "float32")
    target = tensor([0, 1, 2, 3] * 4, "int32")
    parameters = {"lambd": 0.125, "k_reg": 1} if factory is scores.raps_score else {}
    first = factory(rand=rand, random_state=0, **parameters)
    replay = factory(rand=rand, random_state=0, **parameters)
    sequence = []

    for _ in range(3):
        result = to_numpy(first(prediction, target))
        np.testing.assert_array_equal(result, to_numpy(replay(prediction, target)))
        sequence.append(result.copy())

    # A factory owns a stream: repeated calls must not reset its seed.
    assert not np.array_equal(sequence[0], sequence[1])


@pytest.mark.parametrize("rand", [False, True])
def test_aps_matches_unregularized_raps(rand):
    prediction = tensor([[0.375, 0.375, 0.25], [0.125, 0.625, 0.25]], "float32")
    target = tensor([0, 2], "int32")
    aps = scores.aps_score(rand=rand, random_state=42)
    raps = scores.raps_score(lambd=0, k_reg=1, rand=rand, random_state=42)

    np.testing.assert_array_equal(
        to_numpy(aps(prediction, target)), to_numpy(raps(prediction, target))
    )


@pytest.mark.parametrize("leading_shape", [(2,), (1, 2)])
def test_boxwise_difference(leading_shape):
    prediction = np.array([[2, 4, 10, 20], [0, 0, 8, 4]], dtype=np.float32)
    target = np.array([[1, 6, 14, 12], [1, -2, 6, 6]], dtype=np.float32)
    shape = leading_shape + (4,)

    result = scores.boxwise_difference()(
        tensor(prediction.reshape(shape)), tensor(target.reshape(shape))
    )

    assert tuple(result.shape) == shape
    np.testing.assert_array_equal(
        to_numpy(result), np.array([[1, -2, 4, -8], [-1, 2, -2, 2]]).reshape(shape)
    )


@pytest.mark.parametrize(
    "factory", [scores.boxwise_difference, scores.scaled_bbox_difference]
)
def test_bbox_scores_reject_shape_mismatch(factory):
    with pytest.raises(ValueError, match="same shape"):
        factory()(
            tensor([[1, 2, 3, 4]], "float32"), tensor([[1, 2, 3, 4]] * 2, "float32")
        )


def test_scaled_bbox_difference_uses_each_boxes_width_and_height():
    prediction = tensor([[2, 4, 10, 20], [0, 0, 8, 4]], "float32")
    target = tensor([[1, 6, 14, 12], [1, -2, 6, 6]], "float32")

    result = scores.scaled_bbox_difference()(prediction, target)

    assert tuple(result.shape) == (2, 4)
    np.testing.assert_array_equal(
        to_numpy(result), [[0.125, -0.125, 0.5, -0.5], [-0.125, 0.5, -0.25, 0.5]]
    )


@pytest.mark.parametrize("n_samples", [1, 10])
def test_scaled_bbox_difference(n_samples):
    bbox_pred = np.tile(
        np.array([[1.0, 2.0, 3.0, 4.0]]),
        (n_samples, 1),
    )
    bbox_pred = tensor(bbox_pred, "float32")
    bbox_true = np.tile(
        np.array([[2.0, 3.0, 4.0, 5.0]]),
        (n_samples, 1),
    )
    bbox_true = tensor(bbox_true, "float32")

    expected = np.tile(
        np.array([[-0.5, -0.5, 0.5, 0.5]]),
        (n_samples, 1),
    )

    score_function = scores.scaled_bbox_difference()
    result = score_function(bbox_pred, bbox_true)

    assert result.shape == (n_samples, 4)
    np.testing.assert_allclose(to_numpy(result), expected)
