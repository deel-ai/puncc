"""Exact bounded losses for CRC on synthetic, precomputed predictions."""

import numpy as np
import pytest

from deel.puncc import ops
from deel.puncc.core.CRC import CRC
from deel.puncc.core.predictors import IDPredictor
from tests._utils import tensor, to_numpy


def test_regression_shortfall():
    def shortfall(intervals, y):
        distance = ops.maximum(intervals[:, 0] - y, y - intervals[:, 1])
        return ops.clip(distance, 0.0, 1.0)

    cp = CRC(
        IDPredictor(),
        postprocessor=lambda p, r: ops.stack([p - r, p + r], axis=1),
        loss_function=shortfall,
        loss_function_upper_bound=1,
    )
    # At radius 1/2 only two errors contribute: (1/4 + 1/2 + B)/8.
    cp.calibrate(ops.zeros((7,)), tensor([0, 0, 0.25, 0.25, 0.5, 0.75, 1], "float32"))
    x = tensor([1, 2, 3, 4], "float32")
    y = tensor([1.125, 1.5, 3.625, 3.125], "float32")
    intervals = cp.predict(x, alpha=1.75 / 8).prediction_set
    lower, upper = to_numpy(intervals).T
    np.testing.assert_allclose(upper - lower, 1, atol=4e-6)
    assert to_numpy(shortfall(intervals, y)).mean() == pytest.approx(0.125, abs=2e-6)


def test_multilabel_missed_fraction():
    def missed_fraction(selected, truth):
        missed = truth * ops.cast(ops.logical_not(selected), "float32")
        return ops.sum(missed, axis=1) / ops.sum(truth, axis=1)

    cp = CRC(
        IDPredictor(),
        postprocessor=lambda p, r: p >= 1 - r,
        loss_function=missed_fraction,
        loss_function_upper_bound=1,
    )
    # Two positive labels per sample. At most three of 14 may be missed
    # ((1 + 3/2)/8 <= .32), so the fourth smallest positive score sets .375.
    scores = [[0.875, p, 0.25] for p in (0.125, 0.1875, 0.25, 0.375, 0.5, 0.625, 0.75)]
    cp.calibrate(tensor(scores, "float32"), tensor([[1, 1, 0]] * 7, "float32"))
    x = tensor([[0.5, 0.25, 0.75], [0.125, 0.875, 0.25]], "float32")
    y = tensor([[1, 1, 0], [0, 1, 0]], "float32")
    selected = cp.predict(x, alpha=0.32).prediction_set
    assert to_numpy(missed_fraction(selected, y)).mean() == 0.25
    assert to_numpy(selected).sum(axis=1).mean() == 1.5


def test_anomaly_false_alarms():
    cp = CRC(
        IDPredictor(),
        postprocessor=lambda score, threshold: score > threshold,
        loss_function=lambda alarms, normal: ops.cast(alarms, "float32") * normal,
        loss_function_upper_bound=1,
    )
    # One false alarm allowed among seven normals: threshold 6/8.
    cp.calibrate(ops.arange(1, 8, dtype="float32") / 8, ops.ones((7,)))
    scores = tensor([0.1, 0.55, 0.75, 0.8, 0.7, 0.9, 0.95], "float32")
    alarms = to_numpy(cp.predict(scores, alpha=0.3).prediction_set)
    assert alarms[:4].mean() == 1 / 4
    assert alarms[4:].mean() == 2 / 3
