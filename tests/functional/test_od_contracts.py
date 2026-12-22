"""Coordinate calibration on pooled boxes of two different sizes."""

import numpy as np
import pytest

from deel.puncc.core.predictors import IDPredictor
from deel.puncc.od.split import SplitBoxWise
from tests._utils import tensor, to_numpy


@pytest.mark.parametrize(
    "mode,expected",
    [("additive", [-1, -1, 1, 1]), ("multiplicative", [-0.5, -0.5, 0.5, 0.5])],
)
def test_split_boxwise_configuration_and_scores(mode, expected):
    cp = SplitBoxWise(IDPredictor(), box_extension_mode=mode)
    predicted = tensor([[0, 0, 2, 2]], "float32")
    actual = tensor([[1, 1, 3, 3]], "float32")
    np.testing.assert_allclose(
        to_numpy(cp.nc_score_function(predicted, actual)), [expected]
    )
    # Bonferroni at .2 gives rank 39 of 40. Only the two largest
    # calibration errors exceed .25, so the margin is .5 or 25% of side.
    X = tensor([[0, 0, 2, 2]] * 40, "float32")
    margins = tensor([[0.25]] * 38 + [[0.5], [0.75]], "float32")
    cp.calibrate(X, X + margins * tensor([-1, -1, 1, 1], "float32"))
    assert cp.predict(predicted, 0.2).prediction_set.shape == (1, 4, 2)

    boxes = tensor([[1, 1, 3, 3], [6, 6, 10, 10]], "float32")
    outer = to_numpy(cp.predict(boxes, 0.2).prediction_set)[..., 1]
    truth = np.array([[0.75, 0.75, 3.25, 3.25], [5.25, 5.25, 10.75, 10.75]])
    covered = (outer[:, :2] <= truth[:, :2]).all(axis=1) & (
        outer[:, 2:] >= truth[:, 2:]
    ).all(axis=1)
    area = np.prod(outer[:, 2:] - outer[:, :2], axis=1)
    assert covered.mean() == (0.5 if mode == "additive" else 1.0)
    assert area.mean() == (17 if mode == "additive" else 22.5)
