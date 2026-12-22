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
"""
Prediction set construction functions for conformal classification.
"""

from random import Random

from deel.puncc.typing import TensorLike, PredSetFunction
from deel.puncc import ops
from deel.puncc.classification.nonconformity_scores import _ranked_raps_scores


def _lac_set(
    y_pred: TensorLike, quantile: float | TensorLike
) -> list[TensorLike]:
    if ops.ndim(quantile) == 1:
        quantile = ops.expand_dims(quantile, axis=-1)

    mask = y_pred >= (1 - quantile)
    n_samples = len(y_pred)
    return [ops.where_1d(mask[i]) for i in range(n_samples)]


def lac_set() -> PredSetFunction:
    """
    Return a LAC prediction set function.

    The returned function includes each class whose predicted probability is at least ``1 - quantile``.

    Returns:
        A function accepting class probabilities of shape ``(n, K)`` and a calibration threshold,
        and returning one tensor of selected class indices per sample.

    Notes:
        Prediction sets may be empty.
    """
    return _lac_set


def raps_set(
    lambd: float = 0,
    k_reg: int = 1,
    rand: bool = True,
    default_u: float = 0,
    random_state: int | None = None,
) -> PredSetFunction:
    """
    Return a Regularized Adaptive Prediction Sets (RAPS) function.

    Classes are ordered by decreasing predicted probability, with random tie-breaking.
    Their cumulative probabilities are augmented with a rank-dependent regularization penalty.

    Args:
        lambd:
            Non-negative regularization strength.
        k_reg:
            Rank threshold beyond which regularization is applied.
        rand:
            Whether to randomize inclusion of the boundary class.
            When False, boundary inclusion is deterministic.
        default_u:
            With ``rand=False``, zero keeps the conservative crossing label
            (RAPS Algorithm 3). Values in (0, 1] instead invert the score
            with the corresponding fixed ``default_u``.

    Returns:
        A function accepting class probabilities of shape ``(n, K)`` and a calibration threshold, and
        returning a list of tensors containing the selected class indices for each sample.

    Raises:
        ValueError:
            If ``lambd`` or ``k_reg`` is negative.

    Notes:
        Returned class indices follow decreasing predicted probability rather than their original class order.
        Ties are randomly broken regardless of ``rand``.
    """

    # Derive a separate prediction stream even when both factories receive
    # the same seed. Replaying calibration draws violates APS Algorithm 1.
    seed = None if random_state is None else Random(random_state).getrandbits(31)
    ranked_scores = _ranked_raps_scores(lambd, k_reg, rand, default_u, seed)

    def _raps_set(
        y_pred: TensorLike, quantile: float | TensorLike
    ) -> list[TensorLike]:

        order, scores = ranked_scores(y_pred)
        quantile = ops.reshape(
            ops.cast(ops.convert_to_tensor(quantile), scores.dtype), (-1, 1)
        )
        # Scores are nondecreasing by rank, so passing labels form a prefix.
        sizes = ops.sum(scores <= quantile, axis=-1)
        if not rand and default_u == 0:
            sizes = ops.minimum(sizes + 1, ops.shape(order)[-1])
        return [labels[:size] for labels, size in zip(order, sizes)]

    return _raps_set


def aps_set(
    rand: bool = True, random_state: int | None = None
) -> PredSetFunction:
    """
    Return an Adaptive Prediction Sets (APS) prediction set function.
    APS is equivalent to RAPS with zero regularization.

    Args:
        rand:
            Whether to randomize inclusion of the boundary class.
            Defaults to True.

    Returns:
        A function returning one tensor of selected class indices per sample.
    """
    return raps_set(lambd=0, k_reg=1, rand=rand, random_state=random_state)
