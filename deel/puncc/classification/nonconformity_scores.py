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
Nonconformity score functions for conformal classification.
"""

from collections.abc import Callable

from deel.puncc.typing import TensorLike, NCScoreFunction
from deel.puncc import ops
from deel.puncc.backend.keras import random


def _lac_score(y_pred: TensorLike, y_true: TensorLike) -> TensorLike:
    true_scores = ops.take_along_axis(y_pred, y_true[..., None], axis=-1)
    return 1 - ops.squeeze(
        true_scores,
        axis=-1,
    )


def lac_score() -> NCScoreFunction:
    """
    Return a LAC nonconformity score function.

    The returned function computes ``1 - p_true``, where ``p_true`` is the predicted probability of the true class.

    It expects class probabilities with shape ``(n, K)`` and integer class labels with shape ``(n,)``.

    Returns:
        A function returning one nonconformity score per sample.
    """
    return _lac_score


def raps_score(
    lambd: float = 0,
    k_reg: int = 1,
    rand: bool = True,
    default_u: float = 0,
    random_state: int | None = None,
) -> NCScoreFunction:
    """
    Return a Regularized Adaptive Prediction Sets (RAPS) score function.

    Classes are ranked by decreasing predicted probability.
    The score combines the cumulative probability of classes preceding the true
    class, a contribution from its probability, and a rank-dependent regularization penalty.

    Args:
        lambd:
            Non-negative regularization strength. Defaults to zero.
        k_reg:
            Rank threshold beyond which the regularization penalty
            is applied. Defaults to one.
        rand:
            Whether to multiply the true-class probability by a
            uniform random variable. When False, the multiplier is
            ``1 - default_u``.
        default_u:
            The default value for the randomization factor when ``rand`` is False.
            Defaults to 0 (include the true class). Has to be in the interval [0, 1].

    Returns:
        A function accepting class probabilities of shape ``(n, K)``
        and integer class labels of shape ``(n,)``, returning one
        score per sample.

    Raises:
        ValueError:
            If ``lambd`` or ``k_reg`` is negative.

    Notes:
        Equal class probabilities are randomly ordered regardless of ``rand``.
    """
    ranked_scores = _ranked_raps_scores(
        lambd, k_reg, rand, default_u, random_state
    )

    def _raps_score(y_pred: TensorLike, y_true: TensorLike) -> TensorLike:
        order, scores = ranked_scores(y_pred)
        ranks = ops.argsort(order, axis=-1)
        true_rank = ops.take_along_axis(ranks, y_true[..., None], axis=-1)
        true_score = ops.take_along_axis(scores, true_rank, axis=-1)
        return ops.squeeze(true_score, axis=-1)

    return _raps_score


def _ranked_raps_scores(
    lambd: float,
    k_reg: int,
    rand: bool,
    default_u: float,
    random_state: int | None,
) -> Callable[[TensorLike], tuple[TensorLike, TensorLike]]:
    """Share the ranking and nc score arithmetic between calibration and prediction."""
    if lambd < 0:
        raise ValueError(f"`lambd` must be >= 0, got {lambd}")
    if k_reg < 0:
        raise ValueError(f"`k_reg` must be >= 0, got {k_reg}")

    if not 0 <= default_u <= 1:
        raise ValueError(
            f"`default_u` must be in the interval [0, 1], got {default_u}"
        )

    seed_generator = None

    def ranked_scores(y_pred: TensorLike) -> tuple[TensorLike, TensorLike]:
        """Compute ranked nc scores for the given predicted probabilities.

        Args:
            y_pred: Predicted class probabilities of shape (n, K).

        Returns:
            A tuple containing:
                - order: The indices that sort the classes by decreasing probability.
                - scores: The corresponding ranked nc scores with regularization and randomization applied.
        """
        nonlocal seed_generator

        # Delay initialization until the backend has been selected.
        if seed_generator is None and random_state is not None:
            seed_generator = random.SeedGenerator(random_state)

        # Randomize ties independently of the boundary randomization.
        tie_break = random.uniform(
            ops.shape(y_pred), dtype=y_pred.dtype, seed=seed_generator
        )
        shuffle = ops.argsort(tie_break, axis=-1)
        shuffled = ops.take_along_axis(y_pred, shuffle, axis=-1)
        order = ops.take_along_axis(
            shuffle, ops.argsort(-shuffled, axis=-1), axis=-1
        )
        sorted_p = ops.take_along_axis(y_pred, order, axis=-1)
        cdf = ops.cumsum(sorted_p, axis=-1)
        # Anchor the CDF at one even when, e.g., 30 float32 votes of 1/30
        # accumulate to 1.0000004. Never divide by a boundary probability.
        cdf = cdf / cdf[..., -1:]
        ranks = ops.arange(1, ops.shape(y_pred)[-1] + 1, dtype=cdf.dtype)
        penalty = lambd * ops.maximum(ranks - k_reg, 0)
        if not rand and default_u == 0:
            return order, cdf + penalty

        # Angelopoulos et al., Eq. (4): one uniform per observation, shared
        # by all candidate labels. A zero-mass interval has equal endpoints.
        before = ops.concatenate(
            [ops.zeros_like(cdf[..., :1]), cdf[..., :-1]], axis=-1
        )
        if rand:
            draws = random.uniform(
                ops.shape(cdf)[:-1], dtype=cdf.dtype, seed=seed_generator
            )
            fraction = ops.expand_dims(draws, axis=-1)
        else:
            fraction = 1 - default_u
        return order, before + fraction * (cdf - before) + penalty

    return ranked_scores


def aps_score(
    rand: bool = True, default_u: float = 0, random_state: int | None = None
) -> NCScoreFunction:
    """
    Return an Adaptive Prediction Sets (APS) score function.
    APS is equivalent to RAPS with zero regularization.

    Args:
        rand:
            Whether to randomize the true-class probability
            contribution. Defaults to True.
        default_u:
            The default value for the randomization factor when ``rand`` is False.
            Defaults to 0 (include the true class). Has to be in the interval [0, 1].

    Returns:
        An APS nonconformity score function.

    Notes:
        Equal class probabilities are randomly ordered even when ``rand`` is False.
    """

    return raps_score(
        lambd=0,
        k_reg=1,
        rand=rand,
        default_u=default_u,
        random_state=random_state,
    )
