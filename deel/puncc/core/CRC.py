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
Conformal Risk Control (CRC) components.

This module implements the generic machinery required to calibrate postprocessing parameters according
to a bounded empirical risk.
"""

from __future__ import annotations
import math
from typing import Any, Callable, Generic, TypeAlias, TypeVar

import logging
import warnings

from deel.puncc.config import unguaranteed_predictions_allowed
from deel.puncc.core.calibration import CalibrationContext
from deel.puncc.core.conformal import ConformalPrediction, ConformalPredictor
from deel.puncc.typing import FitFunction, Predictor, PredictorLike, TensorLike
from deel.puncc.optimization import ScalarOptimizer, BinarySearchOptimizer
from deel.puncc.backend import ops
from deel.puncc.warnings import CalibrationWarning

logger = logging.getLogger(__name__)

TPrediction = TypeVar("TPrediction")
TTarget = TypeVar("TTarget")
TConformalPrediction = TypeVar("TConformalPrediction")

Postprocessor: TypeAlias = Callable[
    [TPrediction, float],
    TConformalPrediction,
]

RiskLossFunction: TypeAlias = Callable[
    [
        TConformalPrediction,
        TTarget,
    ],
    TensorLike,
]


class CRC(ConformalPredictor, Generic[TPrediction, TTarget, TConformalPrediction]):
    """
    Generic Conformal Risk Control (CRC) predictor.

    CRC calibrates a scalar postprocessing parameter to control the
    expected value of a bounded loss at a target risk level.

    For a calibration set of size n, the parameter is selected to
    satisfy the finite-sample corrected empirical risk constraint::

        (n * R_hat(lambda) + B) / (n + 1) <= alpha

    where R_hat is the mean calibration loss and B is an upper bound
    on the loss.

    Args:
        model: Underlying predictive model.
        postprocessor: Function applying a scalar calibration parameter to base predictions.
        loss_function: Bounded loss used to evaluate the risk of conformalized predictions.
        loss_function_upper_bound:
            Upper bound of the loss function.
            If omitted, the ``upper_bound`` attribute of ``loss_function`` is used.
            A ValueError is raised if neither is provided.
        fit_function: Optional custom function used to fit the predictive model.
        optimizer: Scalar optimizer used to calibrate the postprocessing parameter.
            Defaults to :class:`~deel.puncc.optimization.BinarySearchOptimizer`.
        lambda_bounds: Lower and upper bounds of the parameter search interval.

    Notes:
        The standard CRC guarantee requires exchangeable calibration and test observations,
        a loss bounded between zero and B, and a loss that is non-increasing and
        right-continuous with respect to the postprocessing parameter.

        The search interval must contain a sufficiently conservative parameter for the desired risk level.
        In particular, the standard CRC guarantee assumes a safe upper endpoint.

        These statistical assumptions are the responsibility of the caller and are not verified automatically.

        The calibrated parameter is computed when conformalizing predictions, not during the calibrate() call.
    """

    __slots__ = (
        "loss_function",
        "postprocessor",
        "B",
        "optimizer",
        "lambda_bounds",
    )

    def __init__(
        self,
        model: Predictor[TPrediction] | PredictorLike[TPrediction],
        *,
        postprocessor: Postprocessor[TPrediction, TConformalPrediction],
        loss_function,  #: RiskLossFunction[TConformalPrediction, TTarget],
        loss_function_upper_bound: float | None = None,
        fit_function: FitFunction | None = None,
        optimizer: ScalarOptimizer | None = None,
        lambda_bounds: tuple[float, float] = (0.0, 1.0),
    ):
        super().__init__(model, fit_function=fit_function)
        self.postprocessor = postprocessor
        self.loss_function = loss_function
        self.B = (
            loss_function_upper_bound
            if loss_function_upper_bound is not None
            else getattr(loss_function, "upper_bound", None)
        )
        if self.B is None:
            raise ValueError(
                "loss_function_upper_bound must be provided or loss_function must have an 'upper_bound' attribute."
            )
        self.optimizer = optimizer if optimizer is not None else BinarySearchOptimizer()
        self.lambda_bounds = lambda_bounds

    @property
    def len_calibr(self) -> int:
        return self.get_calibration_set_size(self.calibration_context)

    def _r_hat(
        self,
        lambd: float,
        calibration_context: CalibrationContext,
    ) -> float:
        """
        Compute the empirical risk for a postprocessing parameter.

        Args:
            lambd: Postprocessing parameter at which the empirical risk is evaluated.
            calibration_context: Calibration context containing model predictions and targets.

        Returns:
            Mean empirical loss over the calibration samples.
        """
        losses = self.loss_function(
            self.postprocessor(
                calibration_context.y_pred,
                lambd,
            ),
            calibration_context.y_calib,
        )
        return ops.item(ops.mean(losses))

    def get_calibration_set_size(self, calibration_context: CalibrationContext) -> int:
        """
        Return the number of calibration units used for risk correction.

        By default, each calibration observation contributes one loss.
        Subclasses may override this method when the statistical unit differs from the stored observation.

        Args:
            calibration_context:
                Context containing the calibration data.

        Returns:
            Number of calibration units used in the finite-sample risk correction.
        """
        return calibration_context.size

    def _get_lambda_from_alpha(
        self,
        alpha: float | TensorLike,
        calibration_context: CalibrationContext,
    ) -> float:
        """
        Compute the calibrated postprocessing parameter.

        The parameter is selected so that the finite-sample corrected empirical risk is below the requested risk level.

        Args:
            alpha: Requested risk level.
            calibration_context: Calibration context used to estimate the risk.

        Returns:
            Calibrated postprocessing parameter.

        Raises:
            ValueError:
                If alpha is greater than or equal to the loss upper bound.

        Warns:
            CalibrationWarning:
                If the risk constraint is infeasible and unguaranteed
                predictions are enabled, or if the optimizer returns
                an infeasible parameter despite a feasible upper bound.

        Notes:
            By default, the method rejects predictions for which the risk constraint
            cannot be satisfied within the specified bounds.

            This behavior can be relaxed by calling config.allow_unguaranteed_predictions().

            When the optimizer returns an infeasible parameter but lambda_max is
            feasible, lambda_max is used as a fallback.
        """
        if isinstance(alpha, ops.tensor_type):
            alpha = ops.item(alpha)

        if alpha >= self.B:  # type: ignore
            raise ValueError(
                f"alpha must be smaller than the loss upper bound B={self.B}."
            )

        n = self.get_calibration_set_size(calibration_context)

        def _lambda_loss(lambd: float) -> float:
            return (
                n
                / (n + 1)
                * self._r_hat(
                    lambd,
                    calibration_context,
                )
                + self.B / (n + 1)  # type: ignore
                - alpha
            )

        lambda_min, lambda_max = self.lambda_bounds

        loss_min = _lambda_loss(lambda_min)
        loss_max = _lambda_loss(lambda_max)

        if loss_min <= 0:
            return lambda_min

        if loss_max > 0:
            message = (
                "The risk constraint is not satisfied at the upper bound of the parameter search interval."
                "Statistical risk control cannot be guaranteed."
            )

            if not unguaranteed_predictions_allowed():
                raise ValueError(message)

            warnings.warn(
                message,
                CalibrationWarning,
                stacklevel=2,
            )
            return lambda_max

        lambd = self.optimizer(_lambda_loss, lambda_min, lambda_max)

        if not math.isfinite(lambd) or not lambda_min <= lambd <= lambda_max:
            raise ValueError(f"The optimizer returned an invalid parameter : {lambd}.")

        if _lambda_loss(lambd) > 0:
            warnings.warn(
                "No feasible lambda found within the specified bounds. The risk constraint may not be satisfied.",
                CalibrationWarning,
                stacklevel=2,
            )
            return lambda_max
        return lambd

    def conformalize(
        self,
        prediction: Any,
        alpha: float | TensorLike,
        calibration_context: CalibrationContext,
        *,
        X: Any | None = None,
    ) -> ConformalPrediction[Any, Any]:
        """
        Apply Conformal Risk Control to base model predictions.

        The postprocessing parameter is calibrated using the provided
        calibration context and the requested risk level.
        The resulting parameter is then applied to the supplied predictions.

        Args:
            prediction: Base predictions to conformalize.
            alpha: Requested risk level.
            calibration_context: Calibration context used to calibrate the postprocessing parameter.

        Returns:
            Base predictions and their conformalized counterpart.
        """
        lambda_hat = self._get_lambda_from_alpha(alpha, calibration_context)
        conformal_prediction = self.postprocessor(prediction, lambda_hat)
        return ConformalPrediction(prediction, conformal_prediction)
