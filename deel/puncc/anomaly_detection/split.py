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
This module implements conformal anomaly detection procedures.
"""

from typing import Any, Iterable, Self
import logging

from deel.puncc.core.calibration import CalibrationContext
from deel.puncc.core.conformal import _check_calibration_samples
from deel.puncc.core.split import SplitConformalPredictor
from deel.puncc.typing import FitFunction, Predictor, PredictorLike, TensorLike

logger = logging.getLogger(__name__)


class SplitCAD(SplitConformalPredictor):
    """
    Calibrate an anomaly score on nominal observations.

    An observation is flagged if its score exceeds the calibrated threshold.
    See :ref:`conformal anomaly detection <theory cad>`.

    Args:
        model: Callable or estimator returning one score per observation.
            Higher scores must indicate more anomalous observations.
        fit_function: Optional function for fitting the underlying model.

    Example::

        from sklearn.datasets import make_moons
        from sklearn.ensemble import IsolationForest
        from deel.puncc.anomaly_detection import SplitCAD

        X, _ = make_moons(n_samples=500, noise=0.05, random_state=0)
        forest = IsolationForest(random_state=42).fit(X[:250])
        detector = SplitCAD(lambda x: -forest.score_samples(x))
        detector.calibrate(X[250:400])
        flags = detector.predict(X[400:], alpha=0.05).prediction_set
    """

    def _is_anomaly(
        self, scores: TensorLike, threshold: float | TensorLike
    ) -> TensorLike:
        return scores > threshold

    def __init__(
        self,
        model: Predictor | PredictorLike,
        *,
        fit_function: FitFunction | None = None,
    ) -> None:
        super().__init__(
            model=model,
            # TODO : revoir l'archi pour rendre ceci moins sale
            # deviendrait valide si nc_score_function méthode de SplitCP plutôt que argument du constructeur
            nc_score_function=lambda scores, _: scores,  # Unused in CAD
            pred_set_function=self._is_anomaly,
            fit_function=fit_function,
        )

    def calibrate(
        self, X_calib: Iterable[Any], y_calib: Iterable[Any] | None = None
    ) -> Self:
        """Store anomaly scores for a sample of nominal observations.

        Args:
            X_calib: Nominal calibration inputs.
            y_calib: Optional labels, unused for score computation.

        Returns:
            The calibrated detector.
        """
        _check_calibration_samples(X_calib, y_calib, require_y=False)
        self.reset_calibration()
        self.calibration_context.update(X_calib=X_calib, y_pred=self.model(X_calib))
        self.calibration_context = self.compute_calibration_state(
            self.calibration_context
        )
        logger.debug(
            "Calibrating %s on %d samples.",
            type(self).__name__,
            self.calibration_context.size,
        )
        return self

    def compute_calibration_state(
        self, calibration_context: CalibrationContext
    ) -> CalibrationContext:
        calibration_context.nc_scores = calibration_context.y_pred
        return calibration_context
