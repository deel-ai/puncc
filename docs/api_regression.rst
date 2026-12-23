Regression predictors
=====================

.. currentmodule:: deel.puncc.regression

:class:`SplitConformalRegression` · :class:`LocallyAdaptiveCP` ·
:class:`LeverageWeightedCP` · :class:`CQR` ·
:class:`~deel.puncc.core.cross_conformal.CVPlusRegressor` · :class:`EnbPIRegressor`

For split methods, :meth:`~deel.puncc.core.conformal.ConformalPredictor.predict`
returns point predictions and intervals with lower and upper endpoints on the
last axis. See :ref:`split regression <theory splitcp>` and the
:doc:`adaptive regression tutorial <puncc_adaptive_methods>`.

Split methods
-------------

See :doc:`regression` to choose a predictor. After calibration, you can
:ref:`recover the score quantile <inspect-split-scores>` from
``cp.calibration_context.nc_scores``. For locally adaptive and leverage-weighted
intervals these scores are normalized: the half-width also depends on the test input.

.. autoclass:: SplitConformalRegression
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: LocallyAdaptiveCP
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: LeverageWeightedCP
   :members: fit, fit_leverage, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: CQR
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

Cross-validation and time series
--------------------------------

Both predictors calibrate during ``fit``. With EnbPI, inspect ``residuals``
and call ``update`` when the corresponding observations become available.

.. autoclass:: deel.puncc.core.cross_conformal.CVPlusRegressor
   :members: fit, predict, len_calibr

.. autoclass:: EnbPIRegressor
   :members: fit, predict, update, residuals, len_calibr, conformalize
