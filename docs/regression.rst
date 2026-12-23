📈 Regression
===============

Do we expect the same prediction error everywhere? Let's start with what
we know about our model and the data available for calibration.

.. currentmodule:: deel.puncc.regression

.. raw:: html

   <span id="deel.puncc.regression.SplitConformalRegression"></span>
   <span id="deel.puncc.regression.LocallyAdaptiveCP"></span>
   <span id="deel.puncc.regression.LeverageWeightedCP"></span>
   <span id="deel.puncc.regression.CQR"></span>

:class:`SplitConformalRegression`
    Start with a point predictor. A :ref:`quantile of its absolute errors <theory splitcp>`
    gives the same interval width for every input.

:class:`LocallyAdaptiveCP`
    Use a second model to :ref:`estimate the error scale <theory lacp>` and
    widen the intervals for more difficult observations.

:class:`LeverageWeightedCP`
    Use :ref:`leverage <theory lwcp>` to adapt intervals to the position of
    each input relative to the training data.

:class:`CQR`
    Already predicting lower and upper quantiles? :ref:`Calibrate their endpoints <theory cqr>`
    to obtain intervals that can be asymmetric.

.. raw:: html

   <span id="deel.puncc.core.cross_conformal.CVPlusRegressor"></span>
   <span id="deel.puncc.regression.EnbPIRegressor"></span>

:class:`~deel.puncc.core.cross_conformal.CVPlusRegressor`
    If setting aside calibration data is costly, :ref:`train across folds <theory cvplus>`
    and use out-of-fold errors.

:class:`EnbPIRegressor`
    For :ref:`sequential forecasts <theory enbpi>`, use a bootstrap ensemble
    and update the residuals as new observations arrive.

Compare :doc:`adaptive intervals <puncc_adaptive_methods>` or try
:doc:`time series forecasting <puncc_timeseries>`.
