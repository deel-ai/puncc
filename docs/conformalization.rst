Conformal predictors
====================

The :doc:`architecture tutorial <puncc_architecture>` traces a prediction from
the underlying model through calibration to the returned set. For the simplest
extension, see :doc:`custom_methods`.

.. _inspect-split-scores:

Inspect scores and recover the quantile
---------------------------------------

After ``cp.calibrate(...)``, a split predictor keeps its nonconformity scores
in ``cp.calibration_context.nc_scores``. The scores stay the same when we
change ``alpha``. The quantile is computed at prediction time.

Let’s recover the half-width of a :class:`~deel.puncc.regression.SplitConformalRegression`
interval. We already have five predictions, so we’ll pass them through
:class:`~deel.puncc.core.predictors.IDPredictor`.

.. testcode::

   from deel.puncc.config import set_backend
   set_backend("numpy")

   import numpy as np
   from deel.puncc import ops
   from deel.puncc.core.predictors import IDPredictor
   from deel.puncc.regression import SplitConformalRegression

   cp = SplitConformalRegression(IDPredictor())
   predictions = np.array([4., 7., 2., 8., 6.])
   observed = np.array([5., 4., 2., 6., 7.])
   cp.calibrate(predictions, observed)
   scores = cp.calibration_context.nc_scores
   print(cp.len_calibr, ops.convert_to_numpy(scores).tolist())

.. testoutput::

   5 [1.0, 3.0, 0.0, 2.0, 1.0]

For ordinary **unweighted split prediction**, append infinity with
:meth:`~deel.puncc.core.split.SplitConformalPredictor.extend_scores_with_inf`
to apply the :ref:`finite-sample correction <theory splitcp>`. With
:math:`\alpha=0.2`, we take the fifth smallest of the six values. The
empirical quantile uses no interpolation. Let’s check the resulting interval
for a new prediction of 10.

.. testcode::

   alpha = 0.2
   augmented = cp.extend_scores_with_inf(scores)
   q = ops.weighted_quantile(augmented, 1 - alpha, axis=0)
   result = cp.predict(np.array([10.]), alpha=alpha)
   print(ops.item(q), ops.convert_to_numpy(result.prediction_set).tolist())

.. testoutput::

   3.0 [[7.0, 13.0]]

With very few calibration examples the selected value can be infinite.
For class-conditional calibration, use the scores of each class separately.
Weighted methods may need the test inputs as well. If you already have model
predictions, use ``conformalize`` with the appropriate context and inputs.

Lifecycle and results
---------------------

.. autoclass:: deel.puncc.core.conformal.ConformalPredictor
   :members: fit, calibrate, predict, len_calibr, reset_calibration, compute_calibration_state, conformalize, save, load

.. autoclass:: deel.puncc.core.conformal.ConformalPrediction

.. autoclass:: deel.puncc.core.calibration.CalibrationContext
   :members: keys, items, size, update, clear

Building blocks
---------------

.. autoclass:: deel.puncc.core.split.SplitConformalPredictor
   :members: compute_calibration_state, conformalize, extend_scores_with_inf

.. autoclass:: deel.puncc.core.split.PresetSplitConformalPredictor

.. autoclass:: deel.puncc.core.split.WeightedQuantileMixin

.. autoclass:: deel.puncc.core.conformal.GroupConditionalMixin

.. autoclass:: deel.puncc.core.cross_conformal.CrossConformalPredictor
