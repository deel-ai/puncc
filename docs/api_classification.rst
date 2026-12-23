Classification predictors
=========================

.. currentmodule:: deel.puncc.classification

:class:`LAC` · :class:`ClassConditionalLAC` · :class:`APS` · :class:`RAPS`

Supply class **probabilities** of shape ``(n_samples, n_classes)`` and integer
labels matching their column indices. See the :doc:`worked example <guide>`,
:eq:`aps-score` and :eq:`raps-score`. A prediction set can be empty.

See :doc:`classification` to choose a predictor. To inspect the scores used
by LAC, APS or RAPS, see :ref:`inspect-split-scores`. For :class:`ClassConditionalLAC`,
use ``cp.classwise_calibration_contexts[k].nc_scores`` for each represented
class ``k``. A class absent from calibration receives an infinite threshold.

.. autoclass:: LAC
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: ClassConditionalLAC
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: APS
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: RAPS
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration
