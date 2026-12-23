Risk control and optimizers
===========================

For an exchangeable calibration and test sample, use a bounded loss that
decreases as the postprocessor becomes more conservative. Unlike prediction
set coverage, the target here is the **expected loss**. See :doc:`puncc_crc`
for the fraction of missed labels in multilabel classification.

Use ``crc.len_calibr`` to check how many calibration units contribute to
the risk correction. The context stores ``y_pred`` and ``y_calib``. CRC
uses these to select a postprocessing parameter from the loss at the requested
risk level, so there is no split conformal score quantile to retrieve.

.. autoclass:: deel.puncc.core.CRC.CRC
   :members: fit, calibrate, predict, conformalize, len_calibr, get_calibration_set_size, reset_calibration

.. autoclass:: deel.puncc.optimization.ScalarOptimizer

.. autoclass:: deel.puncc.optimization.BinarySearchOptimizer
