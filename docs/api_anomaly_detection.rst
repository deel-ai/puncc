Anomaly detector
================

Calibrate on **nominal** observations. The error controlled is the probability
of flagging a nominal observation, not the fraction of detected anomalies.
See :ref:`the anomaly score threshold <theory cad>` and the
:doc:`Isolation Forest tutorial <puncc_intro_sklearn>`.

Call ``detector.calibrate(X_calib)`` without labels. The values in
``detector.calibration_context.nc_scores`` are the anomaly scores on the
nominal observations. Their :ref:`corrected quantile <inspect-split-scores>`
is the decision threshold.

.. autoclass:: deel.puncc.anomaly_detection.SplitCAD
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration
