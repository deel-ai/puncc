🚩 Anomaly detection
======================

.. raw:: html

   <span id="deel.puncc.anomaly_detection.SplitCAD"></span>

:class:`~deel.puncc.anomaly_detection.SplitCAD`
    Use this when your model gives higher scores to more unusual examples.
    Calibrate the :ref:`decision threshold <theory cad>` on **normal**
    observations to control the probability of a false alarm.

How often do we catch a real anomaly? That's a separate question, which
requires examples of anomalies. Try the :doc:`Isolation Forest tutorial <puncc_intro_sklearn>`.
