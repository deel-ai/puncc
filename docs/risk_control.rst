🎯 Conformal risk control
===========================

If three labels are correct and we miss one, should we count the whole
prediction as a failure? We could instead assign it a loss of :math:`1/3`.

.. raw:: html

   <span id="deel.puncc.core.CRC.CRC"></span>

:class:`~deel.puncc.core.CRC.CRC`
    Choose a bounded loss that decreases as predictions become more
    conservative. Calibrate a postprocessing parameter to control the
    **expected loss**, as in :doc:`multilabel classification <puncc_crc>`.

:class:`~deel.puncc.od.models.TripleCRC`
    For :doc:`object detection <object_detection>`, set separate risk budgets
    for filtering proposals, expanding boxes and including labels. See the
    :doc:`COCO example <puncc_triple_crc_coco>`.
