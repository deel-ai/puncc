🖼️ Object detection
======================

Suppose our detector finds two of the three digits in an image. Do we want
to cover the two matched digits, or also account for the one we missed?

.. raw:: html

   <span id="deel.puncc.od.SplitBoxWise"></span>
   <span id="deel.puncc.od.models.BoxWiseODCP"></span>

For matched objects
-------------------

:class:`~deel.puncc.od.SplitBoxWise`
    Already have one predicted box per annotation? Calibrate the four
    coordinates to :ref:`enclose the annotated box <theory splitboxwise>`.

:class:`~deel.puncc.od.models.BoxWiseODCP`
    When the number of proposals varies across images, match them to the
    annotations first. Combine this class with ``SplitBoxWise`` for coordinates
    or ``LAC`` for labels, as in the :doc:`digits tutorial <puncc_conformal_object_detection>`.

.. raw:: html

   <span id="deel.puncc.od.models.TripleCRC"></span>

For the whole image
-------------------

:class:`~deel.puncc.od.models.TripleCRC`
    Account for missed objects with **image-level losses**. Calibrate the
    confidence threshold, box margins and label sets with separate risk
    budgets. Try :doc:`vehicle detection on COCO <puncc_triple_crc_coco>`.

:class:`~deel.puncc.od.models.TripleConformalPredictor`
    Choose this when you want to supply your own combination of confidence,
    localization and classification predictors.

See :doc:`risk_control` for the general principle and the
:doc:`detection API <api_object_detection>` for matchers, losses and individual stages.
