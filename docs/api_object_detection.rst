Object detection predictors
===========================

:class:`~deel.puncc.od.SplitBoxWise` · :class:`~deel.puncc.od.models.BoxWiseODCP` ·
:class:`~deel.puncc.od.models.TripleCRC` · :class:`~deel.puncc.od.models.TripleConformalPredictor`

For :ref:`box-wise coverage <theory splitboxwise>`, first match predicted boxes
to annotated boxes. For image-level losses on detection, classification and
localization, see :doc:`puncc_conformal_object_detection` and
:doc:`puncc_triple_crc_coco`.

Matched boxes
-------------

For ``SplitBoxWise``, ``cp.calibration_context.nc_scores`` contains one
score per coordinate and matched box. To :ref:`recover the four quantiles
<inspect-split-scores>`, use ``axis=0`` and replace ``alpha`` with
``alpha / 4`` for the default Bonferroni correction.

.. autoclass:: deel.puncc.od.SplitBoxWise
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: deel.puncc.od.models.BoxWiseODCP
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration, boxwise_calibration_context

.. autoclass:: deel.puncc.od.models.ODLocalizationMixin

.. autoclass:: deel.puncc.od.models.ODClassificationMixin

Image-level risk control
------------------------

Start with a trained detector. Call ``calibrate`` on images and annotations,
then ``predict`` with the risk budgets for the enabled stages.

.. autoclass:: deel.puncc.od.models.TripleCRC
   :members: calibrate, predict, conformalize, reset_calibration

.. autoclass:: deel.puncc.od.models.TripleConformalPredictor
   :members: calibrate, predict, conformalize, reset_calibration

.. autoclass:: deel.puncc.od.models.ODConfidenceCRC
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: deel.puncc.od.models.ODLocalizationCRC
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

.. autoclass:: deel.puncc.od.models.ODClassificationCRC
   :members: fit, calibrate, predict, conformalize, len_calibr, reset_calibration

Detector inputs and outputs
---------------------------

.. autoclass:: deel.puncc.od.models._ODConformalPredictor

.. autoclass:: deel.puncc.od.base.BoxExtensionMode

.. autoclass:: deel.puncc.od.base.ODPrediction

.. autoclass:: deel.puncc.od.base.ODPredictionSequence

.. autoclass:: deel.puncc.od.base.PredictionSetSequence

.. autoclass:: deel.puncc.od.base.ODTarget

.. autoclass:: deel.puncc.od.models.ODPredictor

.. autoclass:: deel.puncc.od.models.ODPredictorLike

.. autoclass:: deel.puncc.od.models.PunccODPredictor

Matching and losses
-------------------

.. autoclass:: deel.puncc.od.matching.AssignmentMethod

.. autoclass:: deel.puncc.od.matching.AssignmentResult

.. autoclass:: deel.puncc.od.matching.MatchingDirection

.. autoclass:: deel.puncc.od.matching.AssignmentStrategy

.. autoclass:: deel.puncc.od.matching.HungarianMatcher

.. automodule:: deel.puncc.od.losses
   :members: ODLoss, ConfidenceLoss, LocalizationLoss, ClassificationLoss, DetectionRecallLoss, ClassificationCoverageLoss, BoxCoverageLoss, PixelCoverageLoss, JointCoverageLoss
