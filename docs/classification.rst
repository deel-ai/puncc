📊 Classification
===================

Our classifier returns a probability for each class. Which labels should
we keep in the prediction set?

.. currentmodule:: deel.puncc.classification

.. raw:: html

   <span id="deel.puncc.classification.LAC"></span>

:class:`LAC`
    Use a :ref:`single probability threshold <theory lac>` for all labels.
    If no probability reaches the threshold, the set is empty.

.. raw:: html

   <span id="deel.puncc.classification.APS"></span>

:class:`APS`
    Use :ref:`cumulative probability <theory aps>` in decreasing order of
    confidence to adapt the set size to each observation.

.. raw:: html

   <span id="deel.puncc.classification.RAPS"></span>

:class:`RAPS`
    If APS includes many unlikely labels, :ref:`penalize low ranks <theory raps>`.

.. raw:: html

   <span id="deel.puncc.classification.ClassConditionalLAC"></span>

:class:`ClassConditionalLAC`
    If good overall coverage hides errors on a particular class, calibrate
    :ref:`one threshold per true class <theory classwise>`.

Try :doc:`handwritten digits <puncc_intro_classification>` or compare
:doc:`coverage across classes <puncc_mondrian>`. If several labels can be
correct **at once**, see :doc:`multilabel risk control <puncc_crc>`.
