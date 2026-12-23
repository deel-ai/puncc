Model adapters
==============

Models can be callable or expose a ``predict`` method. Implement ``fit`` if
you want to train the model through the conformal predictor. For a fitted
model, start with ``calibrate`` instead.

.. autoclass:: deel.puncc.typing.Predictor

.. autoclass:: deel.puncc.typing.PredictorLike

.. autoclass:: deel.puncc.typing.Fittable

Adapters and composition
------------------------

.. automodule:: deel.puncc.core.predictors
   :members: make_predictor, MultiPredictorStack, stack_predictors, MeanVarPredictor, IDPredictor, LookupTablePredictor, SklearnWrapper
