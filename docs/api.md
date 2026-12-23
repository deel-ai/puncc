# 💻 API

## Predictors by task

Choose a task to find the methods available on each predictor. For split
prediction, start with {py:meth}`~deel.puncc.core.conformal.ConformalPredictor.fit`
if your model needs training, then {py:meth}`~deel.puncc.core.conformal.ConformalPredictor.calibrate`
and {py:meth}`~deel.puncc.core.conformal.ConformalPredictor.predict`.

```{toctree}
:maxdepth: 1

api_regression
api_classification
api_object_detection
api_anomaly_detection
api_risk_control
```

Curious about the threshold used for a prediction? Let’s
{ref}`inspect the nonconformity scores and recover the quantile <inspect-split-scores>`.

## Building your own predictor

In the [Quickstart](getting_started.md), we used a few lines of code to
conformalize a linear regression model. Let's say we want to experiment with
another nonconformity score. Which part of the algorithm do we need to change?

Let's take the example of split conformal regression. We can follow the data
from our prediction model to the construction of the prediction interval:

```{image} assets/split-workflow.svg
:alt: Fit the model on the training data. Calibrate by comparing predictions with observed targets. At prediction time combine a new prediction with the calibrated score quantile.
:align: center
```

The {py:class}`~deel.puncc.core.split.SplitConformalPredictor` class allows us
to specify both the function that computes the scores and the one that builds
the prediction sets. We'll illustrate how the two work together in
[this example](custom_methods.md).

```{toctree}
:maxdepth: 1

conformalization
prediction
splitting
nonconformity_scores
prediction_sets
corrections
custom_methods
```
