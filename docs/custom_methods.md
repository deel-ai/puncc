# 🧩 Build a custom split method

In the [Quickstart](getting_started.md), all our prediction intervals had
the same width. Let's suppose the errors tend to be larger for observations
with large predicted values. How can we account for this information?

We'll divide each absolute error by $1+|\hat y|$ before computing the
calibration threshold. At prediction time, we'll multiply the threshold by
the same quantity to obtain the half-width of the interval.

```{testcode}
from deel.puncc.config import set_backend
set_backend("numpy")

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from deel.puncc import ops
from deel.puncc.core.split import SplitConformalPredictor

def scale(prediction):
    return 1 + ops.abs(prediction)

def score(prediction, target):
    return ops.abs(target - prediction) / scale(prediction)

def interval(prediction, quantile):
    radius = quantile * scale(prediction)
    return ops.stack([prediction - radius, prediction + radius], axis=-1)

X, y = make_regression(n_samples=300, noise=5, random_state=42)
cp = SplitConformalPredictor(
    model=LinearRegression(), nc_score_function=score, pred_set_function=interval
)
cp.fit(X[:150], y[:150])
cp.calibrate(X[150:250], y[150:250])
bounds = cp.predict(X[250:], alpha=0.1).prediction_set
assert bounds.shape == (50, 2)
```

`cp.calibration_context.nc_scores` stores the calibration scores. Choose the
scale using the fit data, not the held-out calibration or test outcomes. For
learned dispersion, use {py:class}`~deel.puncc.regression.LocallyAdaptiveCP`.

## Multiple model outputs

{py:class}`~deel.puncc.regression.CQR` expects a lower and an upper quantile
prediction. With two separately trained neural networks, stack the outputs in
that order. For example, with a matching PyTorch or TensorFlow backend:

```python
from deel.puncc.core.predictors import MultiPredictorStack
from deel.puncc.regression import CQR

cp = CQR(MultiPredictorStack(lower_model, upper_model))
cp.calibrate(X_cal, y_cal)
result = cp.predict(X_test, alpha=0.1)
```

Each callable should return one scalar per example. For a full training example
see [adaptive regression](puncc_adaptive_methods.ipynb). The [architecture
tutorial](puncc_architecture.ipynb) shows how to combine a new score with a
splitter, a custom calibration state and group-specific thresholds.
