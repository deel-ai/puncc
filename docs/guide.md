# 🧭 User guide

Let's say we already have a trained model. What would count as an error for
our application? Missing a label, raising a false alarm and drawing a box
that's too small are three different events. Our choice of calibration data
and the way we evaluate the results depend on that distinction.

## 🎯 What would we like to control?

| Task | What goes into calibration? | What do we measure on new data? |
| --- | --- | --- |
| [Regression](regression.rst) | Point or quantile predictions and observed responses | Interval coverage and width |
| [Classification](classification.rst) | Class probabilities and one true label per example | Label coverage and set size |
| [Anomaly detection](anomaly_detection.rst) | Anomaly scores on normal observations | False alarms on normal data and detection rate on anomalies |
| [Matched boxes](object_detection.rst) | Predicted boxes paired with annotations | Containment and area per box |
| [Whole images](puncc_conformal_object_detection.ipynb) | All proposals and annotations, including unmatched objects | Loss per image, recall, box area and number of labels |
| [Multilabel risk control](risk_control.rst) | Label scores, all true labels and a bounded loss | Mean loss and set size |

## ⚙️ From a fitted model to a calibrated prediction

For a split method, keep calibration examples separate from training and
model selection. If your model is already fitted, skip `fit`. Call `calibrate`
once, then reuse the calibration information for new batches. Keep a third
subset for evaluation. The usual [marginal guarantee](theory_overview.rst)
assumes exchangeability of calibration and new examples.

### One true label per example

Can we use a classifier trained outside *puncc*? Let's take the example of
a logistic regression model from scikit-learn. We'll use `predict_proba` to
retrieve the **probabilities** of all the classes. The integer labels in this
example correspond to the column indices of the probability matrix.

```{testcode}
from deel.puncc.config import set_backend
set_backend("numpy")

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from deel.puncc.classification import APS
from deel.puncc.metrics import classification_mean_coverage, classification_mean_size

X, y = make_classification(n_samples=500, n_classes=4, n_informative=6, random_state=42)
classifier = LogisticRegression(max_iter=500).fit(X[:250], y[:250])
cp = APS(model=classifier.predict_proba, random_state=42)
cp.calibrate(X[250:400], y[250:400])
sets = cp.predict(X[400:], alpha=0.1).prediction_set
assert len(sets) == 100
coverage = classification_mean_coverage(y[400:], sets)
mean_size = classification_mean_size(sets)
assert 0 <= coverage <= 1 and 0 <= mean_size <= 4
```

What if the overall coverage looks good, but we often miss one particular
class? Compute coverage **within each class**. In the [Mondrian tutorial](puncc_mondrian.ipynb),
we'll calibrate separately by class, then apply the same idea to groups of
regression examples.

### Normal observations without labels

This time we have a detector that returns one score per observation. Higher
scores indicate more unusual examples. Suppose we've already saved the scores.
Can we calibrate without running the detector again? Let's try it with
{py:class}`~deel.puncc.core.predictors.IDPredictor`, which returns its input.

```{testcode}
import numpy as np
from deel.puncc.anomaly_detection import SplitCAD
from deel.puncc.core.predictors import IDPredictor

normal_scores = np.linspace(0.01, 0.99, 99)
new_scores = np.array([0.10, 0.72, 0.98])
detector = SplitCAD(IDPredictor())
detector.calibrate(normal_scores)
flags = detector.predict(new_scores, alpha=0.05).prediction_set
print(flags.tolist())
```

```{testoutput}
[False, False, True]
```

We flagged the third observation. Was it a false alarm? We can only tell
if we know whether that observation was normal. In the [two moons example](getting_started.md#conformal-anomaly-detection),
we deliberately evaluate on normal observations to count false alarms.

### Several labels or objects per example

Suppose three objects are present in an image, but our detector finds only
two. Even if both boxes contain their targets, we missed a third of the objects.
Which quantity would you like to calibrate?

- **Containment on matched boxes.** Use {py:class}`~deel.puncc.od.SplitBoxWise`
  on aligned coordinates. For varying numbers of proposals, follow the
  [matching example](puncc_conformal_object_detection.ipynb).
- **Loss over whole images.** Keep all annotations from an image together.
  With {py:class}`~deel.puncc.od.models.TripleCRC`, we can include missed
  objects in the loss. Here's the prediction step from the [COCO tutorial](puncc_triple_crc_coco.ipynb),
  after choosing the detector, matching rule and three losses:

```python
triple.calibrate(X_cal, y_cal)
raw, final = triple.predict(X_test, alpha_conf=0.15, alpha_loc=0.30, alpha_class=0.20)
```

The three budgets concern **expected losses** for detection, localization
and classification respectively. They don't give a joint coverage level.
Compare recall and precision, then check how much the boxes and label sets
grew. In the [multilabel tutorial](puncc_crc.ipynb), we use the more general
{py:class}`~deel.puncc.core.CRC.CRC` to control the average fraction of true
labels missed, even when there are no boxes at all.

## 🔀 Do we always need a calibration dataset?

When a separate calibration split would leave too little data to train on,
CV+ fits one model per fold. Each residual comes from a model that did not
train on that example. The held-out residuals and fold-specific predictions
form the interval endpoints. For a regression example:

```{testcode}
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from deel.puncc.core.cross_conformal import CVPlusRegressor

X, y = make_regression(n_samples=240, n_features=4, noise=10, random_state=42)
cv = CVPlusRegressor(LinearRegression(), K=5, random_state=42)
cv.fit(X[:200], y[:200])
intervals = cv.predict(X[200:], alpha=0.1).prediction_set
assert intervals.shape == (40, 2)
```

{py:class}`~deel.puncc.regression.EnbPIRegressor` uses out-of-bag residuals and
can update them when observations arrive. Like CV+, it does not require a separate
call to `calibrate`. See the [time series example](puncc_timeseries.ipynb)
for the assumptions behind sequential updates.

## 🛠️ Going further

What if the error tends to increase with the predicted value? In the
[custom method example](custom_methods.md), we'll see how to account for
this by defining our own nonconformity score and prediction interval.
