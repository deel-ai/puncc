# 🚀 Quickstart

How can we quantify the uncertainty associated with the predictions of a
machine learning model? Let's go through three examples:

- [📈 Conformal regression](#conformal-regression) on the diabetes dataset.
- [📊 Conformal classification](#conformal-classification) of handwritten digits.
- [🚩 Conformal anomaly detection](#conformal-anomaly-detection) on the two moons dataset.

## 🛠️ Installation

We'll use *puncc* with scikit-learn and the NumPy backend. With Python 3.11
or later, choose **one** of the following commands:

**pip**

```bash
python -m pip -U install puncc
```

**conda**

```bash
conda install -c conda-forge puncc 
```

Let's select our [backend](backend.md) before importing Keras or performing
any tensor operations. From here on, you can follow the three examples
independently. All the datasets are available with scikit-learn.

```{testcode}
from deel.puncc.config import set_backend

set_backend("numpy")
```

## 📈 Conformal regression

### 💾 Diabetes dataset

Let's consider the [diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset).
For each of the 442 patients, we have ten physiological variables and a
quantitative measure of disease progression one year later. For the sake of
illustration, we'll use only the body mass index (BMI) to predict this measure.

```{testcode}
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
X = X[:, 2:3]  # Standardized BMI

X_fit, y_fit = X[:-200], y[:-200]
X_calib, y_calib = X[-200:-100], y[-200:-100]
X_test, y_test = X[-100:], y[-100:]
```

Why do we need three subsets? We'll use the first 242 examples to **fit**
our model, the next 100 to **calibrate** the prediction intervals and the
last 100 to **evaluate** them.

### 🔮 Prediction model

We consider a simple linear regression model from scikit-learn. We can pass
it directly to {py:class}`~deel.puncc.regression.SplitConformalRegression`.

```{testcode}
from sklearn.linear_model import LinearRegression
from deel.puncc.regression import SplitConformalRegression

cp = SplitConformalRegression(LinearRegression())
cp.fit(X_fit, y_fit)
```

### ⚙️ Conformal prediction

We can now evaluate the errors made by our model on the calibration subset.
In this example, the **nonconformity score** is the absolute difference
between the predicted and the observed disease progression.

```{testcode}
cp.calibrate(X_calib, y_calib)
result = cp.predict(X_test, alpha=0.1)
point = result.prediction
lower, upper = result.prediction_set.T
print(f"First prediction: {point[0]:.1f} — interval: [{lower[0]:.1f}, {upper[0]:.1f}]")
```

```{testoutput}
First prediction: 171.7 — interval: [66.0, 277.4]
```

By setting $\alpha=0.1$, we aim for a **marginal coverage of 90%** under
exchangeability (see {eq}`marginal-coverage`). What proportion of the
observations in our test set actually fall inside the intervals?

```{testcode}
from deel.puncc.metrics import regression_mean_coverage, regression_sharpness

coverage = regression_mean_coverage(y_test, lower, upper)
width = regression_sharpness(lower, upper)
print(f"Empirical coverage: {coverage:.1%}; average width: {width:.2f}")
```

```{testoutput}
Empirical coverage: 95.0%; average width: 211.38
```

Let's use {py:func}`~deel.puncc.plotting.plot_prediction_intervals` to see
which observations we missed.

```{testcode}
import matplotlib.pyplot as plt
from deel.puncc.plotting import plot_prediction_intervals

ax = plot_prediction_intervals(y_test, lower, upper, X=X_test[:, 0], y_pred=point)
ax.set(xlabel="Body mass index (standardized)", ylabel="Disease progression after one year")
plt.show()
```

```{figure} assets/diabetes-intervals.png
:alt: Disease progression versus standardized BMI. The prediction band has constant width and five test observations fall outside it.

Prediction intervals obtained with split conformal regression. The crosses
indicate observations that are not covered.
```

On this particular test set, 95 observations out of 100 are covered. This
proportion can vary from one sample to another. Notice also that all the
intervals have the same width. How could we adapt it to the input? We explore
this question in the [adaptive regression tutorial](puncc_adaptive_methods.ipynb).

## 📊 Conformal classification

### 💾 Handwritten digits

Let's now tackle a classification problem. Given an image of a handwritten
digit, we would like to predict its label. But what if a *1* looks very much
like a *2*? Rather than selecting a single digit, we'll construct a
**prediction set**.

```{testcode}
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_fit, X_hold, y_fit, y_hold = train_test_split(X, y, test_size=800, random_state=42)
X_calib, y_calib = X_hold[:400], y_hold[:400]
X_test, y_test = X_hold[400:], y_hold[400:]
```

### 🔮 Prediction model

This time, let's train our classifier before using *puncc*. We'll need the
probabilities associated with all ten digits, which we can obtain through
the `predict_proba` method of our classifier.

```{testcode}
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
classifier.fit(X_fit, y_fit)
```

### ⚙️ Conformal prediction

We'll use the **Adaptive Prediction Sets** algorithm
({py:class}`~deel.puncc.classification.APS`). Since our classifier is already
trained, we can proceed directly to the calibration step.

```{testcode}
from deel.puncc.classification import APS

aps = APS(classifier.predict_proba, random_state=42)
aps.calibrate(X_calib, y_calib)
result = aps.predict(X_test, alpha=0.1)
sets = result.prediction_set
assert len(sets) == len(y_test)
```

```{figure} assets/digit-sets.png
:alt: Three handwritten digits. The classifier predicts 6, 2 and 9. APS returns the sets {6}, {2, 1} and {9, 7, 8}, respectively.

Point predictions and prediction sets for three test images.
```

Have a look at the middle image. The most likely digit according to our
classifier is *2*. The true label, *1*, is also included in the prediction
set. To see how the sets are constructed, check out the [theory overview](theory_overview.rst)
or the [MNIST tutorial with TensorFlow](puncc_intro_classification.ipynb).

## 🚩 Conformal anomaly detection

### 💾 Two moons dataset

Let's consider two crescent-shaped clusters of observations. We would like
to detect points that deviate from these clusters. How can we control the
probability of raising a false alarm on a new **normal** observation?

```{testcode}
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=1000, noise=0.07, random_state=42)
X_fit, X_calib, X_test = X[:500], X[500:800], X[800:]
```

### 🔮 Anomaly detection model

We'll use an Isolation Forest. In scikit-learn, `score_samples` returns
**lower** values for more anomalous observations. We change the sign so
that a higher score corresponds to a more unusual observation.

```{testcode}
from sklearn.ensemble import IsolationForest

forest = IsolationForest(random_state=42).fit(X_fit)

def anomaly_score(X):
    return -forest.score_samples(X)
```

### ⚙️ Conformal anomaly detection

We calibrate {py:class}`~deel.puncc.anomaly_detection.SplitCAD` on normal
observations only. Here, $\alpha=0.05$ corresponds to a target false positive
rate of at most 5% under exchangeability.

```{testcode}
from deel.puncc.anomaly_detection import SplitCAD

detector = SplitCAD(anomaly_score)
detector.calibrate(X_calib)
flags = detector.predict(X_test, alpha=0.05).prediction_set
assert flags.shape == (len(X_test),)
```

```{figure} assets/two-moons.png
:alt: Two crescent-shaped clusters of normal test observations. Crosses mark points flagged by the Isolation Forest before and after calibration.

The same Isolation Forest with its default decision threshold (left) and
the threshold obtained by conformal calibration (right).
```

All the test observations were sampled from the two moons distribution.
Each cross therefore represents a false alarm. In this example, the number
of false alarms drops from 89 to 13 out of 200. Why do we get 13 rather than
10? The guarantee concerns the probability of a false alarm, not the exact
number of alarms on a particular test set. In the
[scikit-learn tutorial](puncc_intro_sklearn.ipynb), we'll also consider
points sampled uniformly across the plane.
