<!-- Banner -->
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner_light.png">
  <img src="docs/assets/banner_light.png" alt="Puncc" width="90%" align="right">
</picture>
</div>
<br>

<!-- Badges -->
<div align="center">
  <a href="#">
    <img src="https://img.shields.io/badge/Python-3.11%2B-efefef">
  </a>
  <a href="#">
    <img src="https://img.shields.io/badge/License-MIT-efefef">
  </a>
  <a href="https://github.com/deel-ai/puncc/actions/workflows/linter.yml">
    <img alt="PyLint" src="https://github.com/deel-ai/puncc/actions/workflows/linter.yml/badge.svg">
  </a>
  <a href="https://github.com/deel-ai/puncc/actions/workflows/tests.yml">
    <img alt="Tox" src="https://github.com/deel-ai/puncc/actions/workflows/tests.yml/badge.svg">
  </a>
  <a href="https://github.com/deel-ai/puncc/actions/workflows/tests-coverage.yml">
    <img alt="Coverage" src="https://raw.githubusercontent.com/deel-ai/puncc/badges/.github/badges/coverage.svg">
  </a>
</div>
<br>

***Puncc*** (short for **P**redictive **un**certainty **c**alibration and **c**onformalization) is an open-source Python library. It seamlessly integrates a collection of state-of-the-art conformal prediction algorithms and associated techniques for diverse machine learning tasks, including regression, classification, object detection and anomaly detection.
***Puncc*** can be used with any predictive model to provide rigorous uncertainty estimations.
Under exchangeability, split conformal prediction provides marginal coverage of at least $1-\alpha$ for a chosen miscoverage level $\alpha$.

Documentation is available [**online**](https://deel-ai.github.io/puncc/index.html).

## 📚 Table of contents

- [🐾 Installation](#-installation)
- [📖 Documentation](#-documentation)
- [👨‍🎓 Tutorials](#-tutorials)
- [🚀 QuickStart](#-quickstart)
- [📚 Citation](#-citation)
- [💻 Contributing](#-contributing)
- [🙏 Acknowledgments](#-acknowledgments)
- [👨‍💻 About the Developers](#-about-the-developers)
- [🔑 License](#-license)

## 🐾 Installation

With Python 3.11 or later, install PUNCC and the Quickstart dependencies
using pip or conda:

```bash
python -m pip install "puncc[numpy,sklearn]"
# or
conda install -c conda-forge puncc jax scikit-learn
```

With pip, replace `numpy` with `torch`, `tensorflow` or `jax` for other
backends. Add `interactive` for a Jupyter kernel. For development, see
[Contributing](CONTRIBUTING.md).

## 📖 Documentation

- [Documentation website](https://deel-ai.github.io/puncc/) · [Theory and references](docs/theory_overview.rst)
- [Migrating from 0.x](docs/migration.md) · [Building the documentation](CONTRIBUTING.md#documentation)

<a id="-tutorials"></a>
## 👨‍🎓 Tutorials

| Task | Notebooks |
| --- | --- |
| Regression and anomaly detection | [scikit-learn](docs/puncc_intro_sklearn.ipynb), [PyTorch](docs/puncc_intro_torch.ipynb), [TensorFlow](docs/puncc_intro_tensorflow.ipynb) |
| Classification | [MNIST](docs/puncc_intro_classification.ipynb), [Text classification](docs/puncc_nlp.ipynb) |
| Adaptive and sequential intervals | [Heteroskedastic data](docs/puncc_adaptive_methods.ipynb), [Time series](docs/puncc_timeseries.ipynb) |
| Group coverage and risk control | [Mondrian prediction](docs/puncc_mondrian.ipynb), [Multilabel CRC](docs/puncc_crc.ipynb) |
| Object detection | [Matched boxes and image-level losses](docs/puncc_conformal_object_detection.ipynb), [Triple CRC on COCO](docs/puncc_triple_crc_coco.ipynb) |
| Extending PUNCC | [Architecture and custom methods](docs/puncc_architecture.ipynb), [Multiple backends](docs/puncc_multi_backend.ipynb) |

## 🚀 Quickstart

Let's consider a linear regression model. How can we provide a prediction
interval around each of its predictions?

![Point predictions and calibrated intervals on the diabetes dataset](docs/assets/conformal-regression.png)

We'll use the same diabetes dataset as in the [scikit-learn tutorial](docs/puncc_intro_sklearn.ipynb).
We'll keep the last 100 observations for evaluation and the 100 preceding
them for calibration. Our target marginal coverage is 90%.

```python
from deel.puncc.config import set_backend
set_backend("numpy")

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from deel.puncc.regression import SplitConformalRegression
from deel.puncc.metrics import regression_mean_coverage, regression_sharpness

X, y = load_diabetes(return_X_y=True)
X = X[:, 2:3]  # Standardized body mass index
cp = SplitConformalRegression(LinearRegression())
cp.fit(X[:-200], y[:-200])
cp.calibrate(X[-200:-100], y[-200:-100])
result = cp.predict(X[-100:], alpha=0.1)
lower, upper = result.prediction_set.T
print(f"Empirical coverage: {regression_mean_coverage(y[-100:], lower, upper):.1%}")
print(f"Average width: {regression_sharpness(lower, upper):.2f}")
```

In this example, 95 of the 100 test observations fall inside the intervals.
If your model is already trained, you can skip `fit` and proceed directly to
`calibrate`. Curious about what happens during calibration? Let's go through
the computations together in the [architecture tutorial](docs/puncc_architecture.ipynb).

### Implemented algorithms

| Module | Methods |
| --- | --- |
| [`deel.puncc.regression`](docs/regression.rst) | `SplitConformalRegression`, `LocallyAdaptiveCP`, `LeverageWeightedCP`, `CQR`, `EnbPIRegressor` |
| [`deel.puncc.core.cross_conformal`](docs/regression.rst) | `CVPlusRegressor` |
| [`deel.puncc.classification`](docs/classification.rst) | `LAC`, `ClassConditionalLAC`, `APS`, `RAPS` |
| [`deel.puncc.anomaly_detection`](docs/anomaly_detection.rst) | `SplitCAD` |
| [`deel.puncc.od`](docs/object_detection.rst) | `SplitBoxWise`, `models.BoxWiseODCP`, `models.TripleCRC` |
| [`deel.puncc.core.CRC`](docs/risk_control.rst) | `CRC` |

## 📚 Citation

If you use our library for your work, please cite our paper:

```
@inproceedings{mendil2023puncc,
  title={PUNCC: a Python Library for Predictive Uncertainty Calibration and Conformalization},
  author={Mendil, Mouhcine and Mossina, Luca and Vigouroux, David},
  booktitle={Conformal and Probabilistic Prediction with Applications},
  pages={582--601},
  year={2023},
  organization={PMLR}
}
```

*Puncc* has been used to support the work presented in our COPA 2022 paper on conformal prediction for time series.

```
@inproceedings{mendil2022robust,
  title={Robust Gas Demand Forecasting With Conformal Prediction},
  author={Mendil, Mouhcine and Mossina, Luca and Nabhan, Marc and Pasini, Kevin},
  booktitle={Conformal and Probabilistic Prediction with Applications},
  pages={169--187},
  year={2022},
  organization={PMLR}
}
```


## 🙏 Acknowledgments

<img align="right" src="https://www.irt-saintexupery.com/wp-content/uploads/logo-DEEL.png" width="25%">
This project received funding from the French ”Investing for the Future – PIA3” program within the Artificial and Natural Intelligence Toulouse Institute (ANITI). The authors gratefully acknowledge the support of the <a href="https://www.irt-saintexupery.com/deel/"> DEEL </a> project.

## 👨‍💻 About the Developers

Puncc's development team is a group of passionate scientists and engineers who are committed to developing a dependable and user-friendly open-source software. We are always looking for new contributors to this initiative. If you are interested in helping us develop puncc, please feel free to get involved.

## 💻 Contributing

Contributions are welcome! Feel free to report an issue or open a pull
request. Take a look at our guidelines [here](CONTRIBUTING.md).

## 🔑 License

The package is released under [MIT](LICENSES/headers/MIT-Clause.txt) license.
