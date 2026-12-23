# Welcome to PUNCC

```{image} assets/banner_light.png
:alt: DEEL PUNCC — A Conformal Prediction Library
:class: puncc-logo
```

👋 **PUNCC** (**P**redictive **un**certainty **c**alibration and **c**onformalization)
is an open-source Python library for **conformal prediction**. With a trained
model and a calibration dataset, we can quantify uncertainty without retraining
the model.

:::{container} puncc-start

```{button-ref} getting_started
:color: primary

🚀 Quickstart
```

```{button-ref} tutorials
:color: primary
:outline:

🎓 Tutorials
```

:::

## Before and after calibration

What changes when we conformalize a model? Let's compare its predictions
on the **same examples**, before (left) and after (right) calibration.

:::{container} puncc-gallery

[![Diabetes regression: a point prediction becomes an interval covering 95 of 100 test responses.](assets/compare-regression.png)](getting_started.md#conformal-regression)
[**Regression**](getting_started.md#conformal-regression) · How far might our prediction be from the observed value?

[![A tight box around a bus becomes a larger box covering the entire annotation.](assets/compare-detection.png)](puncc_triple_crc_coco.ipynb)
[**Object detection**](puncc_triple_crc_coco.ipynb) · Can you spot the part of the bus the first box missed?

[![The classifier predicts 2. The set contains both 2 and the true label, 1.](assets/compare-classification.png)](getting_started.md#conformal-classification)
[**Classification**](getting_started.md#conformal-classification) · Would you have guessed this digit was a *1*?

[![The Isolation Forest flags 89 of 200 normal observations before calibration and 13 afterwards.](assets/compare-anomaly.png)](getting_started.md#conformal-anomaly-detection)
[**Anomaly detection**](getting_started.md#conformal-anomaly-detection) · Each cross is a false alarm on a normal observation.

:::

:::{container} puncc-credit
Photo: [Volvo B10BLE, SgTransport](https://www.flickr.com/photos/sgtransport/8395338258/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), cropped with prediction overlays.
:::

## What does coverage mean?

In the regression example, we aimed for 90% coverage and observed 95%.
Why the difference? Under exchangeability, split conformal prediction gives
a [marginal coverage guarantee](theory_overview.rst): the interval covers a
new response with probability at least $1-\alpha$. The proportion covered
on a particular test set can vary.

To go further, have a look at the [user guide](guide.md) to choose a method,
or explore the [API](api.md) to build your own. You can use *puncc* with
[NumPy, PyTorch, TensorFlow and JAX](backend.md).

Already using *puncc*? The [migration guide](migration.md) illustrates the
changes from the 0.x API with a regression example.

```{toctree}
:hidden:
:caption: Getting started

getting_started
tutorials
guide
backend
```

```{toctree}
:hidden:
:caption: Conformal methods

regression
classification
object_detection
anomaly_detection
risk_control
```

```{toctree}
:hidden:
:caption: Reference

api
metrics
plotting
theory_overview
migration
```
