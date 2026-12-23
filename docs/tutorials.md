# 🎓 Tutorials

Welcome to *puncc*'s tutorials! 👋

If you're new to conformal prediction, we suggest starting with the
[scikit-learn tutorial](puncc_intro_sklearn.ipynb). Together, we'll build
prediction intervals for a regression problem and see how a similar approach
can be used to detect anomalies.

## 📈 Regression and anomaly detection

We've kept the same diabetes data across the three introductions. Pick your
preferred framework or compare the intervals side by side.

- [scikit-learn](puncc_intro_sklearn.ipynb) · Calibrate a linear regressor, then use an Isolation Forest to detect anomalies on two moons.
- [PyTorch](puncc_intro_torch.ipynb) · Build an `nn.Module` and pass it directly to the conformal predictor.
- [TensorFlow](puncc_intro_tensorflow.ipynb) · Fit a Keras model and check which patients fall outside the prediction band.
- [Adaptive intervals](puncc_adaptive_methods.ipynb) · Compare four methods when the noise level changes with the input.
- [Time series forecasting](puncc_timeseries.ipynb) · Update prediction intervals as electricity transfer measurements arrive.

## 📊 Classification and multilabel prediction

- [Handwritten digits](puncc_intro_classification.ipynb) · Train a TensorFlow classifier on MNIST. Is that a *3* or an *8*?
- [Text classification](puncc_nlp.ipynb) · Turn DistilBERT scores into sets of possible topics for AG News articles.
- [Multilabel risk control](puncc_crc.ipynb) · When several labels are correct, control the expected fraction we miss.

## 🖼️ Object detection

- [Handwritten digits in a scene](puncc_conformal_object_detection.ipynb) · Match boxes to annotations, then see what happens when the detector misses a digit. This example runs on CPU with scikit-learn's built-in data.
- [Road vehicles on COCO](puncc_triple_crc_coco.ipynb) · Calibrate a pretrained YOLOS-Tiny detector with `TripleCRC` and inspect the boxes and labels on real photographs.

## 🧩 Groups, custom methods and backends

- [Mondrian prediction](puncc_mondrian.ipynb) · Compare overall and group-specific coverage in classification and regression.
- [Architecture and custom methods](puncc_architecture.ipynb) · Follow a measurement through calibration, then write a score, a prediction set and a mixin.
- [Combining backends](puncc_multi_backend.ipynb) · Compare PyTorch and TensorFlow workflows, then pair a PyTorch model with a scikit-learn random forest.

## 🛠️ Running a notebook

To run a notebook yourself, save the `.ipynb` using **View page source** on
its page, or open the file from `docs/` in Jupyter. Have a look at the
[installation instructions](getting_started.md) and the first cells for any
additional packages or datasets. Start a fresh kernel when changing
[backend](backend.md).

```{toctree}
:hidden:
:maxdepth: 1

Regression and anomaly detection with scikit-learn <puncc_intro_sklearn>
Regression with PyTorch <puncc_intro_torch>
Regression with TensorFlow <puncc_intro_tensorflow>
Adaptive regression <puncc_adaptive_methods>
Time series forecasting <puncc_timeseries>
Classifying digits with TensorFlow <puncc_intro_classification>
Text classification <puncc_nlp>
Multilabel risk control <puncc_crc>
Conformal object detection <puncc_conformal_object_detection>
Vehicle detection with Triple CRC <puncc_triple_crc_coco>
Mondrian classification and regression <puncc_mondrian>
Architecture and custom methods <puncc_architecture>
Choosing and combining backends <puncc_multi_backend>
```
