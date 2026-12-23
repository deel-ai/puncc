# 🔄 Migration from 0.x

Already using *puncc* in one of your projects? If you used to pass both the
fit and calibration subsets to `fit`, you'll now find two separate methods:
`fit` and `calibrate`. Let's see how this affects a typical regression example.

| Previous usage | Current API |
| --- | --- |
| `BasePredictor(model)` | Pass a callable or an estimator with `predict`; for classification pass `predict_proba`. |
| `train=False` / `is_trained=True` | Skip `fit` and call `calibrate` on a fitted model. |
| `BaseCalibrator` and a custom `ConformalPredictor` | Supply `nc_score_function` and `pred_set_function` to {py:class}`~deel.puncc.core.split.SplitConformalPredictor`. |
| `deel.puncc.api.splitting` | {doc}`splitting` in `deel.puncc.core.splitters`. |
| `DualPredictor` / `IdPredictor` | {py:class}`~deel.puncc.core.predictors.MultiPredictorStack` / {py:class}`~deel.puncc.core.predictors.IDPredictor`. |
| `SplitCP` | {py:class}`~deel.puncc.regression.SplitConformalRegression` (the old alias is deprecated). |
| `ClasswiseLAC` | {py:class}`~deel.puncc.classification.ClassConditionalLAC`. |
| `CVPlus` / `EnbPI` | {py:class}`~deel.puncc.core.cross_conformal.CVPlusRegressor` / {py:class}`~deel.puncc.regression.EnbPIRegressor`. |
| `deel.puncc.object_detection.SplitBoxWise` | {py:class}`~deel.puncc.od.SplitBoxWise`. |

## Reading the result

For ordinary split regression, replace the combined fit/calibration call and
three-value unpacking with:

```python
from deel.puncc.regression import SplitConformalRegression

cp = SplitConformalRegression(model)
cp.fit(X_fit, y_fit)
cp.calibrate(X_cal, y_cal)
result = cp.predict(X_test, alpha=0.1)
point = result.prediction
lower = result.prediction_set[..., 0]
upper = result.prediction_set[..., 1]
```

For classification, `result.prediction_set` contains a sequence of label sets,
not an array of interval endpoints. For task-specific workflows see the
[user guide](guide.md) and [tutorials](tutorials.md).
