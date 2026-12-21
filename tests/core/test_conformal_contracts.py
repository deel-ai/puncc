"""Direct contracts for orchestration, groups, and risk calibration."""

import numpy as np
import pytest

from deel.puncc import ops, config
from deel.puncc.core.calibration import CalibrationContext
from deel.puncc.core.conformal import (
    ConformalPredictor,
    ConformalPrediction,
    GroupConditionalMixin,
    NoopConformalPredictor,
    _validate_alpha,
    _check_calibration_samples,
)
from deel.puncc.core.CRC import CRC
from deel.puncc.core.predictors import (
    IDPredictor,
    LookupTablePredictor,
    SklearnWrapper,
    make_predictor,
    MeanVarPredictor,
    stack_predictors,
)
from deel.puncc.warnings import CalibrationWarning
from tests._utils import tensor, to_numpy


class SizedConformal(ConformalPredictor):
    def conformalize(self, prediction, alpha, calibration_context, *, X=None):
        return ConformalPrediction(prediction, prediction + calibration_context.size)


class GroupedSized(GroupConditionalMixin, SizedConformal):
    def conformalize_unknown_group(self, prediction, alpha, *, X=None):
        return ConformalPrediction(prediction, prediction - 1)


@pytest.mark.parametrize("alpha", [tensor, None])
def test_alpha_validation(alpha):
    values = tensor([0.25, 0.75], "float32") if alpha else 0.5
    _validate_alpha(values)
    for bad in [
        0.0,
        1.0,
        float("nan"),
        tensor([], "float32"),
        tensor([0.5, 1], "float32"),
    ]:
        with pytest.raises(ValueError, match="alpha"):
            _validate_alpha(bad)


def test_calibration_alignment_guards():
    for X, y in [([], []), ([1], None), ([1, 2], [1])]:
        with pytest.raises(ValueError):
            _check_calibration_samples(X, y)
    _check_calibration_samples([1], require_y=False)


def test_conformal_result_and_noop():
    result = ConformalPrediction("prediction", "set")
    assert tuple(result) == ("prediction", "set")
    assert len(result) == 2 and result[-1] == "set" and result[:] == tuple(result)
    cp = NoopConformalPredictor(IDPredictor())
    assert cp.calibrate() is cp
    assert cp.compute_calibration_state(CalibrationContext(X_calib=[1])).is_empty()
    X = tensor([1, 2], "float32")
    assert cp.predict(X, 0.5).prediction_set is X


def test_conformal_fit_callbacks_and_persistence(tmp_path):
    X = tensor([1, 2], "float32")
    cp = SizedConformal(IDPredictor()).calibrate(X, X)
    assert cp.predict(
        X, 0.5, alpha_correction=lambda a: a / 2
    ).prediction_set.shape == (2,)
    path = tmp_path / "state.pkl"
    cp.save(path)
    restored = SizedConformal.load(path, IDPredictor())
    assert restored.len_calibr == 2
    assert cp.fit(X, X) is cp and cp.len_calibr == 0
    callback = SizedConformal(IDPredictor(), fit_function=lambda m, X, **kw: m)
    assert callback.fit(X) is callback
    with pytest.raises(NotImplementedError):
        SizedConformal(lambda X: X).fit(X)


@pytest.mark.parametrize("external_context", [False, True])
def test_grouped_prediction_preserves_order_and_handles_unknown(external_context):
    cp = GroupedSized(IDPredictor(), group_function=lambda X_calib, **kw: X_calib)
    X = tensor([0, 1, 0], "float32")
    cp.calibrate(X, X)
    assert cp.len_calibr == 3
    test = tensor([1, 0, 2], "float32")
    context = (
        CalibrationContext(X_calib=X, y_calib=X, y_pred=X)
        if external_context
        else cp.calibration_context
    )
    with pytest.warns(CalibrationWarning, match="not observed"):
        result = cp.conformalize(test, 0.5, context, X=test)
    np.testing.assert_array_equal(to_numpy(result.prediction_set), [2, 2, 1])
    for data in [None, tensor([], "float32")]:
        with pytest.raises(ValueError):
            cp.conformalize(test, 0.5, context, X=data)
    with pytest.raises(ValueError, match="not observed"):
        GroupConditionalMixin.conformalize_unknown_group(cp, test, 0.5)
    cp.reset_calibration()
    assert cp.len_calibr == 0


def test_group_calibration_accepts_explicit_unobserved_group():
    cp = GroupedSized(
        IDPredictor(), group_function=lambda X_calib, **kw: X_calib, groups=[9]
    )
    X = tensor([0, 1, 0], "float32")
    cp.calibrate(X, X)
    assert cp.len_calibr == 3 and cp.group_calibration_contexts[9].size == 0


def make_crc(**kwargs):
    return CRC(
        IDPredictor(),
        postprocessor=lambda prediction, value: prediction * 0 + 1 - value,
        loss_function=lambda prediction, target: prediction,
        loss_function_upper_bound=1,
        **kwargs,
    )


def test_crc_finite_sample_correction_and_risk_extremes(monkeypatch):
    context = CalibrationContext(
        y_pred=tensor([0] * 9, "float32"), y_calib=tensor([0] * 9, "float32")
    )
    cp = make_crc()
    result = cp.conformalize(tensor([0], "float32"), tensor(0.55, "float32"), context)
    np.testing.assert_allclose(to_numpy(result.prediction_set), [0.5], atol=2e-6)
    cp.calibration_context = context
    assert cp.len_calibr == 9
    assert make_crc(lambda_bounds=(0.9, 1))._get_lambda_from_alpha(0.5, context) == 0.9
    with pytest.raises(ValueError, match="smaller"):
        cp._get_lambda_from_alpha(1, context)
    with pytest.raises(ValueError, match="not satisfied"):
        cp._get_lambda_from_alpha(0.05, context)
    monkeypatch.setattr(config, "_allow_unguaranteed_predictions", True)
    with pytest.warns(CalibrationWarning):
        assert cp._get_lambda_from_alpha(0.05, context) == 1
    for bad in [np.nan, 2]:
        with pytest.raises(ValueError, match="invalid parameter"):
            make_crc(optimizer=lambda *args: bad)._get_lambda_from_alpha(0.5, context)
    with pytest.warns(CalibrationWarning, match="No feasible"):
        assert (
            make_crc(optimizer=lambda *args: 0)._get_lambda_from_alpha(0.5, context)
            == 1
        )
    with pytest.raises(ValueError, match="upper_bound"):
        CRC(IDPredictor(), postprocessor=lambda X, q: X, loss_function=lambda X, y: X)


def test_lookup_predictor_and_adapter_guards():
    predictor = LookupTablePredictor()
    with pytest.raises(RuntimeError, match="fitted"):
        predictor(tensor([[1]], "float32"))
    predictor.fit(tensor([[1], [2]], "float32"), tensor([10, 20], "float32"))
    np.testing.assert_array_equal(
        to_numpy(predictor(tensor([[2], [1]], "float32"))), [20, 10]
    )
    with pytest.raises(ValueError, match="not found"):
        predictor(tensor([[3]], "float32"))
    predictor.fit(tensor([[1], [1]], "float32"), tensor([10, 20], "float32"))
    with pytest.raises(ValueError, match="multiple"):
        predictor(tensor([[1]], "float32"))
    with pytest.raises(TypeError):
        make_predictor(object())
    with pytest.raises(RuntimeError, match="fit method"):
        MeanVarPredictor(lambda X: X, IDPredictor()).fit(tensor([1]), tensor([1]))
    with pytest.raises(RuntimeError, match="fit method"):
        stack_predictors(lambda X: X).fit(tensor([1]), tensor([1]))


def test_sklearn_wrapper_and_deprecated_alias():
    from sklearn.linear_model import LinearRegression
    from deel.puncc.regression import SplitCP

    X, y = tensor([[0], [1], [2]], "float32"), tensor([1, 3, 5], "float32")
    wrapper = SklearnWrapper(LinearRegression()).fit(X, y)
    np.testing.assert_allclose(to_numpy(wrapper(X)), [1, 3, 5], atol=1e-5)
    cloned = wrapper.clone()
    assert not hasattr(cloned.model, "coef_")
    cloned.fit(X, y)
    np.testing.assert_allclose(to_numpy(cloned.predict(X)), [1, 3, 5], atol=1e-5)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        SplitCP(IDPredictor())
