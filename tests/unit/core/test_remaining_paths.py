"""Boundary cases and alternate prediction paths for conformal components."""

import numpy as np
import pytest

from deel.puncc import ops
from deel.puncc.classification import ClassConditionalLAC
from deel.puncc.core.calibration import CalibrationContext
from deel.puncc.core.conformal import ConformalPrediction, GroupConditionalMixin
from deel.puncc.core.cross_conformal import CVPlusRegressor
from deel.puncc.core.predictors import IDPredictor
from deel.puncc.core.split import LocallyScaledMixin, WeightedQuantileMixin
from deel.puncc.core.splitters import KFoldSplitter, RandomSplitter, tensor_indexing
from deel.puncc.exceptions import NotCalibratedError
from deel.puncc.od.utils import IndexableUserList
from deel.puncc.regression.sequential import EnbPIRegressor
from deel.puncc.regression.split import (
    LeverageWeightedCP,
    LocallyAdaptiveCP,
    SplitConformalRegression,
)
from tests._utils import tensor, to_numpy


class ScaledCP(LocallyScaledMixin, SplitConformalRegression):
    pass


class WeightedCP(WeightedQuantileMixin, SplitConformalRegression):
    pass


def test_integer_scores_are_extended_with_infinity():
    np.testing.assert_array_equal(
        to_numpy(
            SplitConformalRegression.extend_scores_with_inf(tensor([1, 2], "int32"))
        ),
        [1, 2, np.inf],
    )


def test_weighted_quantile_requires_test_inputs():
    cp = WeightedCP(IDPredictor(), weight_function=lambda X: ops.ones((len(X),)))
    with pytest.raises(ValueError, match="X is required"):
        cp._get_quantile(0.5, CalibrationContext(nc_scores=tensor([1.0])))


@pytest.mark.parametrize(
    "scale,match",
    [
        ([[1, 2]], "shape"),
        ([0, 1], "strictly positive"),
        ([-1, 1], "strictly positive"),
    ],
)
def test_local_scale_validation(scale, match):
    cp = ScaledCP(IDPredictor(), scale_function=lambda X: tensor(scale, "float32"))
    with pytest.raises(ValueError, match=match):
        cp._scale(tensor([1, 2]))


def test_local_scale_column_vector_and_multioutput_intervals():
    cp = ScaledCP(lambda X: ops.zeros((len(X), 2)), scale_function=lambda X: X)
    cp.calibrate(tensor([[2], [4]], "float32"), tensor([[2, 4], [4, 8]], "float32"))
    np.testing.assert_allclose(
        to_numpy(cp.calibration_context.nc_scores), [[1, 2], [1, 2]]
    )
    result = cp.predict(tensor([[3], [6]], "float32"), 0.5)
    np.testing.assert_allclose(
        to_numpy(result.prediction_set), [[[-3, 3], [-6, 6]], [[-6, 6], [-12, 12]]]
    )
    with pytest.raises(RuntimeError, match="not been calibrated"):
        cp.conformalize(tensor([1.0]), 0.5, CalibrationContext())
    with pytest.raises(ValueError, match="X is required"):
        cp.conformalize(tensor([1.0]), 0.5, cp.calibration_context)


def test_adaptive_dispersion_training_callback_and_missing_fit():
    observed = []

    def fit_dispersion(model, X, residuals):
        observed.append(to_numpy(residuals))
        return model

    cp = LocallyAdaptiveCP(
        IDPredictor(),
        dispersion_estimator=lambda X: ops.ones_like(X),
        dispersion_estimator_fit_function=fit_dispersion,
    )
    X, y = tensor([1, 2], "float32"), tensor([3, 5], "float32")
    assert cp.fit(X, y) is cp
    np.testing.assert_array_equal(observed[0], [2, 3])
    with pytest.raises(NotImplementedError, match="dispersion estimator"):
        LocallyAdaptiveCP(IDPredictor(), dispersion_estimator=lambda X: X).fit(X, y)


@pytest.mark.parametrize(
    "X,match",
    [([[1, 2], [3, 4]], "more training samples"), ([[1], [1], [1]], "non-constant")],
)
def test_leverage_rejects_degenerate_design(X, match):
    with pytest.raises(ValueError, match=match):
        LeverageWeightedCP(IDPredictor()).fit_leverage(tensor(X, "float32"))


def test_context_indexes_indexable_user_list():
    context = CalibrationContext(X_calib=IndexableUserList(["a", "b", "c"]))
    assert context[[2, 0]].X_calib == ["c", "a"]


def test_splitters_validate_lengths_and_preserve_unshuffled_order():
    with pytest.raises(ValueError, match="At least one dataset"):
        RandomSplitter(0.5).split()
    with pytest.raises(ValueError, match="at least 2"):
        RandomSplitter(0.5).split(X=[1])
    with pytest.raises(ValueError, match="K must be <="):
        KFoldSplitter(3).split(X=[1, 2])
    splits = KFoldSplitter(2, shuffle=False).split(X=[0, 1, 2, 3, 4])
    assert splits == [(([3, 4],), ([0, 1, 2],)), (([0, 1, 2],), ([3, 4],))]
    np.testing.assert_array_equal(
        tensor_indexing(np.array([5, 6, 7]), tensor([2, 0], "int32")), [7, 5]
    )


def test_class_conditional_vector_alpha_and_external_context():
    cp = ClassConditionalLAC(IDPredictor())
    probabilities = tensor([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.3, 0.7]], "float32")
    labels = tensor([0, 0, 1, 1], "int32")
    cp.calibrate(probabilities, labels)
    context = CalibrationContext(
        X_calib=probabilities,
        y_calib=labels,
        y_pred=probabilities,
        nc_scores=cp.calibration_context.nc_scores,
    )
    result = cp.conformalize(
        tensor([[0.65, 0.35]], "float32"), tensor([0.5, 0.2], "float32"), context
    )
    np.testing.assert_array_equal(to_numpy(result.prediction_set[0]), [0, 1])
    assert cp.len_calibr == 4
    cp.reset_calibration()
    assert cp.len_calibr == 0


class WeightedClassCP(WeightedQuantileMixin, ClassConditionalLAC):
    pass


def test_weighted_class_conditional_missing_class_broadcasts_quantiles():
    cp = WeightedClassCP(IDPredictor(), weight_function=lambda X: ops.ones((len(X),)))
    probabilities = tensor([[0.8, 0.2], [0.7, 0.3], [0.6, 0.4]], "float32")
    cp.calibrate(probabilities, tensor([0, 0, 0], "int32"))
    result = cp.predict(
        tensor([[0.7, 0.3], [0.9, 0.1]], "float32"), tensor(0.5, "float32")
    )
    for labels in result.prediction_set:
        np.testing.assert_array_equal(to_numpy(labels), [0, 1])


class ListCP(SplitConformalRegression):
    def conformalize(self, prediction, alpha, calibration_context, *, X=None):
        return ConformalPrediction(
            prediction,
            [[int(v), calibration_context.size] for v in to_numpy(prediction)],
        )


class GroupedListCP(GroupConditionalMixin, ListCP):
    pass


def test_grouped_list_sets_restore_original_sample_order_and_skip_empty_groups():
    cp = GroupedListCP(IDPredictor(), group_function=lambda X_calib, **kw: X_calib)
    X = tensor([0, 1, 0], "float32")
    cp.calibrate(X, X)
    cp.group_splitter.groups = [9, 0, 1]
    result = cp.predict(tensor([1, 0, 0], "float32"), 0.5)
    assert result.prediction_set == [[1, 1], [0, 2], [0, 2]]


class SlottedCP(SplitConformalRegression):
    __slots__ = "extra"


def test_persistence_with_single_string_slot_and_unset_slot(tmp_path):
    cp = SlottedCP(IDPredictor())
    assert "extra" not in cp.__getstate__()
    cp.extra = "metadata"
    path = tmp_path / "slots.pkl"
    cp.save(path)
    restored = SlottedCP.load(path, IDPredictor())
    assert restored.extra == "metadata"
    assert "model" not in cp.__getstate__()


def test_cvplus_guards_and_integer_candidate_intervals():
    cp = CVPlusRegressor(IDPredictor(), K=2)
    with pytest.raises(RuntimeError, match="fitted"):
        cp.predict(tensor([1]), 0.5)
    with pytest.raises(
        RuntimeError,
        match="internally|internally|separate calibration|calibration step",
    ):
        cp.calibrate(tensor([1]), tensor([1]))
    from types import SimpleNamespace

    cp._conformal_predictors = [
        SimpleNamespace(
            model=lambda X: tensor([10, 20], "int32"),
            calibration_context=CalibrationContext(nc_scores=tensor([1, 3], "int32")),
            len_calibr=2,
        )
    ]
    with pytest.raises(ValueError, match="scalar alpha"):
        cp.predict(tensor([1, 2]), tensor([0.2, 0.3], "float32"))
    result = cp.predict(tensor([1, 2]), 0.5, alpha_correction=lambda a: a / 2)
    np.testing.assert_array_equal(to_numpy(result.prediction), [10, 20])
    np.testing.assert_array_equal(
        to_numpy(result.prediction_set), [[-np.inf, np.inf], [-np.inf, np.inf]]
    )


@pytest.mark.parametrize("grid", [True, 1, 2.5])
def test_enbpi_rejects_invalid_grid_size(grid):
    with pytest.raises(ValueError, match="integer >= 2"):
        EnbPIRegressor(IDPredictor(), beta_grid_size=grid)


def test_enbpi_feedback_guards_and_alpha_correction():
    cp = EnbPIRegressor(IDPredictor(), beta_grid_size=3)
    with pytest.raises(NotCalibratedError):
        cp.update([1], prediction=[1])
    with pytest.raises(NotCalibratedError, match="no EnbPI residuals"):
        cp._get_offsets(0.5, CalibrationContext())
    cp.window_size_ = 3
    cp.calibration_context = cp.compute_calibration_state(
        CalibrationContext(
            y_calib=tensor([1, 2, 3], "float32"), y_pred=tensor([0, 0, 0], "float32")
        )
    )
    assert cp.len_calibr == 3
    with pytest.raises(ValueError, match="same length"):
        cp.update([1, 2], prediction=[1])
    cp.model = IDPredictor()
    result = cp.predict(tensor([10], "float32"), 0.5, alpha_correction=lambda a: 0.5)
    np.testing.assert_array_equal(to_numpy(result.prediction_set), [[11, 12]])


def test_functional_splitter_preserves_tuple_datasets_and_group_order():
    from deel.puncc.core.splitters import FunctionalSplitter

    splitter = FunctionalSplitter(lambda X, y: tensor(y, "int32"))
    assert splitter.split(X=("a", "b", "c"), y=[1, 0, 1]) == [
        ((("a", "c"), [1, 1]), (("b",), [0]))
    ]
