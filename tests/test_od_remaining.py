"""OD calibration and prediction paths with deterministic two-box images."""

from dataclasses import replace

import numpy as np
import pytest

from deel.puncc import ops
from deel.puncc.classification import LAC
from deel.puncc.core.calibration import CalibrationContext
from deel.puncc.od import base, losses, matching, models
from deel.puncc.od.split import SplitBoxWise
from deel.puncc.od.utils import IndexableUserList
from tests._utils import tensor, to_numpy
from tests.test_od_contracts import prediction, target


class Detector:
    def __init__(self):
        self.fit_args = None

    def __call__(self, X):
        return base.ODPredictionSequence([prediction() for _ in X])

    def fit(self, X, y, **kwargs):
        self.fit_args = X, y, kwargs
        return self


class BoxLabels(models.ODClassificationMixin, models.BoxWiseODCP, LAC):
    pass


class BoxLocations(models.ODLocalizationMixin, models.BoxWiseODCP, SplitBoxWise):
    pass


def context(assignments=False):
    result = CalibrationContext(
        X_calib=["image"],
        y_pred=base.ODPredictionSequence([prediction()]),
        y_calib=base.ODTargetSequence([target()]),
    )
    if assignments:
        result.update(
            assignments=IndexableUserList(
                [matching.AssignmentResult([(0, 0), (1, 1)], 2, 2)]
            )
        )
    return result


def test_od_prediction_defaults_concatenation_and_iteration():
    p = prediction(sets=False)
    np.testing.assert_array_equal(to_numpy(p[0].prediction_set), [0])
    assert [int(to_numpy(s)[0]) for s in p.prediction_sets] == [0, 1]
    assert len(p + p) == 4
    assert len(list(p)) == 2
    np.testing.assert_array_equal(
        to_numpy(p[tensor([1, 0], "int32")].predicted_classes), [1, 0]
    )
    mismatch = replace(p, class_scores=ops.ones((2, 3)))
    with pytest.raises(ValueError, match="different number of classes"):
        _ = p + mismatch
    assert IndexableUserList(["a", "b", "c"])[tensor([True, False, True], "bool")] == [
        "a",
        "c",
    ]
    with pytest.raises(TypeError, match="Index must"):
        IndexableUserList([1, 2])[tensor(0.5, "float32")]


def test_boxwise_od_fit_projection_and_prediction_sets():
    detector = Detector()
    cp = BoxLabels(detector)
    assert cp.fit(["image"], [target()], epochs=2) is cp
    assert detector.fit_args is not None
    assert detector.fit_args[2] == {"epochs": 2}
    cp.calibrate(["image"] * 8, [target()] * 8)
    result = cp.predict(["test"], 0.5)
    assert len(result.prediction_set) == 1
    sets = result.prediction_set[0].class_sets
    assert sets is not None
    assert [to_numpy(s).tolist() for s in sets] == [[0], [1]]
    without_X = cp.conformalize(detector(["test"]), 0.5, cp.calibration_context)
    assert len(without_X.prediction_set[0]) == 2
    custom_assignment = matching.AssignmentStrategy()
    assert (
        BoxLabels(detector, assignment_method=custom_assignment).assignment_method
        is custom_assignment
    )
    with pytest.raises(ValueError, match="targets"):
        cp.calibrate(["image"])


def test_boxwise_od_calibration_rejects_missing_or_unmatched_assignments():
    cp = BoxLabels(Detector())
    with pytest.raises(ValueError, match="contain assignments"):
        cp.boxwise_calibration_context(context())
    empty = CalibrationContext(
        X_calib=["image"],
        y_pred=base.ODPredictionSequence([prediction(True)]),
        y_calib=base.ODTargetSequence([target()]),
        assignments=[matching.AssignmentResult([], 2, 0)],
    )
    with pytest.raises(ValueError, match="at least one matched"):
        cp.boxwise_calibration_context(empty)


@pytest.mark.parametrize("mode", ["additive", "multiplicative"])
def test_localization_returns_outer_coordinates_per_image(mode):
    # Distinct signed offsets make it possible to detect a wrong bound or edge.
    expected = tensor([[-1, 0.5, 3, 4], [3, 4.5, 7, 8]], "float32")
    annotations = [replace(target(), coordinates=expected)] * 8
    cp = BoxLocations(Detector(), box_extension_mode=mode)
    cp.calibrate(["image"] * 8, annotations)
    raw, localized = cp.predict(["first", "second"], 0.5)
    assert isinstance(localized, base.ODPredictionSequence)
    assert len(localized) == 2
    for original, result in zip(raw, localized, strict=True):
        np.testing.assert_allclose(to_numpy(result.coordinates), to_numpy(expected))
        np.testing.assert_array_equal(
            to_numpy(original.coordinates), to_numpy(prediction().coordinates)
        )
        assert result.class_scores is original.class_scores
        assert result.confidences is original.confidences
        assert result.class_sets is original.class_sets


def test_localization_preserves_empty_images_and_box_order():
    cp = BoxLocations(Detector()).calibrate(["image"] * 8, [target()] * 8)
    batch = base.ODPredictionSequence(
        [prediction()[:1], prediction(True), prediction()[[1, 0]]]
    )
    localized = cp.conformalize(batch, 0.5, cp.calibration_context).prediction_set
    assert [len(p) for p in localized] == [1, 0, 2]
    for original, result in zip(batch, localized, strict=True):
        np.testing.assert_array_equal(
            to_numpy(result.coordinates), to_numpy(original.coordinates)
        )


@pytest.mark.parametrize("with_labels", [False, True])
def test_triple_merges_boxwise_localization_and_optional_class_sets(with_labels):
    def detector(X):
        return base.ODPredictionSequence([prediction(sets=False) for _ in X])

    triple = models.TripleConformalPredictor(
        detector,
        localization_cp=BoxLocations(detector),
        classification_cp=BoxLabels(detector) if with_labels else None,
    )
    expanded = target().extend(0.5)
    triple.calibrate(["image"] * 8, [expanded] * 8)
    raw, merged = triple.predict(
        ["test"], alpha_loc=0.5, alpha_class=0.5 if with_labels else None
    )
    assert isinstance(merged, base.ODPredictionSequence)
    assert len(merged) == 1
    np.testing.assert_allclose(
        to_numpy(merged[0].coordinates), to_numpy(expanded.coordinates)
    )
    assert raw[0].class_sets is None
    sets = merged[0].class_sets
    if with_labels:
        assert sets is not None
        assert [to_numpy(s).tolist() for s in sets] == [[0], [1]]
    else:
        assert sets is None


def test_crc_handles_empty_losses_and_empty_box_population():
    cp = models.ODClassificationCRC(
        Detector(), loss_function=losses.ClassificationCoverageLoss(boxwise=True)
    )
    empty = CalibrationContext(
        y_pred=base.ODPredictionSequence([prediction(True)]),
        y_calib=base.ODTargetSequence([target(True)]),
    )
    assert cp.get_calibration_set_size(empty) == 0
    empty.update(assignments=[matching.AssignmentResult([], 0, 0)])
    with pytest.raises(ValueError, match="No losses"):
        cp._r_hat(0.5, empty)


@pytest.mark.parametrize("with_assignment", [False, True])
def test_confidence_crc_filters_predictions_and_assignments_consistently(
    with_assignment,
):
    cp = models.ODConfidenceCRC(
        Detector(),
        loss_function=losses.DetectionRecallLoss(),
        assignment_method=matching.AssignmentStrategy(),
    )
    ctx = context(with_assignment)
    if with_assignment:
        assert cp._r_hat(0.5, ctx) == pytest.approx(0.5)
        assignments = ctx["assignments"]
        assert isinstance(assignments, IndexableUserList)
        assert assignments[0].pairs == [(0, 0), (1, 1)]
    else:
        cp.loss_function = losses.BoxCountRecallLoss()
        assert cp._r_hat(0.5, ctx) == pytest.approx(0.5)


def test_joint_loss_requires_class_sets_and_unmatched_targets_can_be_omitted():
    p, t = prediction(sets=False), target()
    a = matching.AssignmentResult([(0, 0)], 2, 2)
    with pytest.raises(ValueError, match="class_sets"):
        losses.JointCoverageLoss().compute_boxwise(p, t, a)
    np.testing.assert_array_equal(
        to_numpy(losses.BoxCoverageLoss(penalize_unmatched_boxes=False)([p], [t], [a])),
        [0],
    )


@pytest.mark.parametrize(
    "components", [(True, False, False), (False, True, False), (False, False, True)]
)
def test_triple_crc_single_component_uses_entire_calibration_set(components):
    confidence, localization, classification = components
    cp = models.TripleCRC(
        Detector(),
        confidence_loss=losses.BoxCountRecallLoss() if confidence else None,
        localization_loss=losses.BoxCoverageLoss() if localization else None,
        classification_loss=(
            losses.ClassificationCoverageLoss() if classification else None
        ),
        assignment_method=matching.AssignmentStrategy(),
    )
    with pytest.raises(RuntimeError, match="calibrated"):
        cp.predict(["test"])
    cp.calibrate(["image"] * 8, [target()] * 8)
    with pytest.raises(ValueError, match="Alpha value is required"):
        cp.predict(["test"])
    kwargs = {
        (
            "alpha_conf"
            if confidence
            else "alpha_loc" if localization else "alpha_class"
        ): 0.5
    }
    result = cp.predict(["test"], **kwargs)
    assert len(result.prediction_set) == 1
    active_context = (
        cp._confidence_context
        if confidence
        else cp._localization_context if localization else cp._classification_context
    )
    assert active_context.size == 8
    if classification:
        sets = result.prediction_set[0].class_sets
        assert sets is not None
        assert [to_numpy(s).tolist() for s in sets] == [[0], [1]]


def test_joint_loss_penalizes_all_unmatched_ground_truths():
    a = matching.AssignmentResult([], 2, 2)
    np.testing.assert_array_equal(
        to_numpy(
            losses.JointCoverageLoss(boxwise=True)([prediction()], [target()], [a])
        ),
        [1, 1],
    )


def test_existing_assignments_are_kept_and_assignment_is_optional():
    cp = BoxLabels(Detector())
    ctx = context(True)
    original = ctx["assignments"]
    assert cp.add_assignments_to_context(ctx) is ctx
    assert ctx["assignments"] is original
    crc = models.ODClassificationCRC(
        Detector(), loss_function=losses.ClassificationCoverageLoss()
    )
    ctx = context()
    assert crc.add_assignments_to_context(ctx) is ctx
    assert "assignments" not in ctx


@pytest.mark.parametrize("index_kind", ["list", "tuple", "int32", "int64"])
@pytest.mark.parametrize("with_sets", [False, True])
def test_empty_od_selection_preserves_box_dimensions(index_kind, with_sets):
    indices = (
        []
        if index_kind == "list"
        else () if index_kind == "tuple" else tensor([], index_kind)
    )
    original = prediction(sets=with_sets)
    selected = original[indices]
    assert len(selected) == 0
    assert tuple(selected.coordinates.shape) == (0, 4)
    assert tuple(selected.class_scores.shape) == (0, 2)
    assert tuple(selected.confidences.shape) == (0,)
    if with_sets:
        assert isinstance(selected.class_sets, base.PredictionSetSequence)
        assert selected.class_sets == []
    else:
        assert selected.class_sets is None
    assert len(original) == 2
