"""Detection geometry, losses, assignment, and wrapper unit contracts."""

import numpy as np
import pytest

from deel.puncc import ops
from deel.puncc.core.calibration import CalibrationContext
from deel.puncc.core.predictors import IDPredictor
from deel.puncc.od import base, losses, metrics, matching, models
from deel.puncc.od.split import SplitBoxWise
from deel.puncc.warnings import CalibrationWarning
from tests._utils import tensor, to_numpy


def prediction(empty=False, sets=True):
    n = 0 if empty else 2
    labels = [tensor([i], "int32") for i in range(n)]
    return base.ODPrediction(
        tensor(np.array([[0, 0, 2, 2], [4, 4, 6, 6]], dtype=np.float32)[:n]),
        tensor(np.array([[0.75, 0.25], [0.25, 0.75]], dtype=np.float32)[:n]),
        tensor(np.array([0.75, 0.25], dtype=np.float32)[:n]),
        base.PredictionSetSequence(labels) if sets else None,
    )


def target(empty=False):
    p = prediction(empty)
    return base.ODTarget(p.coordinates, tensor([] if empty else [0, 1], "int32"))


def test_box_properties_mutations_and_empty_intersection():
    box = base.Box(tensor([1, 2, 3, 6], "float32"))
    assert len(box) == 4 and len(list(box)) == 4
    assert float(to_numpy(box[0])) == 1
    assert "Box" in repr(box) and "Box" in str(box)
    for attr, expected in [
        ("width", 2),
        ("height", 4),
        ("area", 8),
        ("center", [2, 4]),
        ("xywh", [1, 2, 2, 4]),
        ("x1", 1),
        ("y1", 2),
        ("x2", 3),
        ("y2", 6),
    ]:
        np.testing.assert_array_equal(to_numpy(getattr(box, attr)), expected)
    assert not box.is_empty and box.equals(base.Box(tensor([1, 2, 3, 6], "float32")))
    box.xywh = tensor([0, 0, 2, 3], "float32")
    np.testing.assert_array_equal(to_numpy(box.xyxy), [0, 0, 2, 3])
    box.xyxy = tensor([0, 0, 1, 1], "float32")
    assert box.extend(0.5, inplace=True) is box
    assert box.intersection(base.Box(tensor([10, 10, 12, 12], "float32"))).is_empty
    with pytest.raises(ValueError, match="preserve"):
        box.xyxy = tensor([[0, 0, 1, 1]], "float32")
    with pytest.raises(ValueError, match="shape"):
        base.Box(tensor([0, 1], "float32"))


def test_prediction_filter_concat_and_sequences():
    p = prediction()
    assert int(to_numpy(p.num_classes)) == 2
    assert len(tuple(p[0])) == 3
    assert int(to_numpy(p[0].predicted_class)) == 0
    np.testing.assert_array_equal(to_numpy(p[0].prediction_set), [0])
    assert len(p.filter_by_confidence(0.5)) == 1 and len(p) == 2
    assert p.filter_by_confidence(0.5, inplace=True) is p and len(p) == 1
    combined = sum([p, p], start=0)
    assert isinstance(combined, base.ODPrediction)
    assert len(combined) == 2
    assert len(p.__radd__(p)) == 2
    with pytest.raises(ValueError, match="only one"):
        _ = p + prediction(sets=False)
    seq = base.ODPredictionSequence([prediction(), prediction(empty=True)])
    assert len(seq.boxwise()) == 2
    assert len(seq.confidences) == len(seq.class_scores) == 2
    assert seq.filter_by_confidence(0.5, inplace=True) is seq
    assert len(seq[0]) == 1
    assert base.make_od_target_sequence(base.ODTargetSequence([target()]))[
        0
    ].labels.shape == (2,)
    assert base.ODTargetSequence([target(), target()]).boxwise().coordinates.shape == (
        4,
        4,
    )
    for seq in [base.ODPredictionSequence([]), base.ODTargetSequence([])]:
        with pytest.raises(ValueError, match="empty"):
            seq.boxwise()
    with pytest.raises(ValueError, match="only some"):
        base.ODPredictionSequence([prediction(), prediction(sets=False)]).boxwise()


@pytest.mark.parametrize(
    "bad,exception",
    [(3, TypeError), ({"boxes": tensor([[0, 0, 1, 1]])}, ValueError)],
)
def test_target_conversion_rejects_bad_inputs(bad, exception):
    with pytest.raises(exception):
        base.make_od_target(bad)


def test_prediction_shape_contracts():
    p = prediction()
    for coordinates, scores, confidences, sets in [
        (tensor([1, 2]), p.class_scores, p.confidences, None),
        (p.coordinates, tensor([1, 2]), p.confidences, None),
        (p.coordinates, p.class_scores, tensor([[1], [1]]), None),
        (p.coordinates, p.class_scores, p.confidences, []),
    ]:
        with pytest.raises(ValueError):
            base.ODPrediction(coordinates, scores, confidences, sets)
    with pytest.raises(ValueError, match="1D"):
        base.BoxPrediction(p.coordinates[0], tensor([[1, 2]]), p.confidences[0])
    with pytest.raises(ValueError, match="n_boxes"):
        base.ODTarget(p.coordinates, tensor([0]))


@pytest.mark.parametrize("single", [target(), {"boxes": [], "labels": []}])
def test_target_sequence_rejects_a_single_annotation(single):
    with pytest.raises(TypeError, match="sequence"):
        base.make_od_target_sequence(single)


@pytest.mark.parametrize("direction", list(matching.MatchingDirection))
def test_assignment_relations_and_filtering(direction):
    a = matching.AssignmentResult([(0, 1), (1, 0)], 2, 2, direction)
    assert a.is_bijective and a.is_total and a.is_injective and a.is_surjective
    assert a.unassigned_pred_indices == a.unassigned_true_indices == []
    assert a.filter_predictions([1]).pairs == [(0, 0)]
    assert a.filter_predictions([1], inplace=True) is a
    assert not a.is_bijective
    with pytest.raises(ValueError, match="unique"):
        a.filter_predictions([0, 0])
    with pytest.raises(IndexError):
        a.filter_predictions([2])
    assert matching.check_assignment(a, direction=direction) is a


@pytest.mark.parametrize(
    "args,exception",
    [
        (([], -1, 0), ValueError),
        (([], 0, -1), ValueError),
        (([(1, 0)], 1, 1), IndexError),
        (([(0, 1)], 1, 1), IndexError),
        (([(0, 0), (0, 1)], 1, 2), ValueError),
    ],
)
def test_assignment_rejects_invalid_indices(args, exception):
    with pytest.raises(exception):
        matching.AssignmentResult(*args)


def test_assignment_guards_distances_and_matchers():
    with pytest.raises(ValueError, match="requires"):
        matching.check_assignment(None)
    with pytest.raises(ValueError, match="requires"):
        matching.check_assignment(
            matching.AssignmentResult([], 0, 0),
            direction=matching.MatchingDirection.PRED_TO_TRUE,
        )
    p, t = prediction(), target()
    np.testing.assert_allclose(
        to_numpy(matching.LACDistance().cost_matrix(p, t)),
        [[0.25, 0.75], [0.75, 0.25]],
    )
    np.testing.assert_allclose(
        to_numpy(matching.MixedDistance(class_weight=0.5).cost_matrix(p, t)),
        [[0.125, 0.875], [0.875, 0.125]],
    )
    for matcher in [
        matching.ArgminMatcher(),
        matching.HungarianMatcher(),
        matching.RandomMatcher(seed=0),
        matching.RandomMatcher(injective=True, seed=0),
    ]:
        assert matcher.match(tensor(np.empty((0, 2)), "float32")) == []
        assert (
            matcher.match(tensor([[1, 2]], "float32"), tensor([[False, False]], "bool"))
            == []
        )
        assert matcher.match(
            tensor([[2, 1], [1, 2]], "float32"),
            tensor([[False, True], [True, False]], "bool"),
        ) == [(0, 1), (1, 0)]
    result = matching.AssignmentStrategy(
        direction=matching.MatchingDirection.PRED_TO_TRUE,
        iou_threshold=0.5,
        class_matching=True,
    ).assign(p, t)
    assert result.pairs == [(0, 0), (1, 1)]


LOSS_FACTORIES = [
    losses.BoxCoverageLoss,
    losses.PixelCoverageLoss,
    losses.ClassificationCoverageLoss,
    losses.JointCoverageLoss,
    losses.BoxOverextensionLoss,
    losses.IoUThresholdLoss,
    losses.DetectionRecallLoss,
    losses.ThresholdedRecallLoss,
    losses.ThresholdedDistanceConfidenceLoss,
    losses.BoxCountThresholdLoss,
    losses.BoxCountRecallLoss,
    losses.BoxCountTwoSidedLoss,
]


@pytest.mark.parametrize("factory", LOSS_FACTORIES)
def test_detection_losses_perfect_match_and_empty(factory):
    loss = factory()
    p, t = prediction(), target()
    a = matching.AssignmentResult([(0, 0), (1, 1)], 2, 2)
    np.testing.assert_allclose(to_numpy(loss([p], [t], [a])), [0])
    empty = matching.AssignmentResult([], 0, 0)
    np.testing.assert_allclose(
        to_numpy(loss([prediction(True)], [target(True)], [empty])), [0]
    )
    assert loss([], []).shape == (0,)


def test_loss_pair_aggregation_and_unmatched_boxes():
    assignment = matching.AssignmentResult(
        [(0, 0), (0, 1)], 2, 2, matching.MatchingDirection.PRED_TO_TRUE
    )
    loss = losses.BoxCoverageLoss()
    np.testing.assert_allclose(
        to_numpy(
            ops.stack(
                loss._aggregate_pair_losses(assignment, [tensor(0.75), tensor(0.25)])
            )
        ),
        [0.25, 1],
    )
    with pytest.raises(ValueError, match="one loss"):
        loss._aggregate_pair_losses(assignment, [])
    with pytest.raises(NotImplementedError):
        losses.ODLoss().compute_boxwise(prediction(), target())
    for factory in [
        losses.ClassificationCoverageLoss,
        losses.JointCoverageLoss,
    ]:
        with pytest.raises(ValueError, match="class_sets"):
            factory().compute_boxwise(
                prediction(sets=False),
                target(),
                matching.AssignmentResult([(0, 0)], 2, 2),
            )
    loss = losses.DetectionRecallLoss(boxwise=True)
    np.testing.assert_array_equal(
        to_numpy(
            loss(
                [prediction(True)],
                [target()],
                [matching.AssignmentResult([], 2, 0)],
            )
        ),
        [1, 1],
    )
    distance_loss = losses.ThresholdedDistanceConfidenceLoss(boxwise=True)
    np.testing.assert_array_equal(
        to_numpy(distance_loss([prediction(True)], [target()])), [1, 1]
    )


@pytest.mark.parametrize(
    "metric",
    [
        metrics.detection_recall,
        metrics.detection_precision,
        metrics.mean_iou,
        metrics.box_coverage,
        metrics.pixel_coverage,
        metrics.classification_coverage,
        metrics.joint_coverage,
    ],
)
def test_detection_metrics_empty_and_perfect(metric):
    assert np.isnan(
        to_numpy(
            metric(
                prediction(True),
                target(True),
                matching.AssignmentResult([], 0, 0),
            )
        )
    )
    np.testing.assert_allclose(
        to_numpy(
            metric(
                prediction(),
                target(),
                matching.AssignmentResult([(0, 0), (1, 1)], 2, 2),
            )
        ),
        1,
    )


def test_detection_metrics_sizes():
    assert np.isnan(to_numpy(metrics.mean_prediction_set_size(prediction(True))))
    assert np.isnan(to_numpy(metrics.mean_box_area(prediction(True))))
    assert float(to_numpy(metrics.mean_prediction_set_size(prediction()))) == 1
    assert float(to_numpy(metrics.mean_box_area(prediction()))) == 4


@pytest.mark.parametrize(
    "mode,expected",
    [("additive", [-1, -1, 1, 1]), ("multiplicative", [-0.5, -0.5, 0.5, 0.5])],
)
def test_split_boxwise_configuration_and_scores(mode, expected):
    cp = SplitBoxWise(IDPredictor(), box_extension_mode=mode)
    predicted = tensor([[0, 0, 2, 2]], "float32")
    actual = tensor([[1, 1, 3, 3]], "float32")
    np.testing.assert_allclose(
        to_numpy(cp.nc_score_function(predicted, actual)), [expected]
    )
    X = tensor([[0, 0, 2, 2]] * 40, "float32")
    cp.calibrate(X, X)
    assert cp.predict(predicted, 0.2).prediction_set.shape == (1, 4, 2)


def test_od_adapter_and_crc_context_units():
    p = prediction()
    sequence = base.ODPredictionSequence([p])
    adapter = models.PunccODPredictor(lambda X: sequence)
    assert (
        adapter([0]) is sequence and models.make_puncc_od_predictor(adapter) is adapter
    )
    with pytest.raises(NotImplementedError):
        adapter.fit([0], [target()])
    with pytest.raises(ValueError, match="not compatible"):
        models.make_puncc_od_predictor(object())
    raw = models.PunccODPredictor(
        lambda X: [(p.coordinates, p.class_scores, p.confidences)]
    )
    assert len(raw([0])[0]) == 2
    crc = models.ODClassificationCRC(
        adapter, loss_function=losses.ClassificationCoverageLoss(boxwise=True)
    )
    assert crc.get_calibration_set_size(CalibrationContext()) == 0
    with pytest.raises(ValueError, match="annotations"):
        crc.get_calibration_set_size(CalibrationContext(X_calib=[0]))
    context = CalibrationContext(
        y_pred=sequence, y_calib=base.ODTargetSequence([target()])
    )
    with pytest.warns(CalibrationWarning, match="exchangeability"):
        assert crc.get_calibration_set_size(context) == 2
    crc.loss_function.penalize_unmatched_boxes = False
    with pytest.raises(ValueError, match="Assignments"):
        crc.get_calibration_set_size(context)
    context.update(assignments=[matching.AssignmentResult([(0, 0)], 2, 2)])
    with pytest.warns(CalibrationWarning):
        assert crc.get_calibration_set_size(context) == 1
    context.assignments = [None]
    with pytest.raises(ValueError, match="Missing assignment"):
        crc.get_calibration_set_size(context)
    context.assignments = [matching.AssignmentResult([], 0, 0)]
    with pytest.raises(ValueError, match="Assignment size"):
        crc.get_calibration_set_size(context)
    with pytest.raises(NotImplementedError, match="boxwise"):
        models.ODConfidenceCRC(
            adapter,
            loss_function=losses.BoxCoverageLoss(
                boxwise=True, penalize_unmatched_boxes=False
            ),
        )
    localized = models.ODLocalizationCRC(
        adapter, loss_function=losses.BoxCoverageLoss()
    )
    np.testing.assert_array_equal(
        to_numpy(localized.postprocessor(sequence, 0.5)[0].coordinates[0]),
        [-0.5, -0.5, 2.5, 2.5],
    )
    with pytest.raises(ValueError, match="At least one"):
        models.TripleConformalPredictor(adapter)


@pytest.mark.parametrize("invalid", [None, (base.ODPredictionSequence([]),) * 2])
def test_triple_rejects_non_sequence_localization(invalid):
    sequence = base.ODPredictionSequence([])
    with pytest.raises(TypeError, match="must produce an ODPredictionSequence"):
        models.TripleConformalPredictor._merge_prediction_sets(invalid, sequence)


def test_triple_rejects_different_numbers_of_images():
    localization = base.ODPredictionSequence([prediction()])
    classification = base.ODPredictionSequence([])
    with pytest.raises(ValueError, match="zip"):
        models.TripleConformalPredictor._merge_prediction_sets(
            localization, classification
        )
