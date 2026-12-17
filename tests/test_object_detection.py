# -*- coding: utf-8 -*-
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np
import pytest

from deel.puncc import ops
from deel.puncc.classification import LAC
from deel.puncc.core.splitters import RandomSplitter
from deel.puncc.od import metrics
from deel.puncc.od.base import (
    Box,
    ODPrediction,
    ODTarget,
    ODTargetSequence,
    make_od_target,
    make_od_target_sequence,
)
from deel.puncc.od.losses import (
    BoxCoverageLoss,
    ClassificationCoverageLoss,
    DetectionRecallLoss,
    JointCoverageLoss,
)
from deel.puncc.od.matching import (
    AssignmentStrategy,
    AsymmetricHausdorffDistance,
    HungarianMatcher,
    IoUDistance,
)
from deel.puncc.od.models import BoxWiseODCP, ODClassificationMixin, TripleCRC
from tests._utils import tensor, to_numpy


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("additive", [0.5, 1.5, 3.5, 6.5]),
        ("multiplicative", [0.0, 0.0, 4.0, 8.0]),
    ],
)
def test_box_extension_modes(mode, expected):
    box = Box(tensor([1.0, 2.0, 3.0, 6.0], "float32"))

    extended = box.extend(0.5, mode=mode)

    np.testing.assert_allclose(to_numpy(extended.xyxy), expected)

    # Non-inplace extension must not modify the original box.
    np.testing.assert_allclose(
        to_numpy(box.xyxy),
        [1.0, 2.0, 3.0, 6.0],
    )


def test_box_extension_rejects_invalid_mode():
    box = Box(tensor([0.0, 0.0, 2.0, 2.0], "float32"))

    with pytest.raises(ValueError):
        box.extend(0.5, mode="invalid")


def test_hungarian_matcher():
    costs = np.array(
        [
            [2.0, 1.0],
            [1.0, 2.0],
        ]
    )

    matcher = HungarianMatcher()

    assert matcher.match(tensor(costs, "float32")) == [(0, 1), (1, 0)]

    # Only the first source has a valid assignment.
    valid_mask = np.array(
        [
            [False, True],
            [False, False],
        ]
    )

    assert matcher.match(tensor(costs, "float32"), tensor(valid_mask, "bool")) == [
        (0, 1)
    ]


def test_assignment_strategy_filters_by_iou():
    predictions = ODPrediction(
        coordinates=tensor(
            np.array(
                [
                    [0.0, 0.0, 2.0, 2.0],
                    [9.0, 9.0, 10.0, 10.0],
                ],
                dtype=np.float32,
            ),
            "float32",
        ),
        class_scores=tensor(
            np.array(
                [[0.9, 0.1], [0.1, 0.9]],
                dtype=np.float32,
            ),
            "float32",
        ),
        confidences=tensor(np.array([0.9, 0.8], dtype=np.float32), "float32"),
    )

    targets = ODTarget(
        coordinates=tensor(
            np.array(
                [
                    [0.0, 0.0, 2.0, 2.0],
                    [5.0, 5.0, 7.0, 7.0],
                    [20.0, 20.0, 22.0, 22.0],
                ],
                dtype=np.float32,
            ),
            "float32",
        ),
        labels=tensor(np.array([0, 1, 0], dtype=np.int32), "int32"),
    )

    strategy = AssignmentStrategy(
        matcher=HungarianMatcher(),
        iou_threshold=0.5,
    )

    assignment = strategy.assign(predictions, targets)

    assert assignment.pairs == [(0, 0)]
    assert assignment.unassigned_true_indices == [1, 2]
    assert assignment.unassigned_pred_indices == [1]

    aligned_pred, aligned_true = assignment.align_prediction_and_target(
        predictions,
        targets,
    )

    np.testing.assert_allclose(
        to_numpy(aligned_pred.coordinates),
        [[0.0, 0.0, 2.0, 2.0]],
    )
    np.testing.assert_allclose(
        to_numpy(aligned_true.coordinates),
        [[0.0, 0.0, 2.0, 2.0]],
    )


def test_assignment_strategy_respects_classes():
    predictions = ODPrediction(
        coordinates=tensor(
            np.array(
                [
                    [0.0, 0.0, 2.0, 2.0],
                    [0.0, 0.0, 2.0, 2.0],
                ],
                dtype=np.float32,
            ),
            "float32",
        ),
        class_scores=tensor(
            np.array(
                [[0.9, 0.1], [0.1, 0.9]],
                dtype=np.float32,
            ),
            "float32",
        ),
        confidences=tensor(np.array([0.9, 0.9], dtype=np.float32), "float32"),
    )

    targets = ODTarget(
        coordinates=tensor(
            np.array(
                [[0.0, 0.0, 2.0, 2.0]],
                dtype=np.float32,
            ),
            "float32",
        ),
        labels=tensor(np.array([1], dtype=np.int32), "int32"),
    )

    strategy = AssignmentStrategy(
        matcher=HungarianMatcher(),
        class_matching=True,
    )

    assignment = strategy.assign(predictions, targets)

    # Both predicted boxes have IoU=1, but only the second
    # predicts the correct class.
    assert assignment.pairs == [(0, 1)]
    assert assignment.unassigned_pred_indices == [0]


def test_assignment_strategy_handles_empty_predictions():
    predictions = ODPrediction(
        coordinates=tensor(np.empty((0, 4), dtype=np.float32), "float32"),
        class_scores=tensor(np.empty((0, 2), dtype=np.float32), "float32"),
        confidences=tensor(np.empty((0,), dtype=np.float32), "float32"),
    )

    targets = ODTarget(
        coordinates=tensor(
            np.array(
                [[0.0, 0.0, 2.0, 2.0]],
                dtype=np.float32,
            ),
            "float32",
        ),
        labels=tensor(np.array([0], dtype=np.int32), "int32"),
    )

    assignment = AssignmentStrategy(
        matcher=HungarianMatcher(),
    ).assign(predictions, targets)

    assert assignment.pairs == []
    assert assignment.unassigned_true_indices == [0]
    assert assignment.unassigned_pred_indices == []


@pytest.fixture
def annotation():
    return {
        "boxes": tensor([[1.0, 2.0, 5.0, 6.0]], "float32"),
        "labels": tensor([1], "int64"),
        "image_id": 42,
    }


def test_target_conversion_preserves_native_targets_and_empty_images(annotation):
    native = ODTarget(annotation["boxes"], annotation["labels"])
    empty = {
        "boxes": ops.zeros((0, 4), dtype="float32"),
        "labels": ops.zeros((0,), dtype="int32"),
    }
    targets = make_od_target_sequence([annotation, empty, native])
    assert isinstance(targets, ODTargetSequence)
    assert make_od_target_sequence(targets) is targets
    assert targets[2] is native
    assert [len(t) for t in targets] == [1, 0, 1]
    np.testing.assert_array_equal(to_numpy(targets[0].coordinates), [[1, 2, 5, 6]])
    np.testing.assert_array_equal(to_numpy(targets[0].labels), [1])
    assert annotation["image_id"] == 42


@pytest.mark.parametrize("missing", ["boxes", "labels"])
def test_target_requires_boxes_and_labels(annotation, missing):
    del annotation[missing]
    with pytest.raises(ValueError, match=missing):
        make_od_target(annotation)


def test_target_validates_shapes_and_batch(annotation):
    with pytest.raises(ValueError, match="boxes"):
        make_od_target({**annotation, "boxes": ops.zeros((1, 3))})
    with pytest.raises(ValueError, match="labels"):
        make_od_target({**annotation, "labels": tensor([0, 1], "int32")})
    with pytest.raises(TypeError, match="one per image"):
        make_od_target_sequence(annotation)


def test_annotation_matching_losses_and_metrics(annotation):
    pred = ODPrediction(
        coordinates=annotation["boxes"],
        class_scores=tensor([[0.0, 1.0]], "float32"),
        confidences=tensor([1.0], "float32"),
        class_sets=[tensor([1], "int32")],
    )
    match = AssignmentStrategy(class_matching=True).assign(pred, annotation)
    assert match.pairs == [(0, 0)]
    assert match.n_true == 1
    _, aligned = match.align_prediction_and_target(pred, annotation)
    np.testing.assert_array_equal(to_numpy(aligned.labels), [1])
    np.testing.assert_array_equal(
        to_numpy(IoUDistance().cost_matrix(pred, annotation)), [[0.0]]
    )
    for metric in (
        metrics.detection_recall,
        metrics.detection_precision,
        metrics.mean_iou,
        metrics.pixel_coverage,
        metrics.box_coverage,
        metrics.classification_coverage,
        metrics.joint_coverage,
    ):
        assert ops.item(metric(pred, annotation, match)) == pytest.approx(1.0)
    loss = JointCoverageLoss()([pred], [annotation], [match])
    np.testing.assert_array_equal(to_numpy(loss), [0.0])


def test_signed_distance_with_variable_target_counts():
    pred = ODPrediction(
        coordinates=tensor([[1, 1, 7, 7], [2, 2, 6, 6], [3, 4, 5, 6]], "float32"),
        class_scores=ops.ones((3, 1)),
        confidences=ops.ones((3,)),
    )
    target = {
        "boxes": tensor([[2, 2, 6, 6], [1, 1, 7, 7]], "float32"),
        "labels": tensor([0, 0], "int32"),
    }
    empty = {key: value[:0] for key, value in target.items()}
    distance = AsymmetricHausdorffDistance()
    np.testing.assert_array_equal(
        to_numpy(distance.cost_matrix(pred, target)), [[-1, 0, 2], [0, 1, 3]]
    )
    assert ops.shape(distance.cost_matrix(pred, empty)) == (0, 3)
    assert ops.shape(distance.cost_matrix(pred[:0], target)) == (2, 0)
    match = AssignmentStrategy().assign(pred, empty)
    assert match.n_true == 0 and not match.pairs
    assert np.isnan(ops.item(metrics.detection_recall(pred, empty, match)))


class _Detector:
    """Return one (boxes, scores, confidences) tuple per input image."""

    def predict(self, images):
        return [
            (
                tensor([[1.0, 2.0, 5.0, 6.0]], "float32"),
                tensor([[0.0, 1.0]], "float32"),
                tensor([1.0], "float32"),
            )
            for _ in images
        ]


@pytest.mark.parametrize("native", [False, True])
def test_calibrate_with_separate_images_and_annotations(annotation, native):
    class BoxLabels(ODClassificationMixin, BoxWiseODCP, LAC):
        pass

    images = [ops.zeros((8, 8)) for _ in range(8)]
    targets = [annotation] * len(images)
    if native:
        targets = make_od_target_sequence(targets)

    model = _Detector()
    boxwise = BoxLabels(model=model).calibrate(images, targets)
    assert boxwise.len_calibr == len(images)
    np.testing.assert_array_equal(to_numpy(boxwise.calibration_context.nc_scores), 0.0)

    triple = TripleCRC(
        model=model,
        assignment_method=AssignmentStrategy(),
        confidence_loss=DetectionRecallLoss(),
        localization_loss=BoxCoverageLoss(),
        classification_loss=ClassificationCoverageLoss(),
        splitter=RandomSplitter(ratio=0.5, random_state=8),
    )
    triple.calibrate(images, targets)
    _, result = triple.predict(
        images[:1], alpha_conf=0.5, alpha_loc=0.5, alpha_class=0.5
    )
    np.testing.assert_array_equal(to_numpy(result[0].class_sets[0]), [1])
    with pytest.raises(ValueError, match="same number"):
        triple.calibrate(images[:-1], targets)
