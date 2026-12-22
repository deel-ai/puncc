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
from deel.puncc.core.splitters import FunctionalSplitter, RandomSplitter
from deel.puncc.od.base import (
    ODPrediction,
    ODPredictionSequence,
    ODTarget,
    make_od_target_sequence,
)
from deel.puncc.od.losses import (
    BoxCoverageLoss,
    ClassificationCoverageLoss,
    DetectionRecallLoss,
)
from deel.puncc.od.matching import AssignmentStrategy, HungarianMatcher
from deel.puncc.od.models import TripleCRC, TripleConformalPredictor
from tests._utils import tensor, to_numpy
from tests._od import BoxLabels, BoxLocations, annotation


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
        [ops.ones((8, 8))], alpha_conf=0.5, alpha_loc=0.5, alpha_class=0.5
    )
    np.testing.assert_array_equal(to_numpy(result[0].class_sets[0]), [1])
    with pytest.raises(ValueError, match="same number"):
        triple.calibrate(images[:-1], targets)


@pytest.fixture(scope="module")
def scenes():
    """Two separated squares per image. Proposal i belongs to target i."""
    rng = np.random.default_rng(42)
    predictions, targets = [], []

    def add(confidence, margin, true_prob):
        xyxy = np.array([[0, 0, 2, 2], [8, 8, 12, 12]]) + rng.integers(1, 50)
        truth = xyxy + np.outer(margin, [-1, -1, 1, 1])
        a, b = true_prob
        predictions.append(
            ODPrediction(
                tensor(xyxy, "float32"),
                tensor([[a, 1 - a], [1 - b, b]], "float32"),
                tensor(confidence, "float32"),
            )
        )
        targets.append(ODTarget(tensor(truth, "float32"), tensor([0, 1], "int32")))

    # Images 0:6 calibrate confidence. Images 6:12 calibrate the other stages.
    for score in (0.25, 0.375, 0.5, 0.625, 0.75, 0.8125):
        add([0.875, score], [0, 0], [1, 1])
    add([0.875, 0.25], [0.125, 0.875], [0.875, 0.125])
    add([0.875, 0.75], [0.25, 0.25], [0.75, 0.625])
    add([0.875, 0.75], [0.375, 0.625], [0.375, 0.25])
    add([0.875, 0.75], [0.25, 0.5], [0.5, 0.75])
    add([0.875, 0.75], [0.5, 0.125], [0.625, 0.5])
    add([0.875, 0.75], [0.25, 0.75], [0.875, 0.1875])
    # Held out: drop the last, neither, then the first proposal at cutoff .5.
    add([0.875, 0.25], [0.25, 0.75], [0.75, 0.125])
    add([0.5, 0.75], [0.625, 0.375], [0.5, 0.3125])
    add([0.375, 0.625], [0.125, 0.5], [0.875, 0.625])

    def detector(ids):
        return ODPredictionSequence([predictions[i] for i in ids])

    return detector, targets


def detection_metrics(raw, output, targets, retained):
    # Mean per-image loss: two targets per image, unmatched = one error
    # at every stage. Area and set size are per retained proposal.
    localized = classified = joint = 0
    areas, sizes = [], []
    for original, result, truth, ids in zip(
        raw, output, targets, retained, strict=True
    ):
        np.testing.assert_array_equal(
            to_numpy(result.class_scores), to_numpy(original.class_scores)[ids]
        )
        boxes = to_numpy(result.coordinates)
        for box, labels, i in zip(boxes, result.class_sets, ids, strict=True):
            target = to_numpy(truth.coordinates)[i]
            contains = np.all(box[:2] <= target[:2]) and np.all(box[2:] >= target[2:])
            correct = to_numpy(truth.labels)[i] in to_numpy(labels)
            localized += int(contains)
            classified += int(correct)
            joint += int(contains and correct)
            areas.append(np.prod(box[2:] - box[:2]))
            sizes.append(len(labels))
    hits = np.array([len(areas), localized, classified, joint])
    risks = (6 - hits) / 6
    costs = (len(areas) / 3, np.mean(areas), np.mean(sizes))
    return risks, costs


def test_boxwise_composition(scenes):
    detector, targets = scenes
    cp = TripleConformalPredictor(
        detector,
        localization_cp=BoxLocations(detector),
        classification_cp=BoxLabels(detector),
    )
    cp.calibrate(list(range(6, 12)), targets[6:12])
    # Rank 10 of 12 matched boxes: margin .625 and true-class cutoff .25.
    raw, output = cp.predict([12, 13, 14], alpha_loc=0.25, alpha_class=0.25)
    risks, costs = detection_metrics(raw, output, targets[12:], [[0, 1]] * 3)
    np.testing.assert_array_equal(risks, [0, 1 / 6, 1 / 6, 1 / 6])
    # Inclusive cutoff: the first proposal's [.75, .25] includes both labels.
    np.testing.assert_array_equal(costs, [2, 19.0625, 10 / 6])


def test_triple_crc_filtered_proposals(scenes):
    detector, targets = scenes
    cp = TripleCRC(
        detector,
        confidence_loss=DetectionRecallLoss(),
        localization_loss=BoxCoverageLoss(),
        classification_loss=ClassificationCoverageLoss(),
        assignment_method=AssignmentStrategy(matcher=HungarianMatcher()),
        splitter=FunctionalSplitter(lambda X_calib, **kw: tensor(X_calib) >= 6),
    )
    cp.calibrate(list(range(12)), targets[:12])
    # (1 + misses / 2) / 7 allows 2 confidence misses => threshold .5.
    # Downstream, 3 misses allowed including one unmatched target. Of the
    # remaining 11, cover 9: margin .5, class probability cutoff .375.
    raw, output = cp.predict(
        [12, 13, 14], alpha_conf=0.32, alpha_loc=0.4, alpha_class=0.4
    )
    risks, costs = detection_metrics(raw, output, targets[12:], [[0], [0, 1], [1]])
    np.testing.assert_array_equal(risks, [2 / 6, 3 / 6, 3 / 6, 4 / 6])
    np.testing.assert_array_equal(costs, [4 / 3, 17, 1.5])
