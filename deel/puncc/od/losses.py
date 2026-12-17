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
"""
Object-detection losses for conformal risk control.

Losses can be evaluated per image or per ground-truth box.
Assignment-based losses support multiple predictions per ground truth.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence

from deel.puncc.backend.keras import ops
from deel.puncc.typing import TensorLike
from deel.puncc.od.base import (
    ODPrediction,
    ODTarget,
    ODTargetLike,
    make_od_target_sequence,
)
from deel.puncc.od.matching import (
    AssignmentResult,
    AsymmetricHausdorffDistance,
    DistanceMetric,
    MatchingDirection,
    check_assignment,
)


class ODLoss(ABC):
    """
    Base class for object-detection losses.

    An OD loss can operate at two granularities:
    - image-wise:
        one scalar loss is returned for each image;
    - box-wise:
        one scalar loss is returned for each statistical box unit.

    Args:
        boxwise:
            Whether the loss should return one value per box instead of one value per image.

        penalize_unmatched_boxes:
            Whether unmatched boxes belonging to the population evaluated by the loss are penalized.
    """

    upper_bound: float = 1.0
    matching_direction: MatchingDirection | None = None

    def __init__(
        self,
        *,
        boxwise: bool = False,  # if false : imagewise
        penalize_unmatched_boxes: bool = True,
    ):
        self.boxwise = boxwise
        self.penalize_unmatched_boxes = penalize_unmatched_boxes

    def __call__(
        self,
        y_pred: Sequence[ODPrediction],
        y_true: Sequence[ODTargetLike],
        assignments: Sequence[AssignmentResult | None] | None = None,
    ) -> TensorLike:
        """
        Evaluate the loss over a sequence of object detection predictions.

        Args:
            y_pred:
                Sequence of object detection predictions, one per image.
            y_true:
                One ODTarget or mapping with ``boxes`` and ``labels`` per image.
            assignments:
                Optional matching assignments, one per image.
                Defaults to None.

        Returns:
            One-dimensional tensor containing either one loss per image
            or the concatenated box-wise losses, depending on boxwise.

        Notes:
            If no losses are produced, an empty float32 tensor is returned.
        """
        y_true = make_od_target_sequence(y_true)
        assignments = [None] * len(y_pred) if assignments is None else assignments

        if self.boxwise:
            losses: list[TensorLike] = []
            for prediction, target, assignment in zip(
                y_pred, y_true, assignments, strict=True
            ):
                losses.extend(self.compute_boxwise(prediction, target, assignment))
        else:
            losses = [
                self.compute_imagewise(prediction, target, assignment)
                for prediction, target, assignment in zip(
                    y_pred, y_true, assignments, strict=True
                )
            ]
        if not losses:
            return ops.zeros((0,), dtype="float32")
        return ops.stack(losses)

    def compute_imagewise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> TensorLike:
        """
        Compute the image-wise loss.

        By default, this method averages the evaluated ground-truth losses
        returned by compute_boxwise.

        Args:
            y_pred:
                Predictions for one image.
            y_true:
                Ground-truth annotations for the same image.
            assignment:
                Optional matching assignment.

        Returns:
            Mean loss over the evaluated ground truths.
            Returns zero when the image contains no ground truths.

        Raises:
            ValueError:
                If the image contains ground truths but none are evaluated.
        """
        losses = self.compute_boxwise(y_pred, y_true, assignment)
        if not losses:
            return ops.array(0.0)
        return ops.mean(ops.stack(losses))

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        """
        Compute individual ground-truth losses for one image.

        Returns:
            A list containing one scalar loss per evaluated ground truth,
            preserving ground-truth order.

            The list may be empty if no ground truths are evaluated.

        Raises:
            NotImplementedError:
                If the loss does not support box-wise computation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support box-wise computation."
        )

    def _aggregate_pair_losses(
        self,
        assignment: AssignmentResult,
        pair_losses: Sequence[TensorLike],
    ) -> list[TensorLike]:
        """
        Aggregate matched-pair losses by ground-truth box.

        Multiple losses associated with the same ground truth are reduced to their minimum.

        Args:
            assignment:
                Assignment containing (true_idx, pred_idx) pairs.
            pair_losses:
                One loss per matched pair, in assignment.pairs order.

        Returns:
            Ground-truth losses ordered by their original indices.
            Unmatched ground truths receive upper_bound when penalization is enabled, otherwise they are omitted.

        Raises:
            ValueError:
                If the number of pair losses does not match the number of assignments.
        """
        if len(pair_losses) != len(assignment.pairs):
            raise ValueError(
                "Expected one loss per matched pair. "
                f"Got {len(pair_losses)} losses for "
                f"{len(assignment.pairs)} pairs."
            )

        losses_by_true: list[list[TensorLike]] = [[] for _ in range(assignment.n_true)]
        for (true_idx, _), loss in zip(assignment.pairs, pair_losses, strict=True):
            losses_by_true[true_idx].append(loss)

        losses: list[TensorLike] = []
        for true_losses in losses_by_true:
            if true_losses:
                losses.append(ops.min(ops.stack(true_losses)))
            elif self.penalize_unmatched_boxes:
                losses.append(ops.array(self.upper_bound))
        return losses


class ConfidenceLoss(ODLoss):
    """
    Base class for confidence-based losses.
    """


class LocalizationLoss(ODLoss):
    """
    Base class for bounding-box localization losses.
    """


class ClassificationLoss(ODLoss):
    """
    Base class for object classification losses.
    """


class BoxCountThresholdLoss(ConfidenceLoss):
    """
    Binary loss indicating whether the number of predictions is smaller than the number of ground-truth objects.

    The loss is 1 when fewer boxes are predicted than annotated, and 0 otherwise.

    Notes:
        This loss depends only on the number of boxes, not on their
        locations, predicted classes, or matching assignments.
    """

    def __init__(self):
        super().__init__(boxwise=False, penalize_unmatched_boxes=False)

    def compute_imagewise(self, y_pred, y_true, assignment=None):
        return ops.array(float(len(y_pred) < len(y_true)))


class BoxCountRecallLoss(ConfidenceLoss):
    """
    Count-based approximation of detection recall.
    """

    def __init__(self):
        super().__init__(boxwise=False, penalize_unmatched_boxes=False)

    def compute_imagewise(self, y_pred, y_true, assignment=None) -> TensorLike:
        if len(y_true) == 0:
            return ops.array(0.0)
        return ops.array(max(0.0, (len(y_true) - len(y_pred)) / len(y_true)))


class BoxCountTwoSidedLoss(ConfidenceLoss):
    """
    Binary loss based on the difference between the number of predicted and target boxes.

    Notes:
        This loss is generally non-monotonic with respect to the number of predictions.
        It is therefore not directly suitable for CRC procedures requiring a non-increasing risk
        function without monotonization.
    """

    def __init__(self, threshold: int = 3):
        super().__init__(boxwise=False, penalize_unmatched_boxes=False)
        self.threshold = threshold

    def compute_imagewise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> TensorLike:
        return ops.array(float(abs(len(y_true) - len(y_pred)) > self.threshold))


class DetectionRecallLoss(ConfidenceLoss):
    """
    Loss 1 for an unmatched GT object, 0 for a matched GT object.
    """

    def __init__(self, *, boxwise=False):
        super().__init__(boxwise=boxwise, penalize_unmatched_boxes=True)

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        if len(y_true) == 0:
            return []
        assignment = check_assignment(assignment=assignment)
        unmatched = set(assignment.unassigned_true_indices)
        return [
            ops.array(self.upper_bound if i in unmatched else 0.0)
            for i in range(len(y_true))
        ]


class ThresholdedDistanceConfidenceLoss(ConfidenceLoss):
    """
    Thresholded minimum-distance loss for ground-truth objects.

    For each ground-truth object, the loss is 1 if its minimum
    pairwise cost across all predicted boxes exceeds distance_threshold, and 0 otherwise.

    Args:
        distance_threshold:
            Maximum accepted matching cost.
        distance_metric:
            Metric used to compute pairwise costs. Defaults to
            AsymmetricHausdorffDistance.
        boxwise:
            Whether to return one loss per target object instead of
            averaging the losses within each image.

    Notes:
        Ground-truth objects without any predicted boxes receive the maximum loss.
    """

    def __init__(
        self,
        distance_threshold: float = 0.5,
        distance_metric: DistanceMetric | None = None,
        *,
        boxwise: bool = False,
    ):
        super().__init__(
            boxwise=boxwise,
            penalize_unmatched_boxes=True,
        )
        self.distance_threshold = distance_threshold
        self.distance_metric = (
            AsymmetricHausdorffDistance()
            if distance_metric is None
            else distance_metric
        )

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        if len(y_true) == 0:
            return []

        if len(y_pred) == 0:
            return [ops.array(self.upper_bound) for _ in range(len(y_true))]

        distances = self.distance_metric.cost_matrix(y_pred, y_true)
        shortest_distances = ops.min(distances, axis=1)
        return [
            ops.cast(shortest_distances[i] > self.distance_threshold, "float32")
            for i in range(len(y_true))
        ]


class ClassificationCoverageLoss(ClassificationLoss):
    """
    Fraction of target objects whose class is not covered by the corresponding prediction set.

    Unassigned target objects count as errors.
    """

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        assignment = check_assignment(assignment=assignment)

        if not assignment.pairs:
            return self._aggregate_pair_losses(assignment, [])

        if y_pred.class_sets is None:
            raise ValueError(
                "ClassificationCoverageLoss requires prediction class_sets."
            )
        pair_losses = [
            ops.cast(
                ops.logical_not(
                    ops.any(
                        ops.equal(
                            y_pred.class_sets[pred_idx],
                            ops.take(y_true.labels, true_idx, axis=0),
                        )
                    )
                ),
                "float32",
            )
            for true_idx, pred_idx in assignment.pairs
        ]
        return self._aggregate_pair_losses(assignment, pair_losses)


class BoxCoverageLoss(LocalizationLoss):
    """
    Measure whether predicted boxes fully contain their assigned targets.

    For each ground-truth object, the loss is 0 if at least one assigned
    prediction fully contains its bounding box, and 1 otherwise.

    Unmatched targets are penalized with the loss upper bound when
    penalize_unmatched_boxes is True.

    By default, image-wise loss is the mean of the individual
    target-box losses.
    """

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        assignment = check_assignment(assignment)
        pair_losses = [
            ops.cast(
                ops.logical_not(y_pred[pred_idx].contains(y_true[true_idx])),
                "float32",
            )
            for true_idx, pred_idx in assignment.pairs
        ]
        return self._aggregate_pair_losses(
            assignment,
            pair_losses,
        )


class PixelCoverageLoss(LocalizationLoss):
    """
    Mean fraction of target area not covered by the assigned
    predicted boxes.

    Unassigned target objects have zero covered area.
    """

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        if len(y_true) == 0:
            return []
        assignment = check_assignment(assignment)
        pair_losses = []
        for true_idx, pred_idx in assignment.pairs:
            true_box = y_true[true_idx]
            intersection_area = true_box.intersection(y_pred[pred_idx]).area
            coverage = intersection_area / ops.maximum(true_box.area, 1e-12)
            pair_losses.append(ops.array(1.0, dtype="float32") - coverage)
        return self._aggregate_pair_losses(assignment, pair_losses)


class ThresholdedRecallLoss(LocalizationLoss):
    """
    Binary loss indicating whether a localization loss exceeds beta.
    """

    def __init__(
        self,
        beta: float = 0.25,
        base_loss: LocalizationLoss | None = None,
    ):
        self.beta = beta
        self.base_loss = BoxCoverageLoss() if base_loss is None else base_loss
        super().__init__(
            boxwise=False,
            penalize_unmatched_boxes=self.base_loss.penalize_unmatched_boxes,
        )

    def compute_imagewise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> TensorLike:
        loss = self.base_loss.compute_imagewise(y_pred, y_true, assignment)
        return ops.cast(ops.greater(loss, self.beta), "float32")


class BoxOverextensionLoss(LocalizationLoss):
    """
    Measure whether matched predictions extend beyond their ground truths.

    A ground truth receives zero loss if at least one matched predicted
    box is entirely contained within its bounding box, and one otherwise.

    Notes:
        The loss is evaluated per ground truth, not per prediction.

        Unmatched predictions do not contribute to the loss.
        Unmatched ground truths are penalized or excluded according to penalize_unmatched_boxes.
    """

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        if len(y_true) == 0:
            return []
        assignment = check_assignment(assignment)
        pair_losses = [
            ops.cast(
                ops.logical_not(y_true[true_idx].contains(y_pred[pred_idx])),
                "float32",
            )
            for true_idx, pred_idx in assignment.pairs
        ]
        return self._aggregate_pair_losses(assignment, pair_losses)


class IoUThresholdLoss(LocalizationLoss):
    """
    Fraction of target boxes whose assigned prediction has an IoU below the given threshold.
    """

    def __init__(
        self,
        iou_threshold: float = 0.9,
        *,
        boxwise: bool = False,
        penalize_unmatched_boxes: bool = True,
    ):
        super().__init__(
            boxwise=boxwise, penalize_unmatched_boxes=penalize_unmatched_boxes
        )
        self.iou_threshold = iou_threshold

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        if len(y_true) == 0:
            return []
        assignment = check_assignment(assignment)
        pair_losses = [
            ops.cast(
                ops.less(y_true[true_idx].iou(y_pred[pred_idx]), self.iou_threshold),
                "float32",
            )
            for true_idx, pred_idx in assignment.pairs
        ]
        return self._aggregate_pair_losses(assignment, pair_losses)


class JointCoverageLoss(ODLoss):
    """
    Joint localization and classification miscoverage.

    A target object is covered if:
      - it has an assigned prediction,
      - the predicted box contains the target box,
      - the true class belongs to the prediction set.
    """

    def compute_boxwise(
        self,
        y_pred: ODPrediction,
        y_true: ODTarget,
        assignment: AssignmentResult | None = None,
    ) -> list[TensorLike]:
        if len(y_true) == 0:
            return []
        assignment = check_assignment(assignment)

        if not assignment.pairs:
            return self._aggregate_pair_losses(assignment, [])

        if y_pred.class_sets is None:
            raise ValueError("JointCoverageLoss requires prediction class_sets.")

        pair_losses = []
        for true_idx, pred_idx in assignment.pairs:
            loc_covered = y_pred[pred_idx].contains(y_true[true_idx])
            cls_covered = ops.any(
                ops.equal(
                    y_pred.class_sets[pred_idx],
                    ops.take(y_true.labels, true_idx, axis=0),
                )
            )
            pair_losses.append(
                ops.cast(
                    ops.logical_not(ops.logical_and(loc_covered, cls_covered)),
                    "float32",
                )
            )

        return self._aggregate_pair_losses(assignment, pair_losses)
