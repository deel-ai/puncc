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
Base components for object detection.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from enum import StrEnum
from collections.abc import Callable, Iterable, Mapping
from typing import ClassVar, Generic, Literal, Self, TypeAlias, TypeVar
from deel.puncc.backend.keras import ops
from deel.puncc.od.utils import IndexableUserList, IterableDataclassMixin
from deel.puncc.typing import TensorLike


class BoxExtensionMode(StrEnum):
    """
    Available modes for extending bounding boxes.

    ADDITIVE applies a constant offset to each coordinate.
    MULTIPLICATIVE applies offsets proportional to the box width and height.
    """

    ADDITIVE = "additive"
    MULTIPLICATIVE = "multiplicative"

    @staticmethod
    def additive_processing(boxes: TensorLike, value: float) -> TensorLike:
        """
        Add margin to bounding boxes.

        Args:
            boxes (TensorLike): Boxes to transform, shape (..., 4)
            value (float): margin to add

        Returns:
            TensorLike: transormed boxes
        """
        return boxes + ops.array([-value, -value, value, value])

    @staticmethod
    def multiplicative_processing(boxes: TensorLike, value: float) -> TensorLike:
        """
        Extend bounding boxes by a factor of their width and height.

        Args:
            boxes (TensorLike): Boxes to transform, shape (..., 4)
            value (float): factor to extend the boxes by

        Returns:
            TensorLike: transformed boxes
        """
        width = ops.take(boxes, 2, axis=-1) - ops.take(boxes, 0, axis=-1)
        height = ops.take(boxes, 3, axis=-1) - ops.take(boxes, 1, axis=-1)
        extension = ops.stack(
            [
                -value * width,
                -value * height,
                value * width,
                value * height,
            ],
            axis=-1,
        )
        return boxes + extension

    @property
    def processor(self) -> Callable[[TensorLike, float], TensorLike]:
        """
        Returns:
            Callable[[TensorLike, float], TensorLike]: returns box processing function for the given mode
        """
        if self == BoxExtensionMode.ADDITIVE:
            return self.additive_processing
        if self == BoxExtensionMode.MULTIPLICATIVE:
            return self.multiplicative_processing
        raise ValueError(
            f"Invalid mode: {self}. Must be one of {list(BoxExtensionMode)}"
        )


@dataclass(slots=True, eq=False)
class BoxTensorOpsMixin:
    """
    Shared geometric operations on xyxy bounding box tensors.
    """

    coordinates: TensorLike

    @property
    def width(self) -> TensorLike:
        """
        Returns:
            TensorLike: Width of the box(es)
        """
        return ops.take(self.coordinates, 2, axis=-1) - ops.take(
            self.coordinates, 0, axis=-1
        )

    @property
    def height(self) -> TensorLike:
        """
        Returns:
            TensorLike: Height of the box(es)
        """
        return ops.take(self.coordinates, 3, axis=-1) - ops.take(
            self.coordinates, 1, axis=-1
        )

    @property
    def area(self) -> TensorLike:
        """
        Returns:
            TensorLike: Area of the box(es)
        """
        return ops.maximum(self.width, 0) * ops.maximum(self.height, 0)

    @property
    def center(self) -> TensorLike:
        """
        Returns:
            TensorLike: Coordinates of the center(s) of the box(es)
        """
        return ops.stack(
            (
                (
                    ops.take(self.coordinates, 0, axis=-1)
                    + ops.take(self.coordinates, 2, axis=-1)
                )
                / 2,
                (
                    ops.take(self.coordinates, 1, axis=-1)
                    + ops.take(self.coordinates, 3, axis=-1)
                )
                / 2,
            ),
            axis=-1,
        )

    @property
    def xyxy(self) -> TensorLike:
        """
        Returns:
            TensorLike: Coordinates in xyxy format (x_min, y_min, x_max, y_max)
        """
        return self.coordinates

    @xyxy.setter
    def xyxy(self, new_box: TensorLike):
        new_box = ops.array(new_box)
        if ops.shape(new_box) != ops.shape(self.coordinates):
            raise ValueError("New coordinates must preserve the existing shape.")
        self.coordinates = new_box

    @property
    def xywh(self) -> TensorLike:
        """
        Returns:
            TensorLike: Coordinates in xywh format (x_min, y_min, width, height)
        """
        return ops.stack(
            (
                ops.take(self.coordinates, 0, axis=-1),
                ops.take(self.coordinates, 1, axis=-1),
                self.width,
                self.height,
            ),
            axis=-1,
        )

    @staticmethod
    def xywh_to_xyxy(boxes: TensorLike) -> TensorLike:
        """Convert boxes from xywh to xyxy format."""
        boxes = ops.array(boxes)

        xy, wh = ops.split(boxes, 2, axis=-1)

        return ops.concatenate(
            (xy, ops.add(xy, wh)),
            axis=-1,
        )

    @xywh.setter
    def xywh(self, new_box: TensorLike) -> None:
        self.coordinates = self.xywh_to_xyxy(new_box)

    @property
    def x1(self) -> TensorLike:
        """
        Returns:
            TensorLike: first coordinate of the boxes (x_min) with shape (n_boxes,).
        """
        return ops.take(self.coordinates, 0, axis=-1)

    @property
    def y1(self) -> TensorLike:
        """
        Returns:
            TensorLike: second coordinate of the boxes (y_min) with shape (n_boxes,).
        """
        return ops.take(self.coordinates, 1, axis=-1)

    @property
    def x2(self) -> TensorLike:
        """
        Returns:
            TensorLike: third coordinate of the boxes (x_max) with shape (n_boxes,).
        """
        return ops.take(self.coordinates, 2, axis=-1)

    @property
    def y2(self) -> TensorLike:
        """
        Returns:
            TensorLike: fourth coordinate of the boxes (y_max) with shape (n_boxes,).
        """
        return ops.take(self.coordinates, 3, axis=-1)

    def extend(
        self,
        value: float,
        mode: BoxExtensionMode | str = BoxExtensionMode.ADDITIVE,
        *,
        inplace: bool = False,
    ) -> Self:
        """
        Extend or shrink bounding boxes.

        Args:
            value:
                Extension magnitude. Positive values expand the boxes.
            mode:
                Additive or multiplicative extension mode.
                Defaults to BoxExtensionMode.ADDITIVE.
            inplace:
                Whether to modify the current object. Defaults to False.

        Returns:
            The modified object if inplace is True, otherwise a new instance of the same type.
        """

        mode = BoxExtensionMode(mode)
        coordinates = mode.processor(self.coordinates, value)

        if inplace:
            self.coordinates = coordinates
            return self

        return replace(self, coordinates=coordinates)


@dataclass(slots=True, eq=False)
class Box(BoxTensorOpsMixin):
    """
    Bounding box represented as (x_min, y_min, x_max, y_max).
    """

    def __post_init__(self):
        shape = ops.shape(self.xyxy)
        if shape != (4,):
            raise ValueError(f"box must be of shape (4,), got {shape}. ")

    def contains(self, other_box: Box) -> TensorLike:
        """
        Return whether this box fully contains another box.

        Returns:
            Boolean tensor indicating whether all four boundaries of the other box lie within this box.
        """
        x1, y1, x2, y2 = self.xyxy
        ox1, oy1, ox2, oy2 = other_box.xyxy

        return ops.logical_and(
            ops.logical_and(x1 <= ox1, y1 <= oy1),
            ops.logical_and(x2 >= ox2, y2 >= oy2),
        )

    def intersection(self, other_box: Box) -> Box:
        """
        Compute the intersection with another bounding box.

        Returns:
            A new Box representing the intersection.
            Non-overlapping boxes produce a box with zero area.
        """
        x1, y1, x2, y2 = self.xyxy
        ox1, oy1, ox2, oy2 = other_box.xyxy

        inter_x1 = ops.maximum(x1, ox1)
        inter_y1 = ops.maximum(y1, oy1)
        inter_x2 = ops.maximum(
            ops.minimum(x2, ox2),
            inter_x1,
        )
        inter_y2 = ops.maximum(
            ops.minimum(y2, oy2),
            inter_y1,
        )

        return Box(ops.stack((inter_x1, inter_y1, inter_x2, inter_y2)))

    @property
    def is_empty(self) -> bool:
        """
        Returns:
            bool: True if the box has zero area.
        """
        return bool(
            ops.item(
                ops.logical_or(
                    ops.less_equal(self.width, 0),
                    ops.less_equal(self.height, 0),
                )
            )
        )

    def iou(self, other_box: Box) -> TensorLike:
        """
        Compute the intersection over union (IOU) with another box.

        Returns:
            Scalar intersection-over-union value.
        """
        intersection_area = self.intersection(other_box).area
        union_area = self.area + other_box.area - intersection_area  # type: ignore
        return intersection_area / ops.maximum(union_area, 1e-12)

    def equals(self, other: Box) -> bool:
        """
        Args:
            other (Box): box to compare with

        Returns:
            bool: True of the two boxes have the same coordinates, False otherwise.
        """
        return ops.item(ops.all(self.coordinates == other.coordinates))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int | slice) -> TensorLike:
        return ops.take(self.coordinates, idx, axis=0)

    def __iter__(self):
        return iter(self.coordinates)

    def __repr__(self) -> str:
        return f"Box(coordinates={self.coordinates})"

    def __str__(self) -> str:
        return f"Box(xycoordinatesxy={self.coordinates})"


TBox = TypeVar("TBox", bound=Box)


@dataclass(slots=True, eq=False)
class BoxSequence(BoxTensorOpsMixin, IterableDataclassMixin[TBox], Generic[TBox]):
    """
    Collection of bounding boxes for a single image.

    Attributes:
        coordinates:
            Tensor of shape (n_boxes, 4), with coordinates ordered
            as (xmin, ymin, xmax, ymax).
    """

    item_type: ClassVar[type[Box]] = Box

    def __post_init__(self):
        shape = ops.shape(self.coordinates)
        if not (len(shape) == 2 and shape[-1] == 4):
            raise ValueError(f"boxes must be of shape (n, 4), got {shape}. ")

    def pairwise_intersection_area(
        self,
        other: BoxSequence,
    ) -> TensorLike:
        """
        Compute pairwise intersection areas between two box collections.

        Args:
            other:
                Collection of boxes to compare against.

        Returns:
            Tensor of shape (len(self), len(other)) containing
            the intersection areas.
        """
        boxes1 = ops.expand_dims(self.coordinates, axis=1)
        boxes2 = ops.expand_dims(other.coordinates, axis=0)

        lower = ops.maximum(boxes1[..., :2], boxes2[..., :2])
        upper = ops.minimum(boxes1[..., 2:], boxes2[..., 2:])

        sizes = ops.maximum(upper - lower, 0.0)

        return sizes[..., 0] * sizes[..., 1]

    def pairwise_iou(
        self,
        other: BoxSequence,
    ) -> TensorLike:
        """
        Compute pairwise intersection over union between two box collections.

        Args:
            other:
                Collection of boxes to compare against.

        Returns:
            Tensor of shape (len(self), len(other)) containing the intersection-over-union values.
        """
        intersection = self.pairwise_intersection_area(other)
        union = (
            ops.expand_dims(self.area, axis=1)
            + ops.expand_dims(other.area, axis=0)
            - intersection
        )
        return intersection / ops.maximum(union, 1e-12)

    def pairwise_ioa(
        self,
        other: BoxSequence,
    ) -> TensorLike:
        """
        Compute pairwise intersection over area between box collections.

        For each pair, the intersection area is divided by the
        area of the corresponding box in ``other``.

        Args:
            other:
                Collection of boxes used as the area reference.

        Returns:
            Tensor of shape (len(self), len(other)) containing
            the intersection-over-area values.
        """
        intersection = self.pairwise_intersection_area(other)
        return intersection / ops.maximum(ops.expand_dims(other.area, axis=0), 1e-12)


@dataclass(slots=True, eq=False)
class BoxPrediction(Box):
    """
    Bounding box with classification and confidence predictions.

    Attributes:
        xyxy:
            Bounding-box coordinates with shape (4,).
        class_scores:
            Class scores with shape (n_classes,).
        confidence:
            Confidence score associated with the detection.
        class_set:
            Optional prediction set containing class indices.
            If omitted, prediction_set returns the predicted class.
    """

    class_scores: TensorLike
    confidence: TensorLike
    class_set: TensorLike | None = None

    def __post_init__(self):
        super(  # pylint: disable=super-with-arguments
            BoxPrediction, self
        ).__post_init__()
        if ops.ndim(self.class_scores) != 1:
            raise ValueError("class_scores must be 1D.")

    @property
    def predicted_class(self) -> TensorLike:
        """
        Returns:
            TensorLike: Index of the predicted class with shape ().
        """
        return ops.argmax(self.class_scores)

    @property
    def prediction_set(self) -> TensorLike:
        """
        Returns:
            TensorLike: Class prediction set with shape (1,) if class_set is None, otherwise returns class_set.
        """
        if self.class_set is not None:
            return self.class_set

        return ops.expand_dims(
            self.predicted_class,
            axis=0,
        )

    def __iter__(self):
        yield self.xyxy
        yield self.class_scores
        yield self.confidence


class PredictionSetSequence(IndexableUserList[TensorLike]):
    """
    Indexable collection of class prediction sets.

    Each element contains the class indices associated with one predicted bounding box.
    """


@dataclass(slots=True, eq=False)
class ODPrediction(BoxSequence[BoxPrediction]):
    """
    Object detection predictions for a single image.

    Attributes:
        coordinates:
            Predicted bounding boxes with shape (n_boxes, 4).
        class_scores:
            Class scores with shape (n_boxes, n_classes).
        confidences:
            Confidence scores with shape (n_boxes,).
        class_sets:
            Optional collection containing one class prediction
            set per bounding box.
    """

    item_type: ClassVar[type[Box]] = BoxPrediction

    class_scores: TensorLike  # (n, n_classes)
    confidences: TensorLike  # (n,)
    class_sets: PredictionSetSequence | None = None

    def __post_init__(self):
        super(  # pylint: disable=super-with-arguments
            ODPrediction, self
        ).__post_init__()
        n_boxes = len(self)
        if (
            ops.ndim(self.class_scores) != 2
            or ops.shape(self.class_scores)[0] != n_boxes
        ):
            raise ValueError("class_scores must have shape (n_boxes, n_classes).")

        if ops.ndim(self.confidences) != 1 or ops.shape(self.confidences)[0] != n_boxes:
            raise ValueError("confidences must have shape (n_boxes,).")

        if self.class_sets is not None:
            if not isinstance(self.class_sets, PredictionSetSequence):
                self.class_sets = PredictionSetSequence(self.class_sets)

            if len(self.class_sets) != len(self):
                raise ValueError(
                    "class_sets must have the same length as boxes, "
                    f"got {len(self.class_sets)} and {len(self)}"
                )

    @property
    def num_classes(self) -> int:
        """
        Returns:
            int: The number of classes in the prediction.
        """
        return ops.take(self.class_scores.shape, 1)

    def __add__(self, other: ODPrediction):
        """
        Concatenate the detections of two ODPrediction instances.

        Args:
            other:
                Object detection predictions to concatenate.

        Returns:
            A new ODPrediction containing all detections from both objects.

        Raises:
            ValueError:
                If the predictions have different numbers of classes or if only one instance contains
                class prediction sets.
        """
        if ops.shape(self.class_scores)[1] != ops.shape(other.class_scores)[1]:
            raise ValueError(
                "Cannot add ODPredictions with different number of classes: "
                f"{ops.shape(self.class_scores)[1]} vs {ops.shape(other.class_scores)[1]}"
            )

        class_sets = None
        if self.class_sets is not None and other.class_sets is not None:
            class_sets = PredictionSetSequence(
                self.class_sets.data + other.class_sets.data
            )
        elif self.class_sets is not None or other.class_sets is not None:
            raise ValueError(
                "Cannot concatenate ODPrediction instances when only one has class_sets defined."
            )

        return ODPrediction(
            coordinates=ops.concatenate((self.coordinates, other.coordinates), axis=0),
            class_scores=ops.concatenate(
                (self.class_scores, other.class_scores), axis=0
            ),
            confidences=ops.concatenate((self.confidences, other.confidences), axis=0),
            class_sets=class_sets,
        )

    def __radd__(self, other: Literal[0] | ODPrediction):
        if other == 0:
            return self
        return self.__add__(other)

    def filter_by_confidence(
        self,
        threshold: float,
        *,
        inplace: bool = False,
    ) -> ODPrediction:
        """
        Filter detections according to their confidence scores.

        Detections with confidence greater than or equal to the specified threshold are retained.

        Args:
            threshold:
                Minimum confidence required to retain a detection.
            inplace:
                Whether to modify the current object. Defaults to False.

        Returns:
            The filtered ODPrediction instance.
        """
        indices = ops.where_1d(ops.greater_equal(self.confidences, threshold))
        filtered = self[indices]

        if inplace:
            self.coordinates = filtered.coordinates
            self.class_scores = filtered.class_scores
            self.confidences = filtered.confidences
            self.class_sets = filtered.class_sets
            return self
        return filtered

    @property
    def predicted_classes(self) -> TensorLike:
        """
        Returns:
            TensorLike: Tensor of shape (n_boxes,) containing the predicted classes  for each bounding box.
        """
        return ops.argmax(
            self.class_scores,
            axis=-1,
        )

    @property
    def prediction_sets(self) -> list[TensorLike]:
        """
        Returns:
            list[TensorLike]: List of class prediction sets for each bounding box.
            If class_sets is None, returns a list of single-element tensors containing the predicted classes.
        """
        if self.class_sets is not None:
            return list(self.class_sets)

        return [
            ops.expand_dims(
                ops.take(self.predicted_classes, i, axis=0),
                axis=0,
            )
            for i in range(len(self))
        ]


@dataclass(slots=True, eq=False)
class BoxTarget(Box):
    """
    Ground-truth bounding box with its associated class label.
    """

    label: TensorLike


@dataclass(slots=True, eq=False)
class ODTarget(BoxSequence[BoxTarget]):
    """
    Ground-truth annotations for a single image.

    Attributes:
        coordinates:
            Ground-truth bounding boxes with shape (n_boxes, 4).
        labels:
            Class labels with shape (n_boxes,).
    """

    item_type: ClassVar[type[Box]] = BoxTarget
    labels: TensorLike  # (n_true,)

    def __post_init__(self):
        super(ODTarget, self).__post_init__()  # pylint: disable=super-with-arguments
        if ops.ndim(self.labels) != 1 or ops.shape(self.labels)[0] != len(self):
            raise ValueError("labels must have shape (n_boxes,).")


ODTargetLike: TypeAlias = ODTarget | Mapping[str, TensorLike]


def make_od_target(target: ODTargetLike) -> ODTarget:
    """Normalize one PUNCC or Torchvision-style annotation.

    A mapping must contain ``boxes`` in xyxy format with shape (n, 4)
    and ``labels`` with shape (n,). Additional fields are ignored.
    Label IDs are preserved and should index the detector's class scores.
    """
    if isinstance(target, ODTarget):
        return target
    if not isinstance(target, Mapping):
        raise TypeError("Expected an ODTarget or a mapping with 'boxes' and 'labels'.")
    if "boxes" not in target or "labels" not in target:
        raise ValueError("Each annotation must contain 'boxes' and 'labels'.")

    return ODTarget(
        coordinates=ops.convert_to_tensor(target["boxes"]),
        labels=ops.convert_to_tensor(target["labels"]),
    )


T_OD = TypeVar("T_OD", bound=BoxSequence)


class _ODSequence(IndexableUserList[T_OD], Generic[T_OD]):
    @property
    def coordinates(self) -> list[TensorLike]:
        """
        Returns:
            list[Tensorlike]: bounding-box coordinate tensors for each image.
        """
        return [item.coordinates for item in self.data]

    def box_image_indices(self) -> TensorLike:
        """
        Return the image index associated with each bounding box.

        Returns:
            One-dimensional integer tensor containing the index
            of the source image for each box, in sequence order.
        """
        if not self:
            return ops.zeros((0,), dtype="int32")

        return ops.concatenate(
            [ops.full(len(item), i, dtype="int32") for i, item in enumerate(self.data)],
            axis=0,
        )


class ODTargetSequence(_ODSequence[ODTarget]):
    """
    Collection of object detection targets for multiple images.

    Each element contains the ground-truth boxes and labels associated with one image.
    """

    @property
    def labels(self) -> list[TensorLike]:
        """
        Returns:
            list[Tensorlike]: class label tensors for each image.
        """
        return [target.labels for target in self.data]

    # TODO : avoid duplication with ODPredictionSequence
    def boxwise(self) -> ODTarget:
        """
        Flatten image-wise targets into a single collection of boxes.

        Returns:
            An ODTarget containing all bounding boxes and labels concatenated in image order.

        Raises:
            ValueError:
                If the sequence is empty.
        """
        if not self:
            raise ValueError("Cannot flatten an empty ODTargetSequence.")
        boxes = ops.concatenate(self.coordinates)
        labels = ops.concatenate(self.labels)
        return ODTarget(boxes, labels)


def make_od_target_sequence(targets: Iterable[ODTargetLike]) -> ODTargetSequence:
    """Normalize one annotation per image, preserving image order and empty targets."""
    if isinstance(targets, ODTargetSequence):
        return targets
    if isinstance(targets, (Mapping, ODTarget)):
        raise TypeError("Expected a sequence of annotations, one per image.")
    return ODTargetSequence([make_od_target(target) for target in targets])


class ODPredictionSequence(_ODSequence[ODPrediction]):
    """
    Collection of object detection predictions for multiple images.

    Each element contains the predicted boxes, class scores,
    confidence scores, and optional prediction sets for one image.
    """

    def filter_by_confidence(
        self,
        threshold: float,
        *,
        inplace: bool = False,
    ) -> ODPredictionSequence:
        """
        Filter detections using a confidence threshold.

        Detections with confidence greater than or equal to the threshold are retained.

        Args:
            threshold:
                Minimum confidence required to retain a detection.
            inplace:
                Whether to modify the current prediction.

        Returns:
            The filtered prediction.
        """
        if inplace:
            for pred in self.data:
                pred.filter_by_confidence(
                    threshold,
                    inplace=True,
                )
            return self

        return ODPredictionSequence(
            [
                pred.filter_by_confidence(
                    threshold,
                    inplace=False,
                )
                for pred in self.data
            ]
        )

    @property
    def class_scores(self) -> list[TensorLike]:
        """
        Returns:
            list[TensorLike]: class score tensors for each image.
        """
        return [res.class_scores for res in self.data]

    @property
    def confidences(self) -> list[TensorLike]:
        """
        Returns:
            list[TensorLike]: confidence score tensors for each image.
        """
        return [res.confidences for res in self.data]

    def boxwise(self) -> ODPrediction:
        """
        Flatten image-wise predictions into a single collection of boxes.

        Returns:
            An ODPrediction containing all bounding boxes, class scores,
            confidence scores, and optional class prediction sets,
            concatenated in image order.

        Raises:
            ValueError:
                If the sequence is empty.

        Notes:
            Image boundaries are not retained in the returned object.
        """
        if not self:
            raise ValueError("Cannot flatten an empty ODPredictionSequence.")
        boxes = ops.concatenate(self.coordinates)
        class_scores = ops.concatenate(self.class_scores)
        confidences = ops.concatenate(self.confidences)

        class_sets = None
        if any(pred.class_sets is not None for pred in self.data):
            if not all(pred.class_sets is not None for pred in self.data):
                raise ValueError(
                    "Cannot flatten predictions if only some have class_sets defined."
                )
            class_sets = PredictionSetSequence(
                [class_set for pred in self.data for class_set in pred.class_sets]  # type: ignore
            )
        return ODPrediction(
            coordinates=boxes,
            class_scores=class_scores,
            confidences=confidences,
            class_sets=class_sets,
        )
