"""Calibration state preserves sample alignment under mapping and indexing operations."""

import numpy as np
import pytest

from deel.puncc.core.calibration import CalibrationContext
from tests._utils import tensor, to_numpy


def test_context_mapping_and_lifecycle():
    context = CalibrationContext(
        X_calib=[10, 20], y_calib=(1, 2), y_pred=tensor([3, 4])
    )
    assert context.size == 2
    assert list(context.keys()) == ["X_calib", "y_calib", "y_pred"]
    assert (
        len(list(context.values()))
        == len(list(context.items()))
        == len(list(context))
        == 3
    )
    assert "X_calib" in context
    assert "X_calib" in repr(context)
    copied = context.copy()
    assert copied is not context and copied.X_calib is context.X_calib
    replacement = context.from_values([[30, 40], (5, 6), tensor([7, 8])])
    assert replacement.X_calib == [30, 40]
    assert context.merge(CalibrationContext(extra=[0, 1])) is context
    context.extra = [2, 3]
    del context["extra"]
    assert "extra" not in context
    assert context.clear() is context and context.size == 0 and context.is_empty()


@pytest.mark.parametrize(
    "index,expected",
    [
        (-1, [30]),
        (slice(1, None), [20, 30]),
        ([2, 0], [30, 10]),
        ([True, False, True], [10, 30]),
    ],
)
def test_context_sample_selection(index, expected):
    context = CalibrationContext(
        X_calib=[10, 20, 30], y_calib=(10, 20, 30), y_pred=tensor([10, 20, 30])
    )
    selected = context[index]
    assert selected.X_calib == expected
    assert selected.y_calib == tuple(expected)
    np.testing.assert_array_equal(to_numpy(selected.y_pred), expected)
    assert context["X_calib"] == [10, 20, 30]


def test_context_tensor_selection_and_validation():
    context = CalibrationContext(X_calib=[10, 20], y_calib=[1, 2])
    assert context[tensor([1], "int32")].X_calib == [20]
    for index, exception in [
        (True, TypeError),
        (2, IndexError),
        (-3, IndexError),
        ([True], IndexError),
    ]:
        with pytest.raises(exception):
            context[index]
    for fields, exception in [
        ({"size": [1, 2]}, ValueError),
        ({"scalar": 1}, TypeError),
        ({"wrong": [1]}, ValueError),
    ]:
        with pytest.raises(exception):
            context.update(**fields)
    with pytest.raises(ValueError):
        context.X_calib = [1]
    assert context.X_calib == [10, 20]


@pytest.mark.parametrize(
    "index_kind", ["list", "tuple", "int32", "int64", "mask", "tensor_mask"]
)
def test_context_empty_selection_preserves_shapes_and_containers(index_kind):
    from deel.puncc import ops
    from deel.puncc.od.utils import IndexableUserList

    if index_kind in ("int32", "int64"):
        indices = tensor([], index_kind)
    elif index_kind == "tensor_mask":
        indices = tensor([False, False], "bool")
    else:
        indices = {"list": [], "tuple": (), "mask": [False, False]}[index_kind]
    context = CalibrationContext(
        X_calib=["a", "b"],
        y_calib=(0, 1),
        y_pred=tensor([[0.8, 0.2], [0.1, 0.9]], "float32"),
        nc_scores=tensor([1, 2], "int32"),
        metadata=IndexableUserList(["first", "second"]),
    )
    selected = context[indices]
    assert selected.size == 0
    assert selected.X_calib == [] and selected.y_calib == ()
    assert isinstance(selected.metadata, IndexableUserList) and selected.metadata == []
    assert tuple(selected.y_pred.shape) == (0, 2)
    assert tuple(selected.nc_scores.shape) == (0,)
    assert ops.dtype(selected.y_pred) == "float32"
    assert ops.dtype(selected.nc_scores) == "int32"
    assert context.size == 2 and context.X_calib == ["a", "b"]
