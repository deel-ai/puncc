"""Backend inference, lazy-loading guards, and numerical helper contracts."""

import builtins
from types import SimpleNamespace

import numpy as np
import pytest

import deel.puncc.backend.keras as backend
from deel.puncc import ops
from tests._utils import tensor, to_numpy


@pytest.mark.parametrize(
    "module,expected",
    [
        ("numpy", "numpy"),
        ("torch", "torch"),
        ("tensorflow", "tensorflow"),
        ("jaxlib", "jax"),
        ("custom", None),
    ],
)
def test_tensor_origin_inference(module, expected):
    value = type("Tensor", (), {"__module__": module})()
    assert backend.infer_backend_from_tensor(value) == expected


@pytest.mark.parametrize(
    "modules,expected",
    [
        ([], None),
        (["numpy"], "numpy"),
        (["torch", "numpy"], "torch"),
        (["jaxlib"], "jax"),
        (["torch", "tensorflow"], None),
    ],
)
def test_module_inference(monkeypatch, modules, expected):
    with monkeypatch.context() as patch:
        patch.setattr(backend.sys, "modules", dict.fromkeys(modules))
        assert backend.infer_backend_from_modules() == expected


def test_tensor_argument_precedence_and_version_guards():
    assert backend.get_tensor_arg((1,), {"x": 2}) == 1
    assert backend.get_tensor_arg((), {"mask": 2}) == 2
    assert backend.get_tensor_arg((), {"other": 2}) is None
    backend.check_keras_version(SimpleNamespace(__version__="3.15.0"))
    with pytest.raises(RuntimeError, match="requires Keras"):
        backend.check_keras_version(SimpleNamespace(__version__="3.0.0"))
    with pytest.raises(RuntimeError, match="not been loaded"):
        backend.SubmoduleManager("ops").module


def test_lazy_load_and_backend_mismatch(monkeypatch):
    fake = SimpleNamespace(
        __version__="3.15.0",
        backend=SimpleNamespace(backend=lambda: "numpy"),
        increment=lambda x: x + 1,
    )
    monkeypatch.setattr(backend, "get_backend", lambda: "numpy")
    monkeypatch.setattr(backend, "lock_backend", lambda: None)
    monkeypatch.setattr(backend, "set_inferred_backend", lambda value: None)
    monkeypatch.setattr(backend, "is_backend_explicitly_set", lambda: True)
    monkeypatch.setitem(backend.sys.modules, "keras", fake)
    manager = backend.BackendManager()
    manager._load_keras()
    manager._load_keras()
    assert manager.module is fake and manager.increment(2) == 3
    monkeypatch.setattr(backend, "get_backend", lambda: "torch")
    with pytest.raises(RuntimeError, match="explicitly configured"):
        backend.BackendManager()._load_keras()


def test_deferred_operation_and_initial_import_guards(monkeypatch):
    fake = SimpleNamespace(
        __version__="3.15.0",
        backend=SimpleNamespace(backend=lambda: "numpy"),
        increment=lambda x: x + 1,
    )
    original_import = builtins.__import__
    monkeypatch.delitem(backend.sys.modules, "keras", raising=False)
    monkeypatch.setattr(backend, "is_backend_locked", lambda: False)
    monkeypatch.setattr(backend, "lock_backend", lambda: None)
    monkeypatch.setattr(backend, "get_backend", lambda: "numpy")
    monkeypatch.setattr(
        builtins,
        "__import__",
        lambda name, *a, **k: (
            fake if name == "keras" else original_import(name, *a, **k)
        ),
    )
    operation = backend.BackendManager().increment
    assert operation.__name__ == "increment" and operation(2) == 3
    monkeypatch.setattr(backend, "get_backend", lambda: "torch")
    with pytest.raises(RuntimeError, match="initialized"):
        backend.BackendManager()._load_keras()
    monkeypatch.setattr(backend, "get_backend", lambda: None)
    with pytest.raises(backend.NoBackendSpecifiedError):
        backend.BackendManager()._load_keras()


@pytest.mark.parametrize(
    "argument,modules,expected",
    [
        (np.array([1]), None, "numpy"),
        (None, "torch", "torch"),
        (None, None, None),
    ],
)
def test_first_call_inference(monkeypatch, argument, modules, expected):
    monkeypatch.delitem(backend.sys.modules, "keras", raising=False)
    monkeypatch.setattr(backend, "get_backend", lambda: None)
    monkeypatch.setattr(backend, "infer_backend_from_modules", lambda: modules)
    selected = []
    monkeypatch.setattr(backend, "set_inferred_backend", selected.append)
    operation = backend.set_backend_on_first_call(lambda self, *args: "called")
    if expected is None:
        with pytest.raises(backend.NoBackendSpecifiedError):
            operation(None)
    else:
        assert operation(None, argument) == "called"
        assert selected == [expected]


def test_index_helpers():
    for unique in [False, True]:
        np.testing.assert_array_equal(
            to_numpy(
                ops.setdiff1d(tensor([1, 2, 3]), tensor([2]), assume_unique=unique)
            ),
            [1, 3],
        )
    assert ops.tolist(tensor([1, 2])) == [1, 2]
    assert isinstance(tensor([1]), ops.tensor_type)


@pytest.mark.parametrize("keepdims", [False, True])
def test_weighted_quantile_references(keepdims):
    x = tensor([3, 1, 4, 2], "float32")
    result = ops.weighted_quantile(
        x, tensor([0.25, 0.75], "float32"), keepdims=keepdims
    )
    np.testing.assert_array_equal(to_numpy(result), [[1, 3]] if keepdims else [1, 3])
    np.testing.assert_array_equal(
        to_numpy(
            ops.weighted_quantile(
                x, 0.5, weights=tensor([1, 1, 1, 1]), keepdims=keepdims
            )
        ),
        [2] if keepdims else 2,
    )
    values = tensor([[3, 7], [1, 5], [4, 9], [2, 6]], "float32")
    np.testing.assert_array_equal(
        to_numpy(
            ops.weighted_quantile(
                values,
                0.5,
                weights=tensor([1, 2, 6, 1]),
                axis=0,
                keepdims=keepdims,
            )
        ),
        [[4, 9]] if keepdims else [4, 9],
    )
    np.testing.assert_array_equal(
        to_numpy(
            ops.weighted_quantile(
                values,
                tensor([0.25, 0.75], "float32"),
                axis=0,
                keepdims=keepdims,
            )
        ),
        [[1, 7]] if keepdims else [1, 7],
    )


@pytest.mark.parametrize(
    "weights,message",
    [
        ([1, 2], "same length"),
        ([[1, 2]], "same shape"),
        ([-1, 1, 1, 1], "non-negative"),
        ([0, 0, 0, 0], "positive sum"),
        ([1, np.inf, 1, 1], "finite"),
    ],
)
def test_quantile_rejects_invalid_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        ops.weighted_quantile(
            tensor([1, 2, 3, 4], "float32"),
            0.5,
            weights=tensor(weights, "float32"),
            axis=0,
        )


def test_where_1d_normalizes_column_indices(monkeypatch):
    monkeypatch.setattr(ops, "where", lambda mask: tensor([[0], [2]], "int32"))
    np.testing.assert_array_equal(
        to_numpy(ops.where_1d(tensor([True, False, True], "bool"))), [0, 2]
    )


def test_flat_uniform_quantile_and_floatx_forwarding(monkeypatch):
    np.testing.assert_array_equal(
        to_numpy(
            ops.weighted_quantile(tensor([[4, 1], [3, 2]], "float32"), 0.5, axis=None)
        ),
        2,
    )
    observed = []
    monkeypatch.setattr(
        backend.SubmoduleManager,
        "set_floatx",
        lambda self, dtype: observed.append((self.__name__, dtype)),
        raising=False,
    )
    backend.set_floatx("float64")
    assert observed == [("backend", "float64")]


def test_weighted_quantile_accepts_sample_aligned_matrix_weights():
    result = ops.weighted_quantile(
        tensor([[1, 3], [2, 4]], "float32"),
        0.5,
        weights=tensor([[1, 4], [3, 1]], "float32"),
        axis=0,
    )
    np.testing.assert_array_equal(to_numpy(result), [2, 3])
