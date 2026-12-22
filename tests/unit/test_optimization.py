"""Scalar optimizer contracts for continuous and stepwise risk functions."""

from types import SimpleNamespace

import numpy as np
import pytest

from deel.puncc import optimization as opt


@pytest.mark.parametrize(
    "optimizer",
    [
        opt.BinarySearchOptimizer,
        opt.BrentqOptimizer,
        opt.BrenthOptimizer,
        opt.RidderOptimizer,
        opt.TomsOptimizer,
    ],
)
def test_optimizer_returns_feasible_root(optimizer):
    result = optimizer()(lambda x: 0.375 - x, 0, 1)
    assert 0.375 <= result <= 0.375 + 2e-6


def test_binary_search_step_function_and_iteration_limit():
    optimizer = opt.BinarySearchOptimizer(xtol=1e-8, rtol=0)
    assert 0.3 <= optimizer(lambda x: 1 if x < 0.3 else -1, 0, 1) <= 0.3 + 1e-8
    assert opt.BinarySearchOptimizer(maxiter=1)(lambda x: 0.3 - x, 0, 1) == 0.5
    assert optimizer(lambda x: -1, 0, 1) == 0


@pytest.mark.parametrize("bounds", [(1, 1), (2, 1)])
def test_binary_search_rejects_reversed_bounds(bounds):
    with pytest.raises(ValueError, match="lower bound"):
        opt.BinarySearchOptimizer()(lambda x: -x, *bounds)


def test_binary_search_infeasible_and_nonfinite_objectives():
    with pytest.raises(ValueError, match="No feasible"):
        opt.BinarySearchOptimizer()(lambda x: 1, 0, 1)
    with pytest.raises(ValueError, match="non-finite"):
        opt.BinarySearchOptimizer()(
            lambda x: 1 if x == 0 else (-1 if x == 1 else np.nan), 0, 1
        )


def test_scipy_optimizer_checks_convergence_and_feasibility(monkeypatch):
    monkeypatch.setattr(
        opt, "root_scalar", lambda *a, **k: SimpleNamespace(converged=False)
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        opt.BrentqOptimizer()(lambda x: -x, 0, 1)
    monkeypatch.setattr(
        opt, "root_scalar", lambda *a, **k: SimpleNamespace(converged=True, root=0.49)
    )
    optimizer = opt.BrentqOptimizer(xtol=0.02, rtol=0)
    assert optimizer(lambda x: 0.5 - x, 0, 1) == 0.51
    with pytest.raises(RuntimeError, match="infeasible"):
        optimizer(lambda x: 1, 0, 1)
