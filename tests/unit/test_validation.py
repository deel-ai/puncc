"""Shape normalization and exact sample alignment contracts."""

import numpy as np
import pytest

from deel.puncc.validation import as_scalar_vector, check_same_shape
from deel.puncc.corrections import sidak
from tests._utils import tensor, to_numpy


@pytest.mark.parametrize(
    "values,allow", [([1, 2], False), ([[1], [2]], False), (1, True)]
)
def test_scalar_vector_normalization(values, allow):
    result = as_scalar_vector(tensor(values, "float32"), allow_scalar=allow)
    np.testing.assert_array_equal(to_numpy(result), [1] if allow else [1, 2])


@pytest.mark.parametrize("values", [1, [[1, 2]], [[[1]]]])
def test_scalar_vector_rejects_other_shapes(values):
    with pytest.raises(ValueError, match="shape"):
        as_scalar_vector(tensor(values, "float32"))


def test_shape_and_count_validation():
    check_same_shape()
    check_same_shape(a=tensor([1]), b=tensor([2]))
    with pytest.raises(ValueError, match="same shape"):
        check_same_shape(a=tensor([1]), b=tensor([[1]]))
    with pytest.raises(ValueError, match="contain 3 samples"):
        as_scalar_vector(tensor([1, 2]), n_samples=3)


@pytest.mark.parametrize("nvars", [1, 2, 4])
def test_sidak_independent_reference(nvars):
    # alpha=15/16 gives exact corrected values 15/16, 3/4, 1/2.
    expected = {1: 0.9375, 2: 0.75, 4: 0.5}[nvars]
    result = sidak(nvars)(0.9375)
    if nvars == 1:
        assert result == expected
    else:
        np.testing.assert_allclose(to_numpy(result), [expected] * nvars)


@pytest.mark.parametrize("nvars", [0, -1])
def test_sidak_rejects_nonpositive_dimension(nvars):
    with pytest.raises(ValueError, match="positive integer"):
        sidak(nvars)
