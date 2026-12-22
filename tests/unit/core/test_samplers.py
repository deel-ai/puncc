"""Bootstrap draws, held-out complements, and block structure."""

import numpy as np
import pytest

from deel.puncc.core.samplers import IIDBootstrapSampler, BlockBootstrapSampler
from tests._utils import to_numpy


@pytest.mark.parametrize(
    "factory", [lambda: IIDBootstrapSampler(0), lambda: BlockBootstrapSampler(3, 0)]
)
def test_bootstrap_complements_and_reproducibility(factory):
    first = list(factory()(n_samples=8, n_resamples=3))
    replay = list(factory()(n_samples=8, n_resamples=3))
    assert len(first) == 3
    for sample, repeated in zip(first, replay):
        train, oob = to_numpy(sample.train_indices), to_numpy(sample.oob_indices)
        assert train.shape == (8,)
        assert np.all((0 <= train) & (train < 8))
        np.testing.assert_array_equal(oob, np.setdiff1d(np.arange(8), train))
        np.testing.assert_array_equal(train, to_numpy(repeated.train_indices))


def test_full_length_block_has_no_oob():
    sample = next(BlockBootstrapSampler(4, 0).sample(4, 1))
    np.testing.assert_array_equal(to_numpy(sample.train_indices), [0, 1, 2, 3])
    assert to_numpy(sample.oob_indices).size == 0


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_bootstrap_rejects_invalid_counts(value):
    with pytest.raises(ValueError, match="positive integer"):
        list(IIDBootstrapSampler().sample(value, 1))
    with pytest.raises(ValueError, match="positive integer"):
        list(IIDBootstrapSampler().sample(4, value))
    with pytest.raises(ValueError, match="positive integer"):
        BlockBootstrapSampler(value)


def test_block_length_cannot_exceed_sample_count():
    with pytest.raises(ValueError, match="block_length must be <="):
        list(BlockBootstrapSampler(5).sample(4, 1))
