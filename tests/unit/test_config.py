"""Configuration transitions, restoring global state after each test."""

import pytest

from deel.puncc import config


@pytest.fixture
def unlocked(monkeypatch):
    for name, value in [
        ("_backend", None),
        ("_backend_locked", False),
        ("_backend_explicitly_set", False),
        ("_allow_unguaranteed_predictions", False),
    ]:
        monkeypatch.setattr(config, name, value)
    monkeypatch.delenv("KERAS_BACKEND", raising=False)


@pytest.mark.parametrize(
    "value,expected", [(None, None), ("invalid", None), (" Torch ", "torch")]
)
def test_backend_environment(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("KERAS_BACKEND", raising=False)
    else:
        monkeypatch.setenv("KERAS_BACKEND", value)
    assert config._backend_from_env() == expected


def test_explicit_backend_and_lock(unlocked):
    config.set_backend(" NumPy ")
    assert config.get_backend() == "numpy"
    assert config.is_backend_explicitly_set()
    config.set_inferred_backend("torch")
    assert config.get_backend() == "numpy"
    config.lock_backend()
    assert config.is_backend_locked()
    config.set_backend("numpy")
    with pytest.raises(RuntimeError, match="locked"):
        config.set_backend("torch")


def test_inferred_backend_and_guarantee_switch(unlocked):
    config.set_inferred_backend(" NumPy ")
    assert config.get_backend() == "numpy"
    assert not config.is_backend_explicitly_set()
    with pytest.raises(ValueError, match="Invalid backend"):
        config.set_inferred_backend("invalid")
    with pytest.raises(ValueError, match="Invalid backend"):
        config.set_backend("")
    config.lock_backend()
    config.set_inferred_backend("numpy")
    with pytest.raises(RuntimeError, match="locked"):
        config.set_inferred_backend("torch")
    assert not config.unguaranteed_predictions_allowed()
    config.allow_unguaranteed_predictions()
    assert config.unguaranteed_predictions_allowed()
    config.allow_unguaranteed_predictions(False)
    assert not config.unguaranteed_predictions_allowed()
