"""Custom cloning protocols, fallback failures, and framework state handling."""

from types import SimpleNamespace

import pytest

from deel.puncc import cloning


class CustomClone:
    def __init__(self, value=7):
        self.value = value

    def clone(self):
        return type(self)(self.value)


def test_custom_clone_protocol_and_identity_errors():
    model = CustomClone()
    assert cloning.clone_model(model).value == 7
    model.clone = lambda: model
    with pytest.raises(cloning.ModelCloningError, match="model.clone"):
        cloning.clone_model(model)
    with pytest.raises(cloning.ModelCloningError, match="original object"):
        cloning.check_cloned_model_is_different(model, model)


def test_deepcopy_and_argument_free_clone(monkeypatch):
    monkeypatch.setattr(cloning, "get_imported_ml_modules", lambda: [])
    monkeypatch.setattr(cloning, "get_backend", lambda: "numpy")
    model = SimpleNamespace(weights=[1, 2])
    copied = cloning.clone_model(model)
    copied.weights[0] = 9
    assert model.weights == [1, 2]
    legacy = SimpleNamespace(clone=lambda: SimpleNamespace(value=3))
    assert cloning.clone_model(legacy).value == 3

    class Broken:
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy")

    with pytest.raises(cloning.ModelCloningError, match="deepcopy"):
        cloning.clone_model(Broken())


def test_framework_rejection_and_sklearn_reset():
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit([[0], [1]], [1, 3])
    reset = cloning._clone_sklearn(model)
    assert not hasattr(reset, "coef_")
    assert cloning._clone_sklearn(object()) is None
    assert cloning._clone_keras(object()) is None
    assert cloning._clone_torch(object()) is None
    assert cloning._clone_jax(object()) is None
    assert cloning.get_origin_from_model(model) == "sklearn"
    assert "sklearn" in cloning.get_imported_ml_modules()


def test_torch_copies_parameters_and_buffers():
    torch = pytest.importorskip("torch")

    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(100)
    copied = cloning.clone_model(model)
    assert torch.all(copied.weight == 100)
    assert cloning._torch_device(torch.nn.Identity()) == torch.device("cpu")
    buffered = torch.nn.Module()
    buffered.register_buffer("state", torch.ones(1))
    assert cloning._torch_device(buffered) == torch.device("cpu")
    copied_buffered = cloning._clone_torch(buffered)
    torch.testing.assert_close(copied_buffered.state, buffered.state)
    assert copied_buffered.state.data_ptr() != buffered.state.data_ptr()


def test_huggingface_config_and_state_are_independent(monkeypatch):
    class TFModel:
        def __init__(self, config):
            self.config, self.weights = config, [0]

        def get_weights(self):
            return self.weights.copy()

        def set_weights(self, values):
            self.weights = values

    class FlaxModel:
        def __init__(self, config, dtype=None):
            self.config, self.dtype, self.params = config, dtype, {"weights": [0]}

    monkeypatch.setitem(
        cloning.sys.modules,
        "transformers",
        SimpleNamespace(TFPreTrainedModel=TFModel, FlaxPreTrainedModel=FlaxModel),
    )
    for model in [
        TFModel({"layers": [1]}),
        FlaxModel({"layers": [1]}, dtype="float32"),
    ]:
        copied = cloning._clone_hf(model)
        assert copied is not model and copied.config == model.config
        copied.config["layers"].append(2)
        assert model.config["layers"] == [1]
    assert cloning._clone_hf(object()) is None


def test_model_origin_takes_precedence_over_numerical_backend(monkeypatch):
    from sklearn.linear_model import LinearRegression

    monkeypatch.setattr(cloning, "get_backend", lambda: "torch")

    def wrong_framework(model):
        pytest.fail("The numerical backend must not override the estimator type")

    monkeypatch.setattr(cloning, "_clone_torch", wrong_framework)
    assert isinstance(cloning.clone_model(LinearRegression()), LinearRegression)


def test_framework_clone_errors_keep_the_original_cause(monkeypatch):
    import keras
    import sklearn.base
    from sklearn.linear_model import LinearRegression

    def fail(model):
        raise ValueError("unsupported configuration")

    monkeypatch.setattr(sklearn.base, "clone", fail)
    monkeypatch.setattr(keras.models, "clone_model", fail)
    for cloner, model in [
        (cloning._clone_sklearn, LinearRegression()),
        (cloning._clone_keras, keras.Sequential()),
    ]:
        with pytest.raises(cloning.ModelCloningError) as error:
            cloner(model)
        assert isinstance(error.value.__cause__, ValueError)


def test_torch_clone_failure_raises_model_cloning_error(monkeypatch):
    torch = pytest.importorskip("torch")

    class Uncopyable(torch.nn.Module):
        def __deepcopy__(self, memo):
            raise ValueError("unsupported configuration")

    monkeypatch.setattr(cloning, "get_imported_ml_modules", lambda: ["torch"])
    monkeypatch.setattr(cloning, "get_backend", lambda: "numpy")
    with pytest.raises(cloning.ModelCloningError, match="Could not clone model"):
        cloning.clone_model(Uncopyable())


def test_huggingface_torch_clone_uses_config_device_and_mode(monkeypatch):
    torch = pytest.importorskip("torch")

    class HFModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.layer = torch.nn.Linear(2, 1)

    monkeypatch.setitem(
        cloning.sys.modules, "transformers", SimpleNamespace(PreTrainedModel=HFModel)
    )
    model = HFModel({"layers": [1]}).eval()
    copied = cloning._clone_hf(model)
    assert not copied.training
    assert next(copied.parameters()).device == next(model.parameters()).device
    copied.config["layers"].append(2)
    assert model.config == {"layers": [1]}
    model.config = None

    # Invalid model configuration must surface as the public cloning error.
    def invalid_init(self, config):
        raise ValueError("bad config")

    monkeypatch.setattr(HFModel, "__init__", invalid_init)
    with pytest.raises(cloning.ModelCloningError, match="transformers"):
        cloning._clone_hf(model)
