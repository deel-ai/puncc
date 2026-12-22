"""Exercise training and mutation after native model cloning."""

import numpy as np
import pytest

from deel.puncc.cloning import clone_model


def test_sklearn_training_and_mutation_do_not_affect_other_models():
    from sklearn.linear_model import LinearRegression

    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    reference = LinearRegression().fit(X, 2 * X[:, 0] + 1)
    reference_prediction = reference.predict(X).copy()
    first = clone_model(reference)
    second = clone_model(reference)

    assert first is not second and first is not reference and second is not reference
    assert first.get_params() == second.get_params() == reference.get_params()
    assert not hasattr(first, "coef_") and not hasattr(second, "coef_")

    first.fit(X, 3 * X[:, 0] - 2)
    first_prediction = first.predict(X).copy()
    second.fit(X, -X[:, 0] + 4)
    np.testing.assert_allclose(first.predict(X), first_prediction)
    np.testing.assert_allclose(reference.predict(X), reference_prediction)
    np.testing.assert_allclose(second.predict(X), -X[:, 0] + 4)
    assert not np.shares_memory(first.coef_, second.coef_)
    assert not np.shares_memory(first.coef_, reference.coef_)
    second_prediction = second.predict(X).copy()
    first.coef_[:] = 99
    np.testing.assert_array_equal(second.predict(X), second_prediction)
    np.testing.assert_array_equal(reference.predict(X), reference_prediction)


def test_torch_training_isolates_parameters_gradients_and_buffers():
    torch = pytest.importorskip("torch")

    reference = torch.nn.Sequential(
        torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 1)
    )
    reference[0].weight.requires_grad_(False)
    first = clone_model(reference)
    second = clone_model(reference)

    def snapshot(model):
        return {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }

    def assert_state(model, expected):
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

    reference_before, second_before = snapshot(reference), snapshot(second)
    for name, value in first.state_dict().items():
        assert value.data_ptr() != reference.state_dict()[name].data_ptr()
        assert value.data_ptr() != second.state_dict()[name].data_ptr()
    for model in (first, second):
        assert model.training == reference.training
        assert not model[0].weight.requires_grad
        assert_state(model, reference_before)

    X = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    optimizers = [
        torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        for model in (first, second)
    ]

    def train_step(model, optimizer, target):
        optimizer.zero_grad()
        loss = torch.mean((model(X) - target) ** 2)
        loss.backward()
        optimizer.step()

    first_before = snapshot(first)
    train_step(first, optimizers[0], torch.ones((4, 1)))
    assert not torch.equal(first[-1].bias, first_before["2.bias"])
    assert_state(reference, reference_before)
    assert_state(second, second_before)
    assert all(parameter.grad is None for parameter in second.parameters())
    assert all(parameter.grad is None for parameter in reference.parameters())
    first_after = snapshot(first)
    train_step(second, optimizers[1], torch.full((4, 1), -2.0))
    assert_state(first, first_after)
    assert_state(reference, reference_before)
    assert (
        int(first[1].num_batches_tracked)
        == int(first_before["1.num_batches_tracked"]) + 1
    )
    assert optimizers[0].state is not optimizers[1].state


def test_keras_variable_updates_do_not_affect_reference_or_sibling():
    import keras

    reference = keras.Sequential(
        [
            keras.layers.Input(shape=(2,)),
            keras.layers.Dense(2, trainable=False),
            keras.layers.BatchNormalization(),
            keras.layers.Dense(1),
        ]
    )
    first = clone_model(reference)
    second = clone_model(reference)
    reference_before = [value.copy() for value in reference.get_weights()]
    second_before = [value.copy() for value in second.get_weights()]

    def assert_weights(model, expected):
        for actual, initial in zip(model.get_weights(), expected, strict=True):
            np.testing.assert_array_equal(actual, initial)

    assert first is not second and first is not reference and second is not reference
    assert not first.layers[0].trainable and not second.layers[0].trainable
    assert len(first.non_trainable_variables) > 0
    for a, b, original in zip(
        first.weights, second.weights, reference.weights, strict=True
    ):
        assert a is not b and a is not original and b is not original

    # Assigning each variable exercises trainable weights, frozen parameters,
    # and BatchNorm moving statistics without requiring NumPy-backend training.
    for variable in first.weights:
        variable.assign(np.full(variable.shape, 7, dtype=variable.dtype))
    assert_weights(reference, reference_before)
    assert_weights(second, second_before)
    first_after = [value.copy() for value in first.get_weights()]
    for variable in second.weights:
        variable.assign(np.full(variable.shape, -3, dtype=variable.dtype))
    assert_weights(first, first_after)
    assert_weights(reference, reference_before)


def test_jax_pytree_updates_isolate_mutable_containers():
    import jax.numpy as jnp

    reference = {"params": jnp.array([1.0, 2.0]), "metadata": {"steps": [0]}}
    first = clone_model(reference)
    second = clone_model(reference)
    first["params"] = first["params"] - 0.5
    first["metadata"]["steps"][0] += 1
    np.testing.assert_array_equal(np.asarray(reference["params"]), [1, 2])
    np.testing.assert_array_equal(np.asarray(second["params"]), [1, 2])
    assert reference["metadata"]["steps"] == second["metadata"]["steps"] == [0]
    second["params"] = second["params"] + 10
    second["metadata"]["steps"][0] += 2
    np.testing.assert_array_equal(np.asarray(first["params"]), [0.5, 1.5])
    assert first["metadata"]["steps"] == [1]
    assert reference["metadata"]["steps"] == [0]
