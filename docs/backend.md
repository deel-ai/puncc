# 🛠️ Backends

Can we use a PyTorch model and a random forest from scikit-learn in the same
conformal predictor? Yes! The backend determines which tensor operations and
random number generator *puncc* uses, through [Keras operations](https://keras.io/api/ops/).
The models themselves can come from different libraries.

Choose a backend when installing *puncc*. Add `sklearn` to the extras if
you're following the [Quickstart](getting_started.md).

| Backend | Installation | Selection |
| --- | --- | --- |
| NumPy (uses JAX for some Keras operations) | `pip install "puncc[numpy]"` | `set_backend("numpy")` |
| PyTorch | `pip install "puncc[torch]"` | `set_backend("torch")` |
| TensorFlow | `pip install "puncc[tensorflow]"` | `set_backend("tensorflow")` |
| JAX | `pip install "puncc[jax]"` | `set_backend("jax")` |

Use `KERAS_BACKEND` before launching Python or call `set_backend` before
importing Keras. Once Keras is initialized, restart the kernel to switch.
Use `from deel.puncc import ops` for portable tensor operations and
`ops.convert_to_numpy` when passing results to NumPy-only tools.

The [multi-backend tutorial](puncc_multi_backend.ipynb) includes a mixed
PyTorch/scikit-learn example. Run the sections in separate kernels as indicated.

```{automodule} deel.puncc.config
:members: set_backend, get_backend, is_backend_locked, is_backend_explicitly_set
```
