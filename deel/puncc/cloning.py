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
This module provides basic cloning utilities for simple models (used in cross-conformal methods)
The main function is `clone_model`, which tries to clone a model using various strategies, including specific cloners
for popular ML libraries and a fallback to `copy.deepcopy`.
This is approximative and may not work for all models, especially complex ones with non-standard architectures or
custom layers.
In such cases, users are encouraged to implement their own cloning logic or expose a `clone` method in their model
classes.
The whole module should be improved (or replaced) in the future.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

from deel.puncc.config import get_backend
import sys

logger = logging.getLogger(__name__)

ML_MODULES = {"keras", "torch", "tensorflow", "sklearn", "transformers", "jax"}


def get_imported_modules() -> set[str]:
    """
    Returns:
        set[str]: Set of top-level modules that have been imported in the current Python session.
    """
    return set(module.split(".")[0] for module in list(sys.modules.keys()) if module)


def get_imported_ml_modules() -> list[str]:
    """
    Returns:
        list[str]: Set of top-level ML modules that have been imported in the current Python session,
        filtered from a predefined list of ML libraries that are supported in Keras3.3 context.
    """
    imported = get_imported_modules()
    # return ML_MODULES.intersection(imported)
    return [module for module in ML_MODULES if module in imported]


def get_origin_from_model(obj: object) -> str | None:
    """
    Infer the origin of a model based on its class's module.

    Args:
        obj (object): The model object whose origin is to be inferred.

    Returns:
        str | None: string desribing the origin of the model, or None if the origin cannot be determined.
    """
    for cls in type(obj).__mro__:
        module = getattr(cls, "__module__", "") or ""
        root = module.split(".", 1)[0]
        if root in ML_MODULES:
            return root
    return None


class ModelCloningError(RuntimeError):
    """
    Error raised when a model cannot be cloned using the available strategies.
    """

    poem = """
        Oh weary dev, take heart, take rest,
        This model resists your cloning quest.
        Its weights entwined, a secret kept,
        No copy here, no matter how you prep.

        Perhaps one day the stars align,
        And tensors dance in perfect line.
        But today, dear coder, you must concede,
        Some models are wild, they cannot be freed.
        """

    def __init__(
        self,
        model,
        strategy: str | None = None,
    ):
        model_type = f"{type(model).__module__}." f"{type(model).__qualname__}"

        msg = f"Could not clone model of type {model_type}."

        if strategy is not None:
            msg += f" Cloning strategy: {strategy}."

        msg += " Consider providing a custom cloning implementation " "for this model."

        super().__init__(msg)


def check_cloned_model_is_different(model, cloned_model):
    """
    Assert that the cloned model is not the same object as the original model.

    Raises:
        ModelCloningError: If the cloned model is the same object as the original model.
    """
    if cloned_model is model:
        raise ModelCloningError(
            model, strategy="cloning strategy returned the original object"
        )


def clone_model(model: Any) -> Any:
    """
    Clone a model across popular ML frameworks.

    Cloning follows the native behavior of each framework.

    Strategy:
    1) If the object exposes `.clone()`, use it.
    2) Try a cloner matching the configured backend.
    3) Try a cloner matching the model's inferred origin.
    4) Try remaining cloners.
    5) Fallback to deepcopy (restricted for ML frameworks).
    """
    # Check if model has a "clone" or a "copy" method:
    clone_method = getattr(model, "clone", None)

    if callable(clone_method):
        try:
            clone = clone_method()
            check_cloned_model_is_different(model, clone)
            return clone
        except Exception as e:
            raise ModelCloningError(model, strategy="model.clone()") from e

    available_cloners = {
        "sklearn": _clone_sklearn,
        "torch": _clone_torch,
        "keras": _clone_keras,
        "transformers": _clone_hf,
        "tensorflow": _clone_keras,
        "jax": _clone_jax,
    }

    # Try cloner associated to the actually used backend
    backend_guess = get_backend()
    if backend_guess == "numpy":
        backend_guess = None  # "sklearn"

    origin_guess = get_origin_from_model(model)
    logger.debug(
        "Cloning model type=%s.%s, backend=%s, origin=%s.",
        type(model).__module__,
        type(model).__qualname__,
        backend_guess,
        origin_guess,
    )
    # most probable cloning strategies
    order = []

    for guess in (
        origin_guess,
        backend_guess,
        *get_imported_ml_modules(),
    ):
        if guess is not None and guess not in order:
            order.append(guess)

    # # add remaining cloners at the end of the list
    # order += [k for k in available_cloners.keys() if k not in order]

    # try cloners
    for guess in order:
        cloner = available_cloners.get(guess)
        if (
            cloner is None
        ):  # pragma: no cover - dispatch names come from the cloner registry
            continue
        try:
            cloned = cloner(model)
        except ModelCloningError as e:
            logger.debug(
                "Cloning strategy %s failed with ModelCloningError: %s",
                guess,
                str(e),
            )
            continue
        if cloned is not None:
            logger.debug("Model cloned successfully using strategy=%s.", guess)
            check_cloned_model_is_different(model, cloned)
            return cloned

    # if model is from a known ML library but no cloner worked,
    # raise an error instead of silently falling back to deepcopy
    if origin_guess in {"torch", "tensorflow", "keras", "transformers", "jax"}:
        raise ModelCloningError(model, strategy=None)

    try:
        # Fallback to deepcopy if no specific cloner worked
        model_type = type(model)
        logger.debug(
            "Falling back to deepcopy for model type=%s.%s.",
            model_type.__module__,
            model_type.__qualname__,
        )
        clone = copy.deepcopy(model)
        check_cloned_model_is_different(model, clone)
        return clone
    except Exception as e:
        # If even deepcopy fails, raise a custom error
        raise ModelCloningError(model, strategy="deepcopy") from e


def _clone_sklearn(model: Any) -> Any | None:
    try:
        import sklearn.base
    except ImportError:  # pragma: no cover - optional dependency unavailable
        return None

    if not isinstance(model, getattr(sklearn.base, "BaseEstimator", ())):
        return None
    try:
        return sklearn.base.clone(model)
    except Exception as e:
        raise ModelCloningError(
            model,
            strategy="sklearn",
        ) from e


def _clone_keras(model: Any) -> Any | None:
    """
    Clone Keras models using keras.models.clone_model.
    """
    if "keras" not in sys.modules:  # pragma: no cover - optional dependency unavailable
        return None

    keras = sys.modules["keras"]

    if not isinstance(model, keras.Model):
        return None
    try:
        cloned = keras.models.clone_model(model)
        ### Compilation should be done in the "fit_function" (compile + fit given to the conformalize)
        ### Complexe and custom compilations cannot be handled here
        # if getattr(model, "compiled", False):
        #     compile_config = model.get_compile_config()
        #     cloned.compile_from_config(compile_config)
        return cloned

    except Exception as e:
        raise ModelCloningError(
            model,
            strategy="keras",
        ) from e


def _torch_device(model):
    import torch

    try:
        for p in model.parameters(recurse=True):
            return p.device
        for b in model.buffers(recurse=True):
            return b.device
    except Exception:  # pragma: no cover - defensive device lookup for custom modules
        pass
    return torch.device("cpu")


def _clone_torch(model):
    try:
        import torch
    except ImportError:  # pragma: no cover - optional dependency unavailable
        return None

    if not isinstance(model, getattr(torch.nn, "Module", ())):
        return None

    try:
        return copy.deepcopy(model)
    except Exception as e:
        raise ModelCloningError(
            model,
            strategy="torch",
        ) from e


def _clone_hf(model: Any) -> Any | None:
    try:
        import transformers
    except ImportError:  # pragma: no cover - optional dependency unavailable
        return None

    try:
        # PyTorch HF
        if isinstance(model, getattr(transformers, "PreTrainedModel", ())):
            new_m = model.__class__(copy.deepcopy(model.config))
            new_m = new_m.to(_torch_device(model))
            new_m.train(model.training)
            return new_m

        # TensorFlow HF
        if isinstance(model, getattr(transformers, "TFPreTrainedModel", ())):
            new_m = model.__class__(copy.deepcopy(model.config))
            return new_m

        # Flax HF
        if isinstance(model, getattr(transformers, "FlaxPreTrainedModel", ())):
            dtype = getattr(model, "dtype", None)
            new_m = model.__class__(copy.deepcopy(model.config), dtype=dtype)
            return new_m
        return None
    except Exception as e:
        raise ModelCloningError(
            model,
            strategy="transformers",
        ) from e


def _clone_jax(model: Any) -> Any | None:
    """Generic JAX cloning is not supported yet."""
    return None
    # raise NotImplementedError(
    # "JAX model cloning is not yet implemented, please expose a 'clone' method or use non cross conformal methods."
    # )
