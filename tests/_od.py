import numpy as np
import pytest

from deel.puncc.classification import LAC
from deel.puncc.od import base, models
from deel.puncc.od.split import SplitBoxWise
from tests._utils import tensor


def prediction(empty=False, sets=True):
    n = 0 if empty else 2
    labels = [tensor([i], "int32") for i in range(n)]
    return base.ODPrediction(
        tensor(np.array([[0, 0, 2, 2], [4, 4, 6, 6]], dtype=np.float32)[:n]),
        tensor(np.array([[0.75, 0.25], [0.25, 0.75]], dtype=np.float32)[:n]),
        tensor(np.array([0.75, 0.25], dtype=np.float32)[:n]),
        base.PredictionSetSequence(labels) if sets else None,
    )


def target(empty=False):
    p = prediction(empty)
    return base.ODTarget(p.coordinates, tensor([] if empty else [0, 1], "int32"))


class Detector:
    def __init__(self):
        self.fit_args = None

    def __call__(self, X):
        return base.ODPredictionSequence([prediction() for _ in X])

    def fit(self, X, y, **kwargs):
        self.fit_args = X, y, kwargs
        return self


class BoxLabels(models.ODClassificationMixin, models.BoxWiseODCP, LAC):
    pass


class BoxLocations(models.ODLocalizationMixin, models.BoxWiseODCP, SplitBoxWise):
    pass


@pytest.fixture
def annotation():
    return {
        "boxes": tensor([[1.0, 2.0, 5.0, 6.0]], "float32"),
        "labels": tensor([1], "int64"),
        "image_id": 42,
    }
