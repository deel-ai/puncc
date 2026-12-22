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

import numpy as np
import pytest

from deel.puncc.anomaly_detection.split import SplitCAD
from tests._utils import tensor
from tests._seed import DummyScorePredictor


def test_splitcad_callable_without_fit():
    cad = SplitCAD(model=lambda X: X[:, 0])
    with pytest.raises(NotImplementedError, match="fit method"):
        cad.fit(tensor([[1.0]], "float32"))


def test_splitcad_rejects_empty_calibration():
    cad = SplitCAD(model=DummyScorePredictor())

    with pytest.raises(ValueError, match="must not be empty"):
        cad.calibrate(tensor(np.empty((0, 1), dtype=np.float32)))


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_splitcad_rejects_invalid_alpha(alpha):
    cad = SplitCAD(model=DummyScorePredictor())
    cad.calibrate(tensor(np.arange(9, dtype=np.float32)[:, None]))

    with pytest.raises(ValueError, match="strictly between"):
        cad.predict(
            tensor([[4.0]], "float32"),
            alpha=alpha,
        )
