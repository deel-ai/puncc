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
This module provides plotting functions for conformal prediction.
"""

from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import PIL
from matplotlib.lines import Line2D
from PIL import Image
from PIL import ImageDraw

_INK = "#19384b"
_TEAL = "#096e67"
_MINT = "#b8e4d8"
_RUST = "#bb482c"


def plot_prediction_intervals(  # pylint: disable=too-many-branches
    y_true: np.ndarray,
    y_pred_lower: np.ndarray,
    y_pred_upper: np.ndarray,
    X: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    ax: matplotlib.axes.Axes = None,
    **fig_kw,
) -> matplotlib.axes.Axes:
    """Plot prediction intervals whose bounds are given by `y_pred_lower` and
    `y_pred_upper`. True and predicted (if provided) point values are also
    displayed. Circles mark covered observations and crosses mark misses.
    Pass ``None`` for both bounds to plot observations without intervals.

    :param y_true: true output values.
    :param y_pred_lower: lower bounds of the prediction intervals.
    :param y_pred_upper: upper bounds of the prediction intervals.
    :param X: Optional horizontal coordinates.
    :param y_pred: predicted values.
    :param ax: plot using the provided axis.
        Otherwise, a new figure is created and the corresponding axis is
        returned as output.
    :param fig_kw: ``figsize`` sets the size of a new figure, ``title`` sets
        the title prefix and ``loc`` selects the legend position.

    :returns: updated axis if `ax` provided. Otherwise a new figure is created
        and the corresponding axis is returned as output
    :rtype: matplotlib.axes.Axes

    Example 1::

        import numpy as np
        from sklearn.datasets import make_regression
        from deel.puncc.plotting import plot_prediction_intervals

        np.random.seed(0)

        # Generate a random regression problem
        X, y = make_regression(n_samples=100, n_features=100, n_informative=20,
                        random_state=0, shuffle=False)

        # Generate dummy point predictions
        y_pred = y + np.random.normal(loc=0.0, scale=100, size=len(y))
        # Generate dummy interval predictions
        y_pred_lower = y_pred - 120 - np.random.normal(loc=0.0, scale=20.0, size=len(y))
        y_pred_upper = y_pred + 120 + np.random.normal(loc=0.0, scale=20.0, size=len(y))

        # Plot the prediction interval. The optional argument "y_pred" is
        # provided and the prediction is displayed.
        # Additionally, two keyword arguments "figsize" and "loc" are given to
        # configure the figure.
        ax = plot_prediction_intervals(
        y_true=y,
        y_pred=y_pred,
        y_pred_lower=y_pred_lower,
        y_pred_upper=y_pred_upper,
        figsize=(20,10),
        loc="best")

    Example 2::

        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.datasets import make_regression
        from deel.puncc.plotting import plot_prediction_intervals

        np.random.seed(0)

        # Generate a random regression problem
        X, y = make_regression(n_samples=100, n_features=1, noise=20,
                        random_state=0, shuffle=False)

        # Generate dummy point predictions
        y_pred = y + np.random.normal(loc=0.0, scale=10, size=len(y))

        # Generate two dummy interval predictions
        ## First
        y_pred_lower1 = y_pred - 15
        y_pred_upper1 = y_pred + 15
        # Second
        y_pred_lower2 = y_pred - 10 - np.random.normal(loc=0.0, scale=2.0, size=len(y))
        y_pred_upper2 = y_pred + 10 + np.random.normal(loc=0.0, scale=2.0, size=len(y))

        # Create a grid of figures
        fig, ax = plt.subplots(nrows=2, figsize=(20,10))

        # Plot first figure by providing the axis "ax[0]"
        plot_prediction_intervals(
        X = X[:,0],
        y_true=y,
        y_pred=y_pred,
        y_pred_lower=y_pred_lower1,
        y_pred_upper=y_pred_upper1,
        ax=ax[0])

        # Plot second figure by providing the axis "ax[1]"
        plot_prediction_intervals(
        X = X[:,0],
        y_true=y,
        y_pred=y_pred,
        y_pred_lower=y_pred_lower2,
        y_pred_upper=y_pred_upper2,
        ax=ax[1])

    """

    if ax is None:
        _, ax = plt.subplots(
            figsize=fig_kw.get("figsize", (10.5, 5.3)), constrained_layout=True
        )

    # Style only this panel, including when it belongs to a caller's figure.
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#becdcf")
    ax.tick_params(length=0, colors="#496372", labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(False, axis="x")
    ax.grid(True, axis="y", color="#e5edeb", linestyle="-", linewidth=0.8)

    # X handler
    if X is None:
        X = np.arange(len(y_true))
    else:
        sorted_idx = np.argsort(X)
        X = X[sorted_idx]
        y_true = y_true[sorted_idx]

        if y_pred is not None:
            y_pred = y_pred[sorted_idx]

        if y_pred_lower is not None:
            y_pred_lower = y_pred_lower[sorted_idx]
        if y_pred_upper is not None:
            y_pred_upper = y_pred_upper[sorted_idx]

    plot_interval = y_pred_upper is not None and y_pred_lower is not None
    if plot_interval:
        miscoverage = (y_true > y_pred_upper) | (y_true < y_pred_lower)
        ax.fill_between(
            X, y_pred_lower, y_pred_upper, color=_MINT, label="Prediction interval"
        )
    else:
        miscoverage = np.zeros(len(y_true), dtype=bool)

    if y_pred is not None:
        ax.plot(X, y_pred, color=_INK, label="Prediction", linewidth=2)

    # plot observations inside PI
    ax.scatter(
        X[~miscoverage],
        y_true[~miscoverage],
        color=_TEAL,
        marker="o",
        s=34,
        edgecolors="white",
        linewidths=0.8,
        label="Covered" if plot_interval else "Observation",
        zorder=3,
    )

    if plot_interval:
        ax.scatter(
            X[miscoverage],
            y_true[miscoverage],
            color=_RUST,
            marker="x",
            s=55,
            linewidths=2.5,
            label="Not covered",
            zorder=4,
        )

    title = fig_kw.get("title", "Prediction Intervals")
    if plot_interval and len(y_true) > 0:
        coverage = 1 - np.mean(miscoverage)
        title = f"{title} | coverage={coverage:.3f}"
    if plot_interval or "title" in fig_kw:
        ax.set_title(title, color=_INK, fontsize=14, pad=12)

    ax.set_xlabel("X", color=_INK, fontsize=12)
    ax.set_ylabel("Y", color=_INK, fontsize=12)
    ax.legend(
        loc=fig_kw.get("loc", "best"), frameon=False, labelcolor=_INK, fontsize=11
    )

    # Set x limits
    int_size = X[-1] - X[0]
    ax.set_xlim(X[0] - int_size * 0.01, X[-1] + int_size * 0.01)

    # Set y limits with margin for better readability
    y_all = [y_true]
    if y_pred is not None:
        y_all.append(y_pred)
    if plot_interval:
        y_all.extend([y_pred_lower, y_pred_upper])
    y_concat = np.concatenate([np.asarray(arr).ravel() for arr in y_all])
    y_min, y_max = np.min(y_concat), np.max(y_concat)
    y_span = y_max - y_min
    y_pad = 0.03 * y_span if y_span > 0 else 1.0
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    return ax


# Adapated from https://github.com/christianversloot/machine-learning-articles
def draw_bounding_box(
    box: Optional[np.ndarray] = None,
    label: Optional[str] = "",
    image: Optional[PIL.Image.Image] = None,
    image_path: Optional[str] = None,
    color: Optional[str] = _TEAL,
    legend: Optional[str] = "",
    show: Optional[bool] = False,
):
    """
    Draw a bounding box on a given image.

    :param tuple box: the coordinates of the bounding box in the format
        (x_min, y_min, x_max, y_max).
    :param str label: the label for the bounding box.
    :param PIL.Image.Image image: the image object to draw on. If provided,
        image_path is ignored.
    :param str image_path: the path to the image file. Should be provided if
        image is not.
    :param str color: the color of the bounding box outline and label.
    :param str legend: the legend for the plot.
    :param bool show: whether to display the image with the bounding box and
        legend.

    :return: the image object with the bounding box and label.
    :rtype: PIL.Image.Image
    """

    # Check if either image or image_path is provided
    if image is None and image_path is None:
        raise ValueError("Either image or image_path must be provided.")

    # If image is provided, use it. Otherwise, open the image from the image_path
    if image is not None:
        im = image
    elif image_path is not None:
        im = Image.open(image_path).copy()
    else:  # pragma: no cover
        raise ValueError("Either image or image_path must be provided.")

    # Add legend to the image
    if legend != "":
        if not hasattr(im, "custom_lines"):
            im.custom_lines = []
            im.legends = []

        if legend not in im.legends:
            im.custom_lines.append(Line2D([0], [0], color=color, lw=2))
            im.legends.append(legend)

    if box is not None:
        # Draw the actual bounding box
        im_with_rectangle = ImageDraw.Draw(im)
        im_with_rectangle.rounded_rectangle(box, outline=color, width=2, radius=1)
        # Draw the label
        im_with_rectangle.text(
            (box[0] + 3, box[1]), label, fill=color, stroke_fill=color
        )

    # Display the image if show is True
    if show:
        plt.figure(figsize=(10, 10))
        plt.imshow(im)
        plt.xticks([])
        plt.yticks([])
        if getattr(im, "custom_lines", None):
            _ = plt.legend(
                im.custom_lines,
                im.legends,
                loc="upper left",
                bbox_to_anchor=(0, 0.85),
            )

    return im
