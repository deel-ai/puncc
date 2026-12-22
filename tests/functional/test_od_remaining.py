"""OD calibration and prediction paths with deterministic two-box images."""

from dataclasses import replace

import numpy as np
import pytest

from deel.puncc.od import base, losses, matching, models
from tests._utils import tensor, to_numpy
from tests._od import BoxLabels, BoxLocations, Detector, prediction, target


def test_boxwise_od_fit_projection_and_prediction_sets():
    detector = Detector()
    cp = BoxLabels(detector)
    assert cp.fit(["train"], [target()], epochs=2) is cp
    assert detector.fit_args is not None
    assert detector.fit_args[2] == {"epochs": 2}
    cp.calibrate(["image"] * 8, [target()] * 8)
    result = cp.predict(["test"], 0.5)
    assert len(result.prediction_set) == 1
    sets = result.prediction_set[0].class_sets
    assert sets is not None
    assert [to_numpy(s).tolist() for s in sets] == [[0], [1]]
    without_X = cp.conformalize(detector(["test"]), 0.5, cp.calibration_context)
    assert len(without_X.prediction_set[0]) == 2


@pytest.mark.parametrize("mode", ["additive", "multiplicative"])
def test_localization_returns_outer_coordinates_per_image(mode):
    # Distinct signed offsets make it possible to detect a wrong bound or edge.
    expected = tensor([[-1, 0.5, 3, 4], [3, 4.5, 7, 8]], "float32")
    annotations = [replace(target(), coordinates=expected)] * 8
    cp = BoxLocations(Detector(), box_extension_mode=mode)
    cp.calibrate(["image"] * 8, annotations)
    raw, localized = cp.predict(["first", "second"], 0.5)
    assert isinstance(localized, base.ODPredictionSequence)
    assert len(localized) == 2
    for original, result in zip(raw, localized, strict=True):
        np.testing.assert_allclose(to_numpy(result.coordinates), to_numpy(expected))
        np.testing.assert_array_equal(
            to_numpy(original.coordinates), to_numpy(prediction().coordinates)
        )
        assert result.class_scores is original.class_scores
        assert result.confidences is original.confidences
        assert result.class_sets is original.class_sets


@pytest.mark.parametrize("with_labels", [False, True])
def test_triple_merges_boxwise_localization_and_optional_class_sets(with_labels):
    def detector(X):
        return base.ODPredictionSequence([prediction(sets=False) for _ in X])

    triple = models.TripleConformalPredictor(
        detector,
        localization_cp=BoxLocations(detector),
        classification_cp=BoxLabels(detector) if with_labels else None,
    )
    expanded = target().extend(0.5)
    triple.calibrate(["image"] * 8, [expanded] * 8)
    raw, merged = triple.predict(
        ["test"], alpha_loc=0.5, alpha_class=0.5 if with_labels else None
    )
    assert isinstance(merged, base.ODPredictionSequence)
    assert len(merged) == 1
    np.testing.assert_allclose(
        to_numpy(merged[0].coordinates), to_numpy(expanded.coordinates)
    )
    assert raw[0].class_sets is None
    sets = merged[0].class_sets
    if with_labels:
        assert sets is not None
        assert [to_numpy(s).tolist() for s in sets] == [[0], [1]]
    else:
        assert sets is None


@pytest.mark.parametrize(
    "components", [(True, False, False), (False, True, False), (False, False, True)]
)
def test_triple_crc_single_component_uses_entire_calibration_set(components):
    confidence, localization, classification = components
    cp = models.TripleCRC(
        Detector(),
        confidence_loss=losses.BoxCountRecallLoss() if confidence else None,
        localization_loss=losses.BoxCoverageLoss() if localization else None,
        classification_loss=(
            losses.ClassificationCoverageLoss() if classification else None
        ),
        assignment_method=matching.AssignmentStrategy(),
    )
    with pytest.raises(RuntimeError, match="calibrated"):
        cp.predict(["test"])
    cp.calibrate(["image"] * 8, [target()] * 8)
    with pytest.raises(ValueError, match="Alpha value is required"):
        cp.predict(["test"])
    kwargs = {
        (
            "alpha_conf"
            if confidence
            else "alpha_loc" if localization else "alpha_class"
        ): 0.5
    }
    result = cp.predict(["test"], **kwargs)
    assert len(result.prediction_set) == 1
    active_context = (
        cp._confidence_context
        if confidence
        else cp._localization_context if localization else cp._classification_context
    )
    assert active_context.size == 8
    if confidence:
        # With one missing box the corrected image risk is (8/2 + 1)/9 > .5.
        assert len(result.prediction_set[0]) == 2
    if localization:
        np.testing.assert_array_equal(
            to_numpy(result.prediction_set[0].coordinates),
            to_numpy(target().coordinates),
        )
    if classification:
        sets = result.prediction_set[0].class_sets
        assert sets is not None
        assert [to_numpy(s).tolist() for s in sets] == [[0], [1]]
