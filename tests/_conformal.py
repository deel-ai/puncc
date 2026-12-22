from deel.puncc.core.conformal import ConformalPredictor, ConformalPrediction


class SizedConformal(ConformalPredictor):
    def conformalize(self, prediction, alpha, calibration_context, *, X=None):
        return ConformalPrediction(prediction, prediction + calibration_context.size)
