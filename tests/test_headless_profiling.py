"""Headless pipeline regression tests for forecast profiling."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from tf.config import ForecastConfig
from tf.forecasting import KalmanTrajectory


class HeadlessForecastTests(unittest.TestCase):
    def test_profile_computes_forecasts_without_rendering(self):
        # Two tracked detections for the same ID build enough history to forecast.
        from tf import inference

        frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda key: {
            inference.cv2.CAP_PROP_FPS: 20.0,
            inference.cv2.CAP_PROP_FRAME_WIDTH: 64,
            inference.cv2.CAP_PROP_FRAME_HEIGHT: 48,
        }[key]
        capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]

        tracking = Mock()
        tracking.boxes.id = object()
        tracking.boxes.data.detach.return_value.cpu.return_value.numpy.side_effect = [
            np.array([[10, 10, 20, 20, 7, 0.9, 0]], dtype=float),
            np.array([[12, 10, 22, 20, 7, 0.9, 0]], dtype=float),
        ]
        model = Mock()
        model.track.return_value = [tracking]

        config = ForecastConfig(min_points=2, min_speed=0, classes=[0])
        captured = io.StringIO()
        with (
            patch.object(inference, "YOLO", return_value=model),
            patch.object(inference.cv2, "VideoCapture", return_value=capture),
            patch.object(inference, "download_if_url", side_effect=lambda value: value),
            patch.object(inference, "Annotator") as annotator,
            patch.object(inference, "draw_forecast") as draw_forecast,
            patch.object(KalmanTrajectory, "velocity", return_value=(10.0, 0.0)),
            patch.object(KalmanTrajectory, "forecast", return_value=[(2.0, 2.0)]) as forecast,
            redirect_stdout(captured),
        ):
            inference.run_inference(
                source="dummy.mp4", config=config, show=False, save=False, profile=True,
            )

        self.assertEqual(forecast.call_count, 1)
        self.assertIn("2 frames, 1 predictions", captured.getvalue())
        annotator.assert_not_called()
        draw_forecast.assert_not_called()
        capture.release.assert_called_once()

    def test_unprofiled_headless_mode_skips_forecast_work(self):
        from tf import inference

        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda key: {
            inference.cv2.CAP_PROP_FPS: 20.0,
            inference.cv2.CAP_PROP_FRAME_WIDTH: 64,
            inference.cv2.CAP_PROP_FRAME_HEIGHT: 48,
        }[key]
        capture.read.side_effect = [(True, frame), (False, None)]
        result = Mock()
        result.boxes = None
        model = Mock()
        model.track.return_value = [result]

        with (
            patch.object(inference, "YOLO", return_value=model),
            patch.object(inference.cv2, "VideoCapture", return_value=capture),
            patch.object(inference, "download_if_url", side_effect=lambda value: value),
            patch.object(KalmanTrajectory, "forecast") as forecast,
        ):
            inference.run_inference(
                source="dummy.mp4", show=False, save=False, profile=False,
            )
        forecast.assert_not_called()
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
