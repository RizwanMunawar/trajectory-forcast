import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tf.config import ForecastConfig
from tf.forecasting import KalmanTrajectory
from tf.utils import download_if_url


class ReliabilityTests(unittest.TestCase):
    def test_invalid_settings(self):
        for settings in (
            {"conf": float("nan")}, {"conf": 1.1}, {"imgsz": 0},
            {"imgsz": 1.5}, {"confidence_exponent": float("inf")},
            {"confidence_exponent": float("nan")},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                ForecastConfig(**settings)
        with self.assertRaises(ValueError):
            KalmanTrajectory(0, 0, 0.1, 1, 10, confidence_exponent=float("nan"))

    def test_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("")
            self.assertEqual(ForecastConfig.from_yaml(str(path)), ForecastConfig())
            path.write_text("- invalid")
            with self.assertRaisesRegex(ValueError, "mapping"):
                ForecastConfig.from_yaml(str(path))

    def test_interrupted_download_and_retry(self):
        url = "https://example.com/video.mp4?token=a:b"
        with tempfile.TemporaryDirectory() as directory:
            def fail(_url, path):
                Path(path).write_bytes(b"partial")
                raise OSError("interrupted")

            with patch("tf.utils.urllib.request.urlretrieve", side_effect=fail):
                with self.assertRaises(OSError):
                    download_if_url(url, directory)
            self.assertEqual(list(Path(directory).iterdir()), [])

            def succeed(_url, path):
                Path(path).write_bytes(b"complete")

            with patch("tf.utils.urllib.request.urlretrieve", side_effect=succeed) as retrieve:
                result = Path(download_if_url(url, directory))
                self.assertEqual(result.read_bytes(), b"complete")
                self.assertTrue(result.name.endswith("_video.mp4"))
                self.assertEqual(download_if_url(url, directory), str(result))
                retrieve.assert_called_once()
