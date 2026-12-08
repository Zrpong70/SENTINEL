from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_app_module():
    """Import the Streamlit script without starting an interactive UI session."""
    streamlit_stub = types.ModuleType("streamlit")
    streamlit_stub.cache_resource = lambda **_kwargs: lambda function: function
    streamlit_stub.set_page_config = lambda **_kwargs: None
    streamlit_stub.markdown = lambda *_args, **_kwargs: None
    streamlit_stub.title = lambda *_args, **_kwargs: None
    streamlit_stub.caption = lambda *_args, **_kwargs: None
    streamlit_stub.info = lambda *_args, **_kwargs: None
    streamlit_stub.write = lambda *_args, **_kwargs: None
    streamlit_stub.expander = lambda *_args, **_kwargs: nullcontext()
    streamlit_stub.file_uploader = lambda *_args, **_kwargs: None
    streamlit_stub.session_state = {}

    spec = importlib.util.spec_from_file_location("sentinel_app_under_test", REPO_ROOT / "src" / "app.py")
    module = importlib.util.module_from_spec(spec)
    previous_streamlit = sys.modules.get("streamlit")
    sys.modules["streamlit"] = streamlit_stub
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_streamlit is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = previous_streamlit
    return module


app = load_app_module()


class VideoFixture:
    def __init__(self, frame_total: int):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "fixture.avi"
        writer = cv2.VideoWriter(
            str(self.path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (64, 64),
        )
        if not writer.isOpened():
            self.temp_dir.cleanup()
            raise RuntimeError("OpenCV could not create the AVI fixture")
        for index in range(frame_total):
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            frame[:, :, index % 3] = (index * 37) % 255
            frame[index % 64, :, :] = 255
            writer.write(frame)
        writer.release()
        self.data = self.path.read_bytes()

    def close(self):
        self.temp_dir.cleanup()


class FakeCapture:
    def __init__(self, *_args, **_kwargs):
        self.current_frame = 0
        self.requested = 4

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_COUNT: self.requested,
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 64,
            cv2.CAP_PROP_FOURCC: 0,
        }.get(prop, 0.0)

    def set(self, _prop, frame_index):
        self.current_frame = int(frame_index)
        return True

    def read(self):
        return False, None

    def release(self):
        return None


class RaisingModel:
    def __call__(self, _tensor):
        raise RuntimeError("deliberate inference failure")


class TinyFeatureModel:
    def __call__(self, _tensor):
        import torch

        # N x C x H x W feature maps, matching the layout consumed by _split_score.
        return torch.tensor(
            [
                [[[0.0, 0.0], [0.0, 0.0]]],
                [[[0.1, 0.0], [0.0, 0.1]]],
                [[[0.3, 0.1], [0.1, 0.3]]],
                [[[0.6, 0.2], [0.2, 0.6]]],
            ],
            dtype=torch.float32,
        )


class SentinelPipelineTests(unittest.TestCase):
    def setUp(self):
        self.fixture = VideoFixture(4)

    def tearDown(self):
        self.fixture.close()

    def test_insufficient_frames_is_reported_before_model_load(self):
        fixture = VideoFixture(2)
        self.addCleanup(fixture.close)
        loader = unittest.mock.Mock(side_effect=AssertionError("model should not load"))

        result = app.analyze_video(fixture.data, "two_frames.avi", model_loader=loader)

        signal = result["ai_video_signal"]
        self.assertEqual(signal["status"], "insufficient_frames")
        self.assertEqual(signal["frames_scored"], 2)
        self.assertEqual(signal["minimum_frames_required"], 3)
        self.assertEqual(result["video"]["sampled_frames_requested"], 2)
        self.assertEqual(result["video"]["sampled_frame_failures"], 0)
        loader.assert_not_called()

    def test_file_size_formatter_uses_readable_units(self):
        self.assertEqual(app.format_file_size(6688), "6.5 KB")
        self.assertEqual(app.format_file_size(2 * 1024 * 1024), "2.0 MB")

    def test_insufficient_frames_does_not_need_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            signal = app._split_score(None, [])

        self.assertEqual(signal["status"], "insufficient_frames")
        self.assertEqual(signal["frames_scored"], 0)

    def test_all_sample_reads_fail_still_returns_serializable_report(self):
        with patch.object(app.cv2, "VideoCapture", FakeCapture):
            result = app.analyze_video(self.fixture.data, "bad_decode.avi")

        self.assertEqual(result["ai_video_signal"]["status"], "insufficient_frames")
        self.assertEqual(result["video"]["sampled_frames"], 0)
        self.assertEqual(result["video"]["sampled_frame_failures"], 4)
        self.assertIsNone(result["video"]["brightness_mean_0_255"])
        json.loads(json.dumps(result, allow_nan=False))

    def test_model_load_failure_is_preserved_in_report(self):
        def fail_to_load():
            raise RuntimeError("weights unavailable")

        result = app.analyze_video(self.fixture.data, "model_failure.avi", model_loader=fail_to_load)

        self.assertEqual(result["ai_video_signal"]["status"], "model_unavailable")
        self.assertEqual(result["ai_video_signal"]["error"], "weights unavailable")

    def test_inference_failure_keeps_video_report(self):
        result = app.analyze_video(self.fixture.data, "inference_failure.avi", model=RaisingModel())

        self.assertEqual(result["ai_video_signal"]["status"], "inference_failed")
        self.assertEqual(result["ai_video_signal"]["error"], "deliberate inference failure")
        self.assertEqual(result["video"]["sampled_frames"], 4)

    def test_feature_score_and_export_formats(self):
        frames = [np.full((64, 64, 3), value, dtype=np.uint8) for value in (0, 40, 110, 200)]
        signal = app._split_score(TinyFeatureModel(), frames)
        result = app.analyze_video(self.fixture.data, "export.avi", model=TinyFeatureModel())

        self.assertEqual(signal["status"], "scored")
        self.assertEqual(signal["frames_scored"], 4)
        self.assertTrue(np.isfinite(signal["score"]))
        self.assertEqual(result["ai_video_signal"]["ai_generation_signal"]["status"], "model_incompatible")
        json_payload = json.dumps(result, allow_nan=False)
        self.assertIn('"status": "scored"', json_payload)
        csv_rows = list(csv.DictReader(io.StringIO(app._csv_bytes(result).decode("utf-8-sig"))))
        self.assertEqual(len(csv_rows), 4)

    def test_editing_assessment_uses_only_recorded_c2pa_actions(self):
        recorded = app._assess_editing({
            "status": "found",
            "actions": [{"action": "c2pa.cropped"}],
        })
        missing = app._assess_editing({"status": "not_found", "actions": []})
        unverified = app._assess_editing({
            "status": "found_with_notes",
            "actions": [{"action": "c2pa.edited"}],
        })

        self.assertEqual(recorded["status"], "recorded_edit")
        self.assertEqual(recorded["label"], "พบประวัติการแก้ไข")
        self.assertEqual(missing["status"], "inconclusive")
        self.assertIn("ไม่ได้แปลว่าไม่เคยแก้ไข", missing["reason"])
        self.assertEqual(unverified["status"], "unverified_edit_record")

    def test_c2pa_manifest_not_found_is_not_reported_as_reader_failure(self):
        class FakeContext:
            def __init__(self, *_args, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        class FakeReader:
            def __init__(self, *_args, **_kwargs):
                pass

            def __enter__(self):
                raise RuntimeError("ManifestNotFound: no JUMBF data found")

            def __exit__(self, *_args):
                return False

        fake_c2pa = types.SimpleNamespace(
            Settings=types.SimpleNamespace(from_dict=lambda _value: object()),
            Context=FakeContext,
            Reader=FakeReader,
        )
        with patch.dict(sys.modules, {"c2pa": fake_c2pa}):
            result = app._inspect_c2pa("sample.mp4")

        self.assertEqual(result["status"], "not_found")
        self.assertIsNone(result["error"])

    def test_ai_generation_signal_uses_a_non_probability_score(self):
        head = {
            "feature_dimension": 2,
            "scaler_mean": [0.0, 0.0],
            "scaler_scale": [1.0, 1.0],
            "coefficients": [1.0, 1.0],
            "intercept": 0.0,
            "threshold": 0.8,
            "model_name": "test head",
        }

        flagged = app._ai_generation_signal(np.array([1.0, 1.0]), head)
        low = app._ai_generation_signal(np.array([-1.0, -1.0]), head)

        self.assertEqual(flagged["status"], "ai_signal_detected")
        self.assertFalse(flagged["score_is_probability"])
        self.assertEqual(low["status"], "no_strong_ai_signal")
        self.assertIn("ไม่ได้ยืนยันว่าวิดีโอถ่ายจริง", low["reason"])

    def test_ai_generation_signal_returns_benchmark_conditioned_percentages(self):
        head = {
            "feature_dimension": 2,
            "scaler_mean": [0.0, 0.0],
            "scaler_scale": [1.0, 1.0],
            "coefficients": [1.0, 1.0],
            "intercept": 0.0,
            "threshold": 0.8,
            "model_name": "test head",
            "calibration": {
                "domain": "original_benchmark",
                "slope": 4.0,
                "intercept": -2.0,
            },
        }

        result = app._ai_generation_signal(np.array([0.0, 0.0]), head)

        self.assertEqual(result["ai_generated_percent"], 50.0)
        self.assertEqual(result["real_video_percent"], 50.0)
        self.assertEqual(result["threshold_ai_percent"], 76.9)
        self.assertTrue(result["percent_is_benchmark_estimate"])
        self.assertFalse(result["score_is_probability"])

    def test_ai_generation_signal_reports_incompatible_feature_extractor(self):
        result = app._ai_generation_signal(np.zeros(3, dtype=np.float32), {"feature_dimension": 4})
        self.assertEqual(result["status"], "model_incompatible")
        self.assertIsNone(result["signal_score"])

    def test_temporary_video_file_is_deleted_after_success(self):
        created_paths = []
        original_factory = tempfile.NamedTemporaryFile

        def tracking_factory(*args, **kwargs):
            handle = original_factory(*args, **kwargs)
            created_paths.append(Path(handle.name))
            return handle

        with patch.object(app.tempfile, "NamedTemporaryFile", side_effect=tracking_factory):
            app.analyze_video(self.fixture.data, "cleanup.avi", model_loader=lambda: (_ for _ in ()).throw(RuntimeError("offline")))

        self.assertEqual(len(created_paths), 1)
        self.assertFalse(created_paths[0].exists())

    @unittest.skipUnless(
        os.environ.get("SENTINEL_RUN_PRETRAINED_MODEL_TEST") == "1",
        "set SENTINEL_RUN_PRETRAINED_MODEL_TEST=1 to download weights and run the real model smoke test",
    )
    def test_pretrained_mobilenetv3_inference_smoke(self):
        model = app.load_split_detector()
        frames = [
            np.full((224, 224, 3), value, dtype=np.uint8)
            for value in (0, 48, 128, 224)
        ]

        signal = app._split_score(model, frames)

        self.assertEqual(signal["status"], "scored")
        self.assertEqual(signal["frames_scored"], 4)
        self.assertTrue(np.isfinite(signal["score"]))

        result = app.analyze_video(self.fixture.data, "real_model_pipeline.avi", model=model)
        self.assertEqual(result["ai_video_signal"]["status"], "scored")
        self.assertTrue(np.isfinite(result["ai_video_signal"]["score"]))
        self.assertEqual(result["video"]["sampled_frames"], 4)
        json.loads(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
