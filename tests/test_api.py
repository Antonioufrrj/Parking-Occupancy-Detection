from __future__ import annotations

from io import BytesIO
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from parking_monitor.api import create_app
from parking_monitor.api.jobs import JobManager
from parking_monitor.geometry import VehicleDetection
from parking_monitor.video import VideoUpdate


class FakeModel:
    task = "detect"
    names = {0: "car"}


class FlaskApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.sample_video = self.root / "sample.mp4"
        self.sample_video.write_bytes(b"sample")
        self.layout_path = self.root / "data" / "parking_layout.json"
        self.app = create_app(
            self.root,
            sample_video=self.sample_video,
            layout_path=self.layout_path,
            testing=True,
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.app.extensions["job_manager"].close()
        self.temporary_directory.cleanup()

    def test_home_serves_separate_frontend_and_health_endpoint(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Monitoramento de estacionamento", response.data)
        self.assertIn(b"1. V\xc3\xaddeo, modelo e mapa", response.data)
        self.assertIn(b"2. Monitoramento", response.data)
        self.assertIn(b'id="box-confidence"', response.data)
        self.assertIn(b'id="copy-spot"', response.data)
        self.assertIn(b'id="paste-spot"', response.data)
        self.assertIn(b'id="show-vehicle-detections"', response.data)
        self.assertLess(
            response.data.index(b'id="processed-frame"'),
            response.data.index(b'Dashboard de ocupa\xc3\xa7\xc3\xa3o'),
        )
        static_response = self.client.get("/static/js/app.js")
        try:
            self.assertEqual(static_response.status_code, 200)
        finally:
            static_response.close()
        self.assertEqual(self.client.get("/api/health").json, {"status": "ok"})

    def test_layout_round_trip_and_rejects_invalid_payload(self) -> None:
        payload = {
            "spots": [
                {"id": "A1", "polygon": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]}
            ]
        }

        saved = self.client.put("/api/layout", json=payload)

        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.client.get("/api/layout").json, payload)
        invalid = self.client.put("/api/layout", json={"spots": [{"id": "", "polygon": []}]})
        self.assertEqual(invalid.status_code, 400)

    def test_uploaded_video_returns_preview_metadata(self) -> None:
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        with patch("parking_monitor.api.routes.read_preview", return_value=(frame, 30.0)):
            response = self.client.post(
                "/api/videos",
                data={"video": (BytesIO(b"video"), "recording.mp4")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["width"], 48)
        self.assertEqual(response.json["height"], 32)
        self.assertEqual(response.json["fps"], 30.0)
        self.assertTrue(response.json["preview_url"].startswith("/api/videos/"))

    def test_job_processes_frames_and_exposes_status_and_frame(self) -> None:
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        detections = [
            VehicleDetection((1, 1, 5, 5), 0.2),
            VehicleDetection((6, 6, 10, 10), 0.8),
        ]
        displayed_detections = []
        process_video_kwargs: dict[str, object] = {}

        def fake_process_video(*_args, **_kwargs):
            process_video_kwargs.update(_kwargs)
            yield VideoUpdate(
                frame=frame,
                states={"A1": "occupied"},
                detections=detections,
                frame_index=0,
                timestamp_seconds=0.0,
                fps=30.0,
            )

        def fake_draw_overlay(_frame, _spots, _states, boxes):
            displayed_detections.extend(boxes)
            return frame

        self.client.put(
            "/api/layout",
            json={
                "spots": [
                    {"id": "A1", "polygon": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]}
                ]
            },
        )
        with (
            patch("parking_monitor.api.routes.read_preview", return_value=(frame, 30.0)),
            patch.object(JobManager, "load_model", return_value=FakeModel()),
            patch("parking_monitor.api.jobs.process_video", side_effect=fake_process_video),
            patch("parking_monitor.api.jobs.draw_overlay", side_effect=fake_draw_overlay),
        ):
            video = self.client.post("/api/videos", json={"source": "sample"})
            started = self.client.post(
                "/api/jobs",
                json={
                    "video_id": video.json["video_id"],
                    "weights_path": "fake.pt",
                    "frame_step": 1,
                    "confidence_threshold": 0.1,
                    "box_confidence_threshold": 0.5,
                    "class_ids": [2],
                },
            )
            self.assertEqual(started.status_code, 202)
            job_id = started.json["id"]
            status = None
            for _ in range(100):
                status = self.client.get(f"/api/jobs/{job_id}")
                if status.json["status"] in {"completed", "failed", "stopped"}:
                    break
                time.sleep(0.01)

        self.assertEqual(status.json["status"], "completed")
        self.assertEqual(status.json["metrics"]["occupied"], 1)
        self.assertEqual([box.confidence for box in displayed_detections], [0.8])
        self.assertEqual(process_video_kwargs["box_confidence_threshold"], 0.5)
        frame_response = self.client.get(f"/api/jobs/{job_id}/frame")
        self.assertEqual(frame_response.status_code, 200)
        self.assertEqual(frame_response.mimetype, "image/jpeg")

    def test_job_requires_configured_spots(self) -> None:
        with (
            patch("parking_monitor.api.routes.read_preview", return_value=(np.zeros((2, 2, 3)), 30.0)),
            patch.object(JobManager, "load_model", return_value=FakeModel()),
        ):
            video = self.client.post("/api/videos", json={"source": "sample"})
            response = self.client.post(
                "/api/jobs",
                json={"video_id": video.json["video_id"], "class_ids": [2]},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("pelo menos uma vaga", response.json["error"])

    def test_job_can_hide_vehicle_boxes_without_skipping_detections(self) -> None:
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        detections = [VehicleDetection((6, 6, 10, 10), 0.8)]
        displayed_detections = []

        def fake_process_video(*_args, **_kwargs):
            yield VideoUpdate(
                frame=frame,
                states={"A1": "occupied"},
                detections=detections,
                frame_index=0,
                timestamp_seconds=0.0,
                fps=30.0,
            )

        def fake_draw_overlay(_frame, _spots, _states, boxes):
            displayed_detections.extend(boxes)
            return frame

        self.client.put(
            "/api/layout",
            json={
                "spots": [
                    {"id": "A1", "polygon": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]}
                ]
            },
        )
        with (
            patch("parking_monitor.api.routes.read_preview", return_value=(frame, 30.0)),
            patch.object(JobManager, "load_model", return_value=FakeModel()),
            patch("parking_monitor.api.jobs.process_video", side_effect=fake_process_video),
            patch("parking_monitor.api.jobs.draw_overlay", side_effect=fake_draw_overlay),
        ):
            video = self.client.post("/api/videos", json={"source": "sample"})
            started = self.client.post(
                "/api/jobs",
                data={
                    "video_id": video.json["video_id"],
                    "class_ids": "2",
                    "show_vehicle_detections": "false",
                },
            )
            self.assertEqual(started.status_code, 202)
            job_id = started.json["id"]
            status = None
            for _ in range(100):
                status = self.client.get(f"/api/jobs/{job_id}")
                if status.json["status"] in {"completed", "failed", "stopped"}:
                    break
                time.sleep(0.01)

        self.assertEqual(status.json["status"], "completed")
        self.assertEqual(status.json["detections"], 1)
        self.assertEqual(status.json["metrics"]["occupied"], 1)
        self.assertEqual(displayed_detections, [])


if __name__ == "__main__":
    unittest.main()
