import unittest
from unittest.mock import patch

import cv2
import numpy as np

from parking_monitor.geometry import ParkingSpot, VehicleDetection, parse_spots
from parking_monitor.video import (
    FrameStabilizer,
    _next_realtime_frame_index,
    draw_overlay,
    process_video,
    remove_duplicate_boxes,
)


class FakeCapture:
    def __init__(self, _path: str) -> None:
        self.frames = [np.zeros((20, 30, 3), dtype=np.uint8) for _ in range(5)]
        self.position = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, _property: int) -> float:
        return 10.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame

    def grab(self) -> bool:
        if self.position >= len(self.frames):
            return False
        self.position += 1
        return True

    def release(self) -> None:
        self.released = True


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], dict[str, object]]] = []

    def predict(self, frame: np.ndarray, **kwargs: object) -> list[object]:
        self.calls.append((frame.shape, kwargs))
        return [type("Result", (), {"boxes": None})()]


class VideoProcessingTests(unittest.TestCase):
    def test_stabilizer_aligns_a_shifted_frame_to_its_reference(self) -> None:
        rng = np.random.default_rng(42)
        reference = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        movement = np.float32([[1, 0, 7], [0, 1, -5]])
        shifted = cv2.warpAffine(
            reference,
            movement,
            (320, 240),
            borderMode=cv2.BORDER_REFLECT,
        )

        stabilized = FrameStabilizer(reference).stabilize(shifted)

        error = np.abs(
            stabilized[30:-30, 30:-30].astype(np.int16)
            - reference[30:-30, 30:-30].astype(np.int16)
        ).mean()
        self.assertLess(error, 10)

    def test_overlay_fills_occupied_red_and_free_green_transparently(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        spots = [
            ParkingSpot("A1", ((0.05, 0.1), (0.45, 0.1), (0.45, 0.9), (0.05, 0.9))),
            ParkingSpot("A2", ((0.55, 0.1), (0.95, 0.1), (0.95, 0.9), (0.55, 0.9))),
        ]

        rendered = draw_overlay(frame, spots, {"A1": "occupied", "A2": "free"})
        occupied = rendered[50, 50]
        free = rendered[50, 150]

        self.assertGreater(int(occupied[2]), int(occupied[1]))
        self.assertGreater(int(free[1]), int(free[2]))
        self.assertGreater(int(occupied.max()), 0)
        self.assertLess(int(occupied.max()), 100)
        self.assertEqual(int(frame.max()), 0)

    def test_removes_boxes_covering_most_of_a_smaller_box(self) -> None:
        detections = [
            VehicleDetection((10, 10, 30, 30), 0.8),
            VehicleDetection((8, 8, 32, 32), 0.9),
            VehicleDetection((40, 40, 60, 60), 0.7),
        ]

        kept = remove_duplicate_boxes(detections)

        self.assertEqual(
            kept,
            [detections[1], detections[2]],
        )

    def test_duplicate_threshold_keeps_boxes_below_seventy_percent_overlap(self) -> None:
        detections = [
            VehicleDetection((0, 0, 10, 10), 0.9),
            VehicleDetection((4, 0, 14, 10), 0.8),
        ]

        self.assertEqual(remove_duplicate_boxes(detections), detections)

    def test_duplicate_threshold_removes_boxes_at_seventy_percent_overlap(self) -> None:
        detections = [
            VehicleDetection((0, 0, 10, 10), 0.8),
            VehicleDetection((3, 0, 13, 10), 0.9),
        ]

        self.assertEqual(remove_duplicate_boxes(detections), [detections[1]])

    def test_duplicate_filter_handles_empty_input_and_invalid_threshold(self) -> None:
        self.assertEqual(remove_duplicate_boxes(None), [])
        self.assertEqual(remove_duplicate_boxes([]), [])
        with self.assertRaisesRegex(ValueError, "maior que 0"):
            remove_duplicate_boxes([], max_overlap=1.1)

    def test_realtime_schedule_skips_frames_when_processing_falls_behind(self) -> None:
        self.assertEqual(_next_realtime_frame_index(0, 1, 0.5, 30), 15)
        self.assertEqual(_next_realtime_frame_index(0, 5, 0.34, 30), 10)

    def test_video_processing_skips_to_current_playback_position(self) -> None:
        capture = FakeCapture("sample.mp4")
        with (
            patch("parking_monitor.video.cv2.VideoCapture", return_value=capture),
            patch("parking_monitor.video.monotonic", side_effect=[0, 0.31, 0.35, 0.45]),
        ):
            updates = list(
                process_video("sample.mp4", FakeModel(), [], frame_step=1)
            )

        self.assertEqual([update.frame_index for update in updates], [0, 3, 4])

    def test_samples_frames_and_releases_capture(self) -> None:
        capture = FakeCapture("sample.mp4")
        model = FakeModel()
        spots = parse_spots(
            {"spots": [{"id": "A1", "polygon": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]}]}
        )

        with patch("parking_monitor.video.cv2.VideoCapture", return_value=capture):
            updates = list(
                process_video(
                    "sample.mp4",
                    model,
                    spots,
                    frame_step=2,
                    box_confidence_threshold=0.6,
                    class_ids=[0],
                )
            )

        self.assertEqual([update.frame_index for update in updates], [0, 2, 4])
        self.assertTrue(all(update.states == {"A1": "free"} for update in updates))
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(
            model.calls[0],
            (
                (20, 30, 3),
                {"imgsz": 640, "conf": 0.6, "classes": [0], "verbose": False},
            ),
        )
        self.assertTrue(capture.released)

    def test_rejects_zero_frame_step(self) -> None:
        with self.assertRaisesRegex(ValueError, "pelo menos 1"):
            list(process_video("sample.mp4", FakeModel(), [], frame_step=0))


if __name__ == "__main__":
    unittest.main()
