import unittest

from parking_monitor.geometry import (
    VehicleDetection,
    classify_spots,
    occupancy_metrics,
    parse_spots,
)


class ParkingGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spots = parse_spots(
            {
                "spots": [
                    {"id": "A1", "polygon": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]},
                    {"id": "A2", "polygon": [[0.6, 0.1], [0.8, 0.1], [0.8, 0.3], [0.6, 0.3]]},
                    {"id": "A3", "polygon": [[0.1, 0.6], [0.3, 0.6], [0.3, 0.8], [0.1, 0.8]]},
                ]
            }
        )

    def test_classifies_occupied_free_and_uncertain_regions(self) -> None:
        detections = [
            VehicleDetection((12, 12, 28, 28), 0.90),
            VehicleDetection((62, 12, 78, 28), 0.15),
        ]

        states = classify_spots(self.spots, detections, (100, 100), confidence_threshold=0.25)

        self.assertEqual(states, {"A1": "occupied", "A2": "unknown", "A3": "free"})

    def test_occupancy_rate_excludes_unknown_spots(self) -> None:
        metrics = occupancy_metrics({"A1": "occupied", "A2": "free", "A3": "unknown"})

        self.assertEqual(metrics["total"], 3)
        self.assertEqual(metrics["occupied"], 1)
        self.assertEqual(metrics["free"], 1)
        self.assertEqual(metrics["unknown"], 1)
        self.assertEqual(metrics["rate"], 0.5)

    def test_occupancy_rate_is_unavailable_without_determined_spots(self) -> None:
        metrics = occupancy_metrics({"A1": "unknown"})

        self.assertIsNone(metrics["rate"])

    def test_rejects_duplicate_and_non_convex_spots(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicado"):
            parse_spots(
                {
                    "spots": [
                        {"id": "A1", "polygon": [[0, 0], [1, 0], [1, 1]]},
                        {"id": "A1", "polygon": [[0, 0], [1, 0], [1, 1]]},
                    ]
                }
            )
        with self.assertRaisesRegex(ValueError, "duplicado"):
            parse_spots(
                {
                    "spots": [
                        {"id": " A1 ", "polygon": [[0, 0], [1, 0], [1, 1]]},
                        {"id": "A1", "polygon": [[0, 0], [1, 0], [1, 1]]},
                    ]
                }
            )
        with self.assertRaisesRegex(ValueError, "convexa"):
            parse_spots(
                {
                    "spots": [
                        {
                            "id": "A1",
                            "polygon": [[0, 0], [1, 0], [0.2, 0.2], [1, 1], [0, 1]],
                        }
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()
