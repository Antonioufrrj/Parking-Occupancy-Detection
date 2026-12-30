import unittest

from parking_monitor.canvas import (
    rectangles_for_spots,
    spots_from_canvas_value,
    spots_from_rectangles,
)
from parking_monitor.geometry import parse_spots


class CanvasMappingTests(unittest.TestCase):
    def test_assigns_identifier_and_maps_drawn_rectangle(self) -> None:
        spots = spots_from_rectangles(
            [{"id": "", "x1": 0.1, "y1": 0.3, "x2": 0.6, "y2": 0.8}],
            [],
        )

        self.assertEqual(
            [(spot.id, spot.polygon) for spot in spots],
            [("V001", ((0.1, 0.3), (0.6, 0.3), (0.6, 0.8), (0.1, 0.8)))],
        )

    def test_preserves_imported_polygon_when_its_bounds_are_unchanged(self) -> None:
        existing = parse_spots(
            {
                "spots": [
                    {
                        "id": "A1",
                        "polygon": [[0.1, 0.2], [0.6, 0.25], [0.55, 0.8], [0.12, 0.75]],
                    }
                ]
            }
        )
        rectangles = [
            {"id": "A1", "x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.8}
        ]

        updated = spots_from_rectangles(rectangles, existing)

        self.assertEqual(updated, existing)

    def test_rejects_duplicate_ids_and_invalid_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "coordenadas inválidas"):
            spots_from_rectangles([{"id": "A1"}], [])
        rectangle = {"id": "A1", "x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.3}
        with self.assertRaisesRegex(ValueError, "duplicado"):
            spots_from_rectangles([rectangle, rectangle], [])
        with self.assertRaisesRegex(ValueError, "largura e altura"):
            spots_from_rectangles(
                [{"id": "", "x1": 0.5, "y1": 0.2, "x2": 0.5, "y2": 0.8}],
                [],
            )

    def test_converts_saved_regions_back_to_canvas_rectangles(self) -> None:
        spots = parse_spots(
            {
                "spots": [
                    {"id": "A1", "polygon": [[0.1, 0.2], [0.4, 0.2], [0.4, 0.6], [0.1, 0.6]]}
                ]
            }
        )

        rectangles = rectangles_for_spots(spots)

        self.assertEqual(
            rectangles,
            [{"id": "A1", "x1": 0.1, "y1": 0.2, "x2": 0.4, "y2": 0.6}],
        )

    def test_consecutive_draws_keep_existing_spots_when_canvas_payload_is_partial(self) -> None:
        first = spots_from_canvas_value(
            {
                "action": "draw",
                "rectangles": [
                    {"id": "", "x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2}
                ],
            },
            [],
        )
        second = spots_from_canvas_value(
            {
                "action": "draw",
                "rectangles": [
                    {"id": "", "x1": 0.3, "y1": 0.3, "x2": 0.4, "y2": 0.4}
                ],
            },
            first,
        )

        self.assertEqual([spot.id for spot in second], ["V001", "V002"])
        self.assertEqual(second[0], first[0])

    def test_canvas_remove_action_removes_only_the_selected_spot(self) -> None:
        existing = parse_spots(
            {
                "spots": [
                    {"id": "A1", "polygon": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]]},
                    {"id": "A2", "polygon": [[0.3, 0.3], [0.4, 0.3], [0.4, 0.4], [0.3, 0.4]]},
                ]
            }
        )

        updated = spots_from_canvas_value(
            {"action": "remove", "removed_id": "A1"},
            existing,
        )

        self.assertEqual([spot.id for spot in updated], ["A2"])


if __name__ == "__main__":
    unittest.main()
