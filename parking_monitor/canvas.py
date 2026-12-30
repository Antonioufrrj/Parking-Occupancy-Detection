from __future__ import annotations

from math import isfinite
from typing import Any

from parking_monitor.geometry import ParkingSpot, parse_spots


def rectangles_for_spots(spots: list[ParkingSpot]) -> list[dict[str, float | str]]:
    rectangles = []
    for spot in spots:
        xs = [x for x, _ in spot.polygon]
        ys = [y for _, y in spot.polygon]
        rectangles.append(
            {
                "id": spot.id,
                "x1": min(xs),
                "y1": min(ys),
                "x2": max(xs),
                "y2": max(ys),
            }
        )
    return rectangles


def spots_from_rectangles(
    rectangles: list[dict[str, Any]],
    existing_spots: list[ParkingSpot],
) -> list[ParkingSpot]:
    existing_by_id = {spot.id: spot for spot in existing_spots}
    seen_ids: set[str] = set()
    payload: list[dict[str, object]] = []
    next_id = 1

    for rectangle in rectangles:
        if not isinstance(rectangle, dict):
            raise ValueError("Cada marcação deve ser um retângulo.")

        raw_id = rectangle.get("id", "")
        spot_id = raw_id.strip() if isinstance(raw_id, str) else ""
        if not spot_id:
            while f"V{next_id:03d}" in seen_ids or f"V{next_id:03d}" in existing_by_id:
                next_id += 1
            spot_id = f"V{next_id:03d}"
            next_id += 1
        if spot_id in seen_ids:
            raise ValueError(f"O identificador de vaga '{spot_id}' está duplicado.")
        seen_ids.add(spot_id)

        try:
            x1, y1, x2, y2 = (
                float(rectangle[key]) for key in ("x1", "y1", "x2", "y2")
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"O retângulo '{spot_id}' tem coordenadas inválidas.") from exc
        if not all(isfinite(value) for value in (x1, y1, x2, y2)):
            raise ValueError(f"O retângulo '{spot_id}' tem coordenadas inválidas.")

        bounds = tuple(max(0.0, min(value, 1.0)) for value in (x1, y1, x2, y2))
        x1, y1, x2, y2 = bounds
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"O retângulo '{spot_id}' precisa ter largura e altura.")

        previous = existing_by_id.get(spot_id)
        if previous is not None:
            previous_bounds = (
                min(x for x, _ in previous.polygon),
                min(y for _, y in previous.polygon),
                max(x for x, _ in previous.polygon),
                max(y for _, y in previous.polygon),
            )
            if all(abs(old - new) <= 0.002 for old, new in zip(previous_bounds, bounds)):
                payload.append(
                    {"id": previous.id, "polygon": [[x, y] for x, y in previous.polygon]}
                )
                continue

        payload.append(
            {
                "id": spot_id,
                "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            }
        )

    return parse_spots({"spots": payload})


def spots_from_canvas_value(
    value: Any,
    existing_spots: list[ParkingSpot],
) -> list[ParkingSpot]:
    if not isinstance(value, dict):
        raise ValueError("O editor não retornou uma configuração válida.")

    action = value.get("action", "update")
    if action == "clear":
        return []
    if action == "remove":
        removed_id = value.get("removed_id")
        if not isinstance(removed_id, str) or not any(
            spot.id == removed_id for spot in existing_spots
        ):
            raise ValueError("Não foi possível identificar a vaga removida.")
        return [spot for spot in existing_spots if spot.id != removed_id]
    if action == "undo":
        return existing_spots[:-1]
    if action not in {"draw", "move", "resize", "update"}:
        raise ValueError("O editor retornou uma ação desconhecida.")

    rectangles = value.get("rectangles")
    if not isinstance(rectangles, list):
        raise ValueError("O editor não retornou uma lista de retângulos.")

    incoming_ids = {
        rectangle["id"].strip()
        for rectangle in rectangles
        if isinstance(rectangle, dict) and isinstance(rectangle.get("id"), str)
    }
    missing_rectangles = [
        rectangle
        for rectangle in rectangles_for_spots(existing_spots)
        if rectangle["id"] not in incoming_ids
    ]
    return spots_from_rectangles(
        [*missing_rectangles, *rectangles],
        existing_spots,
    )
