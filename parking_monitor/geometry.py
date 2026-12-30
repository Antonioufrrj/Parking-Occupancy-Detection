from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal

import cv2
import numpy as np

SpotState = Literal["occupied", "free", "unknown"]


@dataclass(frozen=True)
class ParkingSpot:
    id: str
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class VehicleDetection:
    box: tuple[float, float, float, float]
    confidence: float


def parse_spots(payload: object) -> list[ParkingSpot]:
    if not isinstance(payload, dict) or not isinstance(payload.get("spots"), list):
        raise ValueError("A configuração deve conter uma lista 'spots'.")

    spots: list[ParkingSpot] = []
    seen_ids: set[str] = set()
    for item in payload["spots"]:
        if not isinstance(item, dict):
            raise ValueError("Cada vaga deve ser um objeto com id e polygon.")
        spot_id = item.get("id")
        points = item.get("polygon")
        if not isinstance(spot_id, str) or not spot_id.strip():
            raise ValueError("Toda vaga precisa de um identificador não vazio.")
        spot_id = spot_id.strip()
        if spot_id in seen_ids:
            raise ValueError(f"O identificador de vaga '{spot_id}' está duplicado.")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"A vaga '{spot_id}' precisa ter pelo menos 3 vértices.")

        polygon: list[tuple[float, float]] = []
        for point in points:
            if (
                not isinstance(point, (list, tuple))
                or len(point) != 2
                or not all(isinstance(value, (int, float)) for value in point)
            ):
                raise ValueError(f"Vértice inválido na vaga '{spot_id}'.")
            x, y = float(point[0]), float(point[1])
            if not isfinite(x) or not isfinite(y) or not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"As coordenadas da vaga '{spot_id}' devem estar entre 0 e 1.")
            polygon.append((x, y))

        points_array = np.asarray(polygon, dtype=np.float32)
        if abs(cv2.contourArea(points_array)) < 1e-8 or not cv2.isContourConvex(points_array):
            raise ValueError(f"A região da vaga '{spot_id}' deve ser convexa e ter área.")
        spots.append(ParkingSpot(spot_id, tuple(polygon)))
        seen_ids.add(spot_id)

    return spots


def spots_to_payload(spots: Iterable[ParkingSpot]) -> dict[str, list[dict[str, object]]]:
    return {
        "spots": [
            {"id": spot.id, "polygon": [[x, y] for x, y in spot.polygon]}
            for spot in spots
        ]
    }


def classify_spots(
    spots: Iterable[ParkingSpot],
    detections: Iterable[VehicleDetection],
    frame_size: tuple[int, int],
    confidence_threshold: float = 0.25,
    overlap_threshold: float = 0.15,
) -> dict[str, SpotState]:
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("As dimensões do frame devem ser positivas.")

    detections = list(detections)
    states: dict[str, SpotState] = {}
    for spot in spots:
        polygon = np.asarray(
            [(round(x * width), round(y * height)) for x, y in spot.polygon],
            dtype=np.float32,
        )
        area = abs(cv2.contourArea(polygon))
        has_uncertain_vehicle = False
        state: SpotState = "free"

        for detection in detections:
            x1, y1, x2, y2 = detection.box
            vehicle = np.asarray(
                [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]],
                dtype=np.float32,
            )
            try:
                intersection_area, _ = cv2.intersectConvexConvex(polygon, vehicle)
            except cv2.error:
                continue
            overlap = intersection_area / area if area else 0
            if overlap >= overlap_threshold:
                if detection.confidence >= confidence_threshold:
                    state = "occupied"
                    break
                has_uncertain_vehicle = True

        if state != "occupied" and has_uncertain_vehicle:
            state = "unknown"
        states[spot.id] = state

    return states


def occupancy_metrics(states: dict[str, SpotState]) -> dict[str, int | float | None]:
    occupied = sum(state == "occupied" for state in states.values())
    free = sum(state == "free" for state in states.values())
    unknown = sum(state == "unknown" for state in states.values())
    determined = occupied + free
    return {
        "total": len(states),
        "occupied": occupied,
        "free": free,
        "unknown": unknown,
        "rate": occupied / determined if determined else None,
    }
