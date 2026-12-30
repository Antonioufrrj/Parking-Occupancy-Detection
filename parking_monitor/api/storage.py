from __future__ import annotations

import json
from pathlib import Path

from parking_monitor.geometry import ParkingSpot, parse_spots, spots_to_payload


class LayoutStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[ParkingSpot]:
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return parse_spots(payload)

    def save(self, spots: list[ParkingSpot]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temporary_path.write_text(
            json.dumps(spots_to_payload(spots), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(self.path)
