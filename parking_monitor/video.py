from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Iterator

import cv2
import numpy as np

from parking_monitor.geometry import (
    ParkingSpot,
    SpotState,
    VehicleDetection,
    classify_spots,
)


@dataclass(frozen=True)
class VideoUpdate:
    frame: np.ndarray
    states: dict[str, SpotState]
    detections: list[VehicleDetection]
    frame_index: int
    timestamp_seconds: float
    fps: float


def read_preview(path: str | Path, at_seconds: float = 5) -> tuple[np.ndarray, float]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = frame_count / fps if fps > 0 else 0
        position = min(at_seconds, max(duration - 0.1, 0)) if duration else 0
        if position and fps > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, position * 1000)
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError("Não foi possível ler um frame de pré-visualização do vídeo.")
        return frame, fps
    finally:
        capture.release()


class FrameStabilizer:
    def __init__(self, reference_frame: np.ndarray, max_edge: int = 960) -> None:
        self.height, self.width = reference_frame.shape[:2]
        self.max_edge = max_edge
        self.orb = cv2.ORB_create(nfeatures=1500)
        reference_gray = self._prepare_gray(reference_frame)
        self.reference_keypoints, self.reference_descriptors = (
            self.orb.detectAndCompute(reference_gray, None)
        )
        self.previous_transform = np.eye(2, 3, dtype=np.float32)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _prepare_gray(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        scale = min(self.max_edge / max(width, height), 1.0)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def stabilize(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError("A resolução do vídeo mudou durante a estabilização.")

        gray = self._prepare_gray(frame)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        if (
            descriptors is not None
            and self.reference_descriptors is not None
            and len(self.reference_descriptors) >= 2
        ):
            matches = self.matcher.knnMatch(
                descriptors,
                self.reference_descriptors,
                k=2,
            )
            good_matches = [
                first
                for pair in matches
                if len(pair) == 2
                for first, second in [pair]
                if first.distance < 0.75 * second.distance
            ]
            if len(good_matches) >= 8:
                source_points = np.float32(
                    [keypoints[match.queryIdx].pt for match in good_matches]
                )
                reference_points = np.float32(
                    [
                        self.reference_keypoints[match.trainIdx].pt
                        for match in good_matches
                    ]
                )
                transform, inliers = cv2.estimateAffinePartial2D(
                    source_points,
                    reference_points,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3.0,
                )
                if transform is not None and inliers is not None:
                    inlier_count = int(inliers.sum())
                    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
                    reduced_height, reduced_width = gray.shape
                    plausible_transform = (
                        inlier_count >= 8
                        and inlier_count / len(good_matches) >= 0.4
                        and 0.8 <= scale <= 1.2
                        and abs(transform[0, 2]) <= reduced_width * 0.2
                        and abs(transform[1, 2]) <= reduced_height * 0.2
                    )
                    if plausible_transform:
                        self.previous_transform = transform.astype(np.float32)

        reduced_height, reduced_width = gray.shape
        transform = self.previous_transform.copy()
        transform[0, 2] *= self.width / reduced_width
        transform[1, 2] *= self.height / reduced_height
        return cv2.warpAffine(
            frame,
            transform,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )


def _next_realtime_frame_index(
    frame_index: int,
    frame_step: int,
    elapsed_seconds: float,
    fps: float,
) -> int:
    next_index = frame_index + frame_step
    if fps <= 0:
        return next_index

    elapsed_frame_index = max(0, int(elapsed_seconds * fps))
    target_index = (
        (elapsed_frame_index + frame_step - 1) // frame_step
    ) * frame_step
    return max(next_index, target_index)


def _box_coordinates(box: Any) -> list[float]:
    if hasattr(box, "box"):
        coordinates = box.box
    else:
        coordinates = box.xyxy
        if len(coordinates) == 1 and hasattr(coordinates[0], "__iter__"):
            coordinates = coordinates[0]
    if hasattr(coordinates, "cpu"):
        coordinates = coordinates.cpu()
    if hasattr(coordinates, "tolist"):
        coordinates = coordinates.tolist()
    return [float(value) for value in coordinates]


def _box_confidence(box: Any) -> float:
    confidence = box.confidence if hasattr(box, "confidence") else box.conf
    if hasattr(confidence, "cpu"):
        confidence = confidence.cpu()
    if hasattr(confidence, "tolist"):
        confidence = confidence.tolist()
    if isinstance(confidence, list):
        confidence = confidence[0]
    return float(confidence)


def _overlap_ratio(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    width = min(ax2, bx2) - max(ax1, bx1)
    height = min(ay2, by2) - max(ay1, by1)
    if width <= 0 or height <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller_area = min(area_a, area_b)
    return (width * height) / smaller_area if smaller_area else 0.0


def remove_duplicate_boxes(boxes: Any, max_overlap: float = 0.7) -> Any:
    if not 0 < max_overlap <= 1:
        raise ValueError("A sobreposição máxima deve ser maior que 0 e no máximo 1.")
    if boxes is None or len(boxes) == 0:
        return boxes if hasattr(boxes, "xyxy") else []

    is_box_collection = (
        hasattr(boxes, "xyxy")
        and hasattr(boxes, "conf")
        and not isinstance(boxes, (list, tuple))
    )
    if is_box_collection:
        coordinates = boxes.xyxy
        confidences = boxes.conf
        if hasattr(coordinates, "cpu"):
            coordinates = coordinates.cpu()
        if hasattr(confidences, "cpu"):
            confidences = confidences.cpu()
        corners = coordinates.tolist()
        confidence_values = confidences.tolist()
    else:
        corners = [_box_coordinates(box) for box in boxes]
        confidence_values = [_box_confidence(box) for box in boxes]

    order = sorted(
        range(len(corners)),
        key=lambda index: confidence_values[index],
        reverse=True,
    )
    kept: list[int] = []
    for index in order:
        if all(
            _overlap_ratio(corners[index], corners[kept_index]) < max_overlap
            for kept_index in kept
        ):
            kept.append(index)

    if is_box_collection:
        return boxes[kept]
    return [boxes[index] for index in kept]


def _read_detections(result: Any) -> list[VehicleDetection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    boxes = remove_duplicate_boxes(boxes)
    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    return [
        VehicleDetection(tuple(float(value) for value in box), float(confidence))
        for box, confidence in zip(xyxy, confidences)
    ]


def process_video(
    path: str | Path,
    model: Any,
    spots: list[ParkingSpot],
    *,
    frame_step: int = 1,
    confidence_threshold: float = 0.25,
    box_confidence_threshold: float = 0.5,
    class_ids: list[int] | None = None,
    max_frame_edge: int = 1280,
    reference_frame: np.ndarray | None = None,
) -> Iterator[VideoUpdate]:
    if frame_step < 1:
        raise ValueError("O intervalo de frames deve ser pelo menos 1.")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Não foi possível abrir o vídeo: {path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    stabilizer = FrameStabilizer(reference_frame) if reference_frame is not None else None
    frame_index = -1
    started_at: float | None = None
    try:
        while True:
            if frame_index < 0:
                next_frame_index = 0
            else:
                if started_at is None:
                    raise RuntimeError("O relógio de reprodução ainda não foi inicializado.")
                next_frame_index = _next_realtime_frame_index(
                    frame_index,
                    frame_step,
                    monotonic() - started_at,
                    fps,
                )
            if next_frame_index > frame_index + 1:
                can_continue = True
                for _ in range(next_frame_index - frame_index - 1):
                    if not capture.grab():
                        can_continue = False
                        break
                if not can_continue:
                    break
            success, original_frame = capture.read()
            if not success:
                break
            frame_index = next_frame_index

            frame = (
                stabilizer.stabilize(original_frame)
                if stabilizer is not None
                else original_frame
            )
            height, width = frame.shape[:2]
            result = model.predict(
                frame,
                imgsz=640,
                conf=box_confidence_threshold,
                classes=class_ids,
                verbose=False,
            )[0]
            detections = _read_detections(result)
            if started_at is None:
                started_at = monotonic()
            states = classify_spots(
                spots,
                detections,
                (width, height),
                confidence_threshold=confidence_threshold,
            )
            scale = min(max_frame_edge / max(width, height), 1.0)
            if scale < 1:
                frame = cv2.resize(
                    frame,
                    (round(width * scale), round(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                frame = original_frame

            if scale < 1:
                detections = [
                    VehicleDetection(
                        tuple(value * scale for value in detection.box),
                        detection.confidence,
                    )
                    for detection in detections
                ]
            yield VideoUpdate(
                frame=frame,
                states=states,
                detections=detections,
                frame_index=frame_index,
                timestamp_seconds=frame_index / fps if fps > 0 else 0,
                fps=fps,
            )
    finally:
        capture.release()


def _draw_compact_label(
    image: np.ndarray,
    text: str,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = box
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.32
    while font_scale >= 0.16:
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            1,
        )
        if text_width + 6 <= x2 - x1 and text_height + baseline + 4 <= y2 - y1:
            break
        font_scale -= 0.04
    else:
        return

    left = x1 + 2
    top = y1 + 2
    cv2.rectangle(
        image,
        (left, top),
        (left + text_width + 4, top + text_height + baseline + 2),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        image,
        text,
        (left + 2, top + text_height + 1),
        font,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_overlay(
    frame: np.ndarray,
    spots: list[ParkingSpot],
    states: dict[str, SpotState] | None = None,
    detections: list[VehicleDetection] | None = None,
) -> np.ndarray:
    image = frame.copy()
    colors = {"occupied": (50, 70, 235), "free": (50, 190, 90), "unknown": (0, 180, 230)}
    height, width = image.shape[:2]
    fill = image.copy()
    spot_polygons: list[tuple[ParkingSpot, np.ndarray, tuple[int, int, int]]] = []

    for spot in spots:
        polygon = np.asarray(
            [(round(x * width), round(y * height)) for x, y in spot.polygon],
            dtype=np.int32,
        )
        state = (states or {}).get(spot.id, "unknown")
        color = colors[state]
        if state in {"occupied", "free"}:
            cv2.fillPoly(fill, [polygon], color)
        spot_polygons.append((spot, polygon, color))

    if spot_polygons:
        cv2.addWeighted(fill, 0.15, image, 0.85, 0, image)

    for spot, polygon, color in spot_polygons:
        cv2.polylines(image, [polygon], isClosed=True, color=color, thickness=1)
        _draw_compact_label(
            image,
            spot.id,
            (
                int(polygon[:, 0].min()),
                int(polygon[:, 1].min()),
                int(polygon[:, 0].max()),
                int(polygon[:, 1].max()),
            ),
            color,
        )

    for detection in detections or []:
        x1, y1, x2, y2 = (round(value) for value in detection.box)
        color = (255, 170, 40)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        _draw_compact_label(
            image,
            f"{detection.confidence:.0%}",
            (x1, y1, x2, y2),
            color,
        )

    return image
