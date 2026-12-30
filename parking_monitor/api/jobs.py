from __future__ import annotations

import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from parking_monitor.geometry import ParkingSpot, occupancy_metrics
from parking_monitor.video import VideoUpdate, draw_overlay, process_video


class JobManager:
    VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

    def __init__(self, project_root: str | Path, sample_video: str | Path) -> None:
        self.project_root = Path(project_root)
        self.sample_video = Path(sample_video)
        self._lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._model: Any | None = None
        self._model_key: str | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._videos: dict[str, Path] = {}
        self._upload_directory = tempfile.TemporaryDirectory(prefix="parking-monitor-")
        self._upload_root = Path(self._upload_directory.name)

    def register_sample_video(self) -> str:
        if not self.sample_video.is_file():
            raise FileNotFoundError(f"Vídeo de exemplo não encontrado: {self.sample_video}")
        self._videos["sample"] = self.sample_video
        return "sample"

    def save_upload(
        self,
        uploaded_file: FileStorage,
        filename: str,
        extensions: set[str],
    ) -> Path:
        safe_name = secure_filename(filename)
        suffix = Path(safe_name).suffix.lower()
        if not safe_name or suffix not in extensions:
            allowed = ", ".join(sorted(extensions))
            raise ValueError(f"Formato de arquivo inválido. Use uma destas extensões: {allowed}.")
        destination = self._upload_root / f"{uuid.uuid4().hex}{suffix}"
        uploaded_file.save(destination)
        return destination

    def register_uploaded_video(self, path: Path) -> str:
        video_id = uuid.uuid4().hex
        with self._lock:
            self._videos[video_id] = path
        return video_id

    def video_path(self, video_id: str) -> Path:
        with self._lock:
            path = self._videos.get(video_id)
        if path is None or not path.is_file():
            raise KeyError("Vídeo não encontrado ou expirado.")
        return path

    def remove_upload(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
            for job in jobs:
                if job["status"] in {"starting", "running", "stopping"}:
                    job["stop_event"].set()
            workers = [job.get("thread") for job in jobs]
        for worker in workers:
            if worker is not None:
                worker.join(timeout=2)
        if all(worker is None or not worker.is_alive() for worker in workers):
            self._upload_directory.cleanup()

    def resolve_weights_path(self, configured_path: str) -> Path | str:
        value = configured_path.strip() or "yolo11n.pt"
        path = Path(value)
        if not path.is_absolute():
            project_path = self.project_root / path
            if project_path.is_file():
                return project_path
        return path

    def load_model(self, weights_path: str | Path) -> Any:
        from ultralytics import YOLO

        model_key = str(weights_path)
        with self._model_lock:
            if self._model is not None and self._model_key == model_key:
                return self._model
            model = YOLO(model_key)
            if model.task != "detect":
                raise ValueError(
                    f"O modelo selecionado executa a tarefa '{model.task}', não detecção."
                )
            self._model = model
            self._model_key = model_key
            return model

    def create_job(
        self,
        *,
        video_id: str,
        model: Any,
        spots: list[ParkingSpot],
        frame_step: int,
        confidence_threshold: float,
        box_confidence_threshold: float,
        class_ids: list[int],
        fps: float,
        show_vehicle_detections: bool = True,
        reference_frame: np.ndarray | None = None,
    ) -> str:
        if frame_step < 1:
            raise ValueError("O intervalo de frames deve ser pelo menos 1.")
        if not 0.05 <= confidence_threshold <= 0.9:
            raise ValueError("A confiança deve estar entre 0,05 e 0,90.")
        if not 0.05 <= box_confidence_threshold <= 0.95:
            raise ValueError("A confiança mínima das caixas deve estar entre 0,05 e 0,95.")
        if not class_ids:
            raise ValueError("Informe pelo menos um ID de classe.")
        if not isinstance(show_vehicle_detections, bool):
            raise ValueError("A opção de exibição das caixas deve ser verdadeiro ou falso.")
        video_path = self.video_path(video_id)

        with self._lock:
            active_job = next(
                (
                    job
                    for job in self._jobs.values()
                    if job["status"] in {"starting", "running", "stopping"}
                ),
                None,
            )
            if active_job is not None:
                raise RuntimeError("Já existe um processamento em andamento.")

            job_id = uuid.uuid4().hex
            job: dict[str, Any] = {
                "id": job_id,
                "status": "starting",
                "message": "Preparando o processamento.",
                "error": None,
                "frame_index": None,
                "timestamp_seconds": None,
                "metrics": occupancy_metrics({}),
                "detections": 0,
                "empty_detection_updates": 0,
                "frame_version": 0,
                "frame_jpeg": None,
                "stop_event": threading.Event(),
            }
            self._jobs[job_id] = job
            worker = threading.Thread(
                target=self._run_job,
                args=(
                    job,
                    video_path,
                    model,
                    spots,
                    frame_step,
                    confidence_threshold,
                    box_confidence_threshold,
                    class_ids,
                    fps,
                    show_vehicle_detections,
                    reference_frame,
                ),
                daemon=True,
                name=f"parking-video-{job_id[:8]}",
            )
            job["thread"] = worker
            worker.start()
        return job_id

    def _run_job(
        self,
        job: dict[str, Any],
        video_path: Path,
        model: Any,
        spots: list[ParkingSpot],
        frame_step: int,
        confidence_threshold: float,
        box_confidence_threshold: float,
        class_ids: list[int],
        fps: float,
        show_vehicle_detections: bool,
        reference_frame: np.ndarray | None,
    ) -> None:
        updates = None
        try:
            with self._lock:
                job["status"] = "running"
                job["message"] = "Processamento iniciado."
            updates = process_video(
                video_path,
                model,
                spots,
                frame_step=frame_step,
                confidence_threshold=confidence_threshold,
                box_confidence_threshold=box_confidence_threshold,
                class_ids=class_ids,
                reference_frame=reference_frame,
            )
            frame_interval = frame_step / fps if fps > 0 else 0
            for update in updates:
                if job["stop_event"].is_set():
                    break
                started_at = time.monotonic()
                visible_detections = (
                    [
                        detection
                        for detection in update.detections
                        if detection.confidence >= box_confidence_threshold
                    ]
                    if show_vehicle_detections
                    else []
                )
                encoded, frame = cv2.imencode(
                    ".jpg",
                    draw_overlay(update.frame, spots, update.states, visible_detections),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82],
                )
                if not encoded:
                    raise ValueError("Não foi possível codificar o frame processado.")
                metrics = occupancy_metrics(update.states)
                with self._lock:
                    job["frame_jpeg"] = frame.tobytes()
                    job["frame_version"] += 1
                    job["frame_index"] = update.frame_index
                    job["timestamp_seconds"] = update.timestamp_seconds
                    job["metrics"] = metrics
                    job["detections"] = len(update.detections)
                    if update.detections:
                        job["empty_detection_updates"] = 0
                    else:
                        job["empty_detection_updates"] += 1
                if frame_interval > 0 and job["stop_event"].wait(
                    max(0.0, frame_interval - (time.monotonic() - started_at))
                ):
                    break
        except Exception as exc:
            with self._lock:
                job["error"] = str(exc)
        finally:
            if updates is not None:
                updates.close()
            with self._lock:
                if job["error"]:
                    job["status"] = "failed"
                    job["message"] = "O processamento falhou."
                elif job["stop_event"].is_set():
                    job["status"] = "stopped"
                    job["message"] = "Processamento encerrado pelo operador."
                else:
                    job["status"] = "completed"
                    job["message"] = "Vídeo processado até o fim."

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Processamento não encontrado.")
            response = {
                key: job[key]
                for key in (
                    "id",
                    "status",
                    "message",
                    "error",
                    "frame_index",
                    "timestamp_seconds",
                    "metrics",
                    "detections",
                    "empty_detection_updates",
                    "frame_version",
                )
            }
            if response["empty_detection_updates"] >= 5:
                response["message"] += " Sem detecções recentes; confira os pesos e o limiar."
            elif response["detections"] and not response["metrics"]["occupied"]:
                response["message"] += (
                    " Revise as vagas e o limiar; as detecções não corresponderam às vagas."
                )
            return response

    def get_frame(self, job_id: str) -> bytes:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Processamento não encontrado.")
            frame = job["frame_jpeg"]
        if frame is None:
            raise FileNotFoundError("O processamento ainda não produziu um frame.")
        return frame

    def stop_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Processamento não encontrado.")
            if job["status"] in {"starting", "running"}:
                job["stop_event"].set()
                job["status"] = "stopping"
                job["message"] = "Encerrando após o frame atual."
        return self.get_job(job_id)
