from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
)

from parking_monitor.api.jobs import JobManager
from parking_monitor.api.storage import LayoutStore
from parking_monitor.canvas import spots_from_canvas_value
from parking_monitor.geometry import parse_spots, spots_to_payload
from parking_monitor.video import draw_overlay, read_preview

api = Blueprint("api", __name__)


def _manager() -> JobManager:
    return current_app.extensions["job_manager"]


def _layouts() -> LayoutStore:
    return current_app.extensions["layout_store"]


def _json_body() -> dict[str, Any]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError("O corpo da requisição deve ser um objeto JSON.")
    return body


def _load_model_from_request() -> tuple[Any, Path | str]:
    manager = _manager()
    uploaded_file = request.files.get("weights")
    if uploaded_file is not None and uploaded_file.filename:
        path = manager.save_upload(uploaded_file, uploaded_file.filename, {".pt"})
        try:
            return manager.load_model(path), path
        except Exception:
            manager.remove_upload(path)
            raise

    if request.is_json:
        body = _json_body()
        configured_path = body.get("weights_path", "")
    else:
        configured_path = request.form.get("weights_path", "")
    if not isinstance(configured_path, str):
        raise ValueError("O caminho dos pesos deve ser texto.")
    weights_path = manager.resolve_weights_path(configured_path)
    return manager.load_model(weights_path), weights_path


@api.get("/")
def index():
    return render_template("index.html")


@api.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@api.get("/api/layout")
def get_layout():
    return jsonify(spots_to_payload(_layouts().load()))


@api.put("/api/layout")
def save_layout():
    spots = parse_spots(_json_body())
    _layouts().save(spots)
    return jsonify(spots_to_payload(spots))


@api.post("/api/layout/edit")
def edit_layout():
    body = _json_body()
    existing_spots = _layouts().load()
    updated_spots = spots_from_canvas_value(body, existing_spots)
    _layouts().save(updated_spots)
    return jsonify(spots_to_payload(updated_spots))


@api.get("/api/layout/download")
def download_layout():
    payload = spots_to_payload(_layouts().load())
    data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    from io import BytesIO

    return send_file(
        BytesIO(data),
        mimetype="application/json",
        as_attachment=True,
        download_name="parking_layout.json",
    )


@api.post("/api/videos")
def create_video():
    manager = _manager()
    uploaded_file = request.files.get("video")
    if uploaded_file is not None and uploaded_file.filename:
        path = manager.save_upload(
            uploaded_file,
            uploaded_file.filename,
            manager.VIDEO_EXTENSIONS,
        )
        video_id = manager.register_uploaded_video(path)
    else:
        body = _json_body()
        if body.get("source") != "sample":
            raise ValueError("Selecione o vídeo de exemplo ou envie um arquivo de vídeo.")
        video_id = manager.register_sample_video()

    video_path = manager.video_path(video_id)
    preview_frame, fps = read_preview(video_path)
    height, width = preview_frame.shape[:2]
    return jsonify(
        {
            "video_id": video_id,
            "fps": fps,
            "width": width,
            "height": height,
            "preview_url": f"/api/videos/{video_id}/preview",
        }
    )


@api.get("/api/videos/<video_id>/preview")
def video_preview(video_id: str):
    video_path = _manager().video_path(video_id)
    frame, _ = read_preview(video_path)
    overlay = draw_overlay(frame, _layouts().load())
    encoded, buffer = cv2.imencode(
        ".jpg",
        overlay,
        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
    )
    if not encoded:
        raise ValueError("Não foi possível preparar a pré-visualização do vídeo.")
    return Response(buffer.tobytes(), mimetype="image/jpeg")


@api.post("/api/models/check")
def check_model():
    manager = _manager()
    uploaded_file = request.files.get("weights")
    upload_path: Path | None = None
    try:
        model, weights_path = _load_model_from_request()
        if uploaded_file is not None and uploaded_file.filename:
            upload_path = Path(weights_path)
        names = getattr(model, "names", {})
        return jsonify(
            {
                "task": model.task,
                "class_count": len(names),
                "classes": names,
                "weights": Path(str(weights_path)).name,
            }
        )
    finally:
        if upload_path is not None:
            manager.remove_upload(upload_path)


@api.post("/api/jobs")
def start_job():
    body = request.form if request.form else _json_body()
    video_id = body.get("video_id")
    if not isinstance(video_id, str) or not video_id:
        raise ValueError("Selecione um vídeo antes de iniciar.")
    try:
        frame_step = int(body.get("frame_step", 1))
        confidence_threshold = float(body.get("confidence_threshold", 0.1))
        box_confidence_threshold = float(body.get("box_confidence_threshold", 0.5))
        raw_class_ids = body.get("class_ids", "2,3,5,7")
        if isinstance(raw_class_ids, str):
            class_ids = [int(value.strip()) for value in raw_class_ids.split(",") if value.strip()]
        elif isinstance(raw_class_ids, list):
            class_ids = [int(value) for value in raw_class_ids]
        else:
            raise ValueError
        raw_show_vehicle_detections = body.get("show_vehicle_detections", True)
        if isinstance(raw_show_vehicle_detections, bool):
            show_vehicle_detections = raw_show_vehicle_detections
        elif (
            isinstance(raw_show_vehicle_detections, str)
            and raw_show_vehicle_detections.strip().lower() in {"true", "false"}
        ):
            show_vehicle_detections = (
                raw_show_vehicle_detections.strip().lower() == "true"
            )
        else:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("Parâmetros de monitoramento inválidos.") from exc

    uploaded_file = request.files.get("weights")
    upload_path: Path | None = None
    try:
        video_path = _manager().video_path(video_id)
        reference_frame, fps = read_preview(video_path)
        spots = _layouts().load()
        if not spots:
            raise ValueError("Configure e salve pelo menos uma vaga antes de iniciar.")
        model, weights_path = _load_model_from_request()
        if uploaded_file is not None and uploaded_file.filename:
            upload_path = Path(weights_path)
        job_id = _manager().create_job(
            video_id=video_id,
            model=model,
            spots=spots,
            frame_step=frame_step,
            confidence_threshold=confidence_threshold,
            box_confidence_threshold=box_confidence_threshold,
            class_ids=class_ids,
            fps=fps,
            show_vehicle_detections=show_vehicle_detections,
            reference_frame=reference_frame,
        )
    finally:
        if upload_path is not None:
            _manager().remove_upload(upload_path)

    return jsonify(_manager().get_job(job_id)), 202


@api.get("/api/jobs/<job_id>")
def get_job(job_id: str):
    return jsonify(_manager().get_job(job_id))


@api.get("/api/jobs/<job_id>/frame")
def get_job_frame(job_id: str):
    return Response(_manager().get_frame(job_id), mimetype="image/jpeg")


@api.post("/api/jobs/<job_id>/stop")
def stop_job(job_id: str):
    return jsonify(_manager().stop_job(job_id))


@api.errorhandler(ValueError)
def invalid_request(error: ValueError):
    return jsonify({"error": str(error)}), 400


@api.errorhandler(KeyError)
def missing_resource(error: KeyError):
    return jsonify({"error": str(error).strip("'")}), 404


@api.errorhandler(FileNotFoundError)
def missing_file(error: FileNotFoundError):
    return jsonify({"error": str(error)}), 404


@api.errorhandler(RuntimeError)
def operation_conflict(error: RuntimeError):
    return jsonify({"error": str(error)}), 409
