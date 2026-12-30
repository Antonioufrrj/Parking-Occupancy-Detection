from __future__ import annotations

from pathlib import Path

from flask import Flask

from parking_monitor.api.jobs import JobManager
from parking_monitor.api.routes import api
from parking_monitor.api.storage import LayoutStore


def create_app(
    project_root: str | Path | None = None,
    *,
    sample_video: str | Path | None = None,
    layout_path: str | Path | None = None,
    testing: bool = False,
) -> Flask:
    root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    flask_app = Flask(
        __name__,
        template_folder="../frontend/templates",
        static_folder="../frontend/static",
    )
    flask_app.config.update(
        TESTING=testing,
        PROJECT_ROOT=root,
        SAMPLE_VIDEO=Path(sample_video) if sample_video else root / "12125602_3840_2160_30fps.mp4",
        LAYOUT_PATH=Path(layout_path) if layout_path else root / "data" / "parking_layout.json",
        MAX_CONTENT_LENGTH=1024 * 1024 * 1024,
    )
    flask_app.extensions["layout_store"] = LayoutStore(flask_app.config["LAYOUT_PATH"])
    flask_app.extensions["job_manager"] = JobManager(
        root,
        flask_app.config["SAMPLE_VIDEO"],
    )
    flask_app.register_blueprint(api)
    return flask_app
