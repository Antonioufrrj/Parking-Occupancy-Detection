from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from parking_monitor.video import FrameStabilizer


def stabilize_video(
    input_path: str | Path,
    output_path: str | Path,
    reference_seconds: float = 5,
) -> int:
    source = Path(input_path)
    destination = Path(output_path)
    if source.resolve() == destination.resolve():
        raise ValueError("O arquivo de saída precisa ser diferente do arquivo original.")
    if reference_seconds < 0:
        raise ValueError("O segundo de referência não pode ser negativo.")

    reference_capture = cv2.VideoCapture(str(source))
    try:
        if not reference_capture.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {source}")
        fps = reference_capture.get(cv2.CAP_PROP_FPS) or 0
        frame_count = reference_capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = frame_count / fps if fps > 0 else 0
        position = (
            min(reference_seconds, max(duration - 0.1, 0))
            if duration
            else 0
        )
        if position and fps > 0:
            reference_capture.set(cv2.CAP_PROP_POS_MSEC, position * 1000)
        success, reference_frame = reference_capture.read()
        if not success or reference_frame is None:
            raise ValueError("Não foi possível ler o frame de referência do vídeo.")
    finally:
        reference_capture.release()

    stabilizer = FrameStabilizer(reference_frame)
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise ValueError(f"Não foi possível reabrir o vídeo: {source}")

        height, width = reference_frame.shape[:2]
        output_fps = fps if fps > 0 else 30.0
        writer = cv2.VideoWriter(
            str(destination),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise ValueError(f"Não foi possível criar o vídeo de saída: {destination}")

        processed_frames = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            writer.write(stabilizer.stabilize(frame))
            processed_frames += 1
        return processed_frames
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Alinha os frames do vídeo ao enquadramento de referência."
    )
    parser.add_argument("video", type=Path, help="Caminho do vídeo original.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Arquivo MP4 de saída (padrão: <nome>_estabilizado.mp4).",
    )
    parser.add_argument(
        "--reference-seconds",
        type=float,
        default=5,
        help="Segundo usado como referência para alinhar o vídeo (padrão: 5).",
    )
    args = parser.parse_args()
    output_path = args.output or args.video.with_name(
        f"{args.video.stem}_estabilizado.mp4"
    )
    frame_count = stabilize_video(
        args.video,
        output_path,
        reference_seconds=args.reference_seconds,
    )
    print(f"Vídeo estabilizado salvo em: {output_path} ({frame_count} frames)")


if __name__ == "__main__":
    main()
